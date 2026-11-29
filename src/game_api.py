"""
Local inference API for the Godot Submarine Camouflage Challenge.

Run:
    python src/game_api.py

Endpoint:
    POST http://127.0.0.1:8000/analyze

Input options:
    1. JSON: {"image_path": "/absolute/or/relative/path/to/background.jpg"}
    2. JSON: {"image_base64": "..."}

This is a course-level game-like proof-of-concept demo, not a real submarine
deployment system.
"""

from __future__ import annotations

import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SHARED_DIR = PROJECT_ROOT / "shared"
MODEL_PATH = PROJECT_ROOT / "outputs" / "transfer" / "mobilenet_v2_best.pt"
QUALITY_WEIGHTS_PATH = PROJECT_ROOT / "config" / "quality_weights.json"
HOST = "127.0.0.1"
PORT = 8000
PATTERN_SIZE = 512
SUBMARINE_SIZE = (1024, 576)
CLASSES = ["coral", "open_water", "rock", "sand", "seaweed"]
DEFAULT_QUALITY_WEIGHTS = {
    "color_similarity": 0.25,
    "histogram_similarity": 0.25,
    "texture_similarity": 0.25,
    "edge_similarity": 0.25,
}

sys.path.insert(0, str(SRC_DIR))
from pattern_generator import generate_pattern  # noqa: E402


MODEL = None
TRANSFORM = None
DEVICE = None
TORCH_IMPORT_ERROR: Exception | None = None

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
except Exception as exc:  # noqa: BLE001
    torch = None
    nn = None
    models = None
    transforms = None
    TORCH_IMPORT_ERROR = exc


def ensure_shared_dir() -> None:
    SHARED_DIR.mkdir(parents=True, exist_ok=True)


def get_device():
    if torch is None:
        return None
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_mobilenet_v2(num_classes: int):
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_inference_model() -> None:
    """
    Load MobileNetV2 lazily. If torch/torchvision/checkpoint is unavailable,
    the API falls back to a simple color heuristic so the Godot prototype can
    still run for UI testing.
    """
    global MODEL, TRANSFORM, DEVICE, CLASSES
    if MODEL is not None or torch is None:
        return
    if not MODEL_PATH.exists():
        return

    DEVICE = get_device()
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint.get("classes")
    if classes:
        CLASSES = list(classes)

    model = build_mobilenet_v2(num_classes=len(CLASSES))
    state_dict = (
        checkpoint.get("model_state_dict")
        or checkpoint.get("state_dict")
        or checkpoint
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    TRANSFORM = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    MODEL = model


def heuristic_probabilities(image: Image.Image) -> tuple[str, float, dict[str, float]]:
    """
    Lightweight fallback used only when the trained model cannot be loaded.
    It keeps the game UI testable but should not be treated as final inference.
    """
    arr = np.asarray(image.convert("RGB").resize((256, 256))).astype(np.float32)
    r, g, b = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
    gray = arr.mean(axis=2)
    texture = float(gray.var() / (255**2))
    green_ratio = g / max(r + g + b, 1)
    blue_ratio = b / max(r + g + b, 1)
    yellow_ratio = (r + g) / max(2 * (r + g + b), 1)

    scores = {
        "open_water": blue_ratio * 2.2 - texture * 0.8,
        "seaweed": green_ratio * 2.0 + texture * 0.2,
        "sand": yellow_ratio * 1.7 + (r / 255) * 0.25 - texture * 0.2,
        "rock": texture * 1.8 + (1.0 - blue_ratio) * 0.25,
        "coral": texture * 1.15 + (r / 255) * 0.35,
    }
    raw = np.array([scores[c] for c in CLASSES], dtype=np.float32)
    raw = raw - raw.max()
    probs = np.exp(raw) / np.exp(raw).sum()
    prob_dict = {cls: float(prob) for cls, prob in zip(CLASSES, probs)}
    pred_label = max(prob_dict.items(), key=lambda x: x[1])[0]
    return pred_label, prob_dict[pred_label], prob_dict


def predict_probabilities(image: Image.Image) -> tuple[str, float, dict[str, float]]:
    load_inference_model()
    if MODEL is None or torch is None:
        return heuristic_probabilities(image)

    with torch.no_grad():
        tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        logits = MODEL(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    prob_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    pred_label = max(prob_dict.items(), key=lambda x: x[1])[0]
    return pred_label, prob_dict[pred_label], prob_dict


def normalize_probs(prob_dict: dict[str, float], top_k: int = 3) -> dict[str, float]:
    items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:top_k]
    total = sum(v for _, v in items)
    if total <= 1e-8:
        return {k: 0.0 for k, _ in items}
    return {k: float(v / total) for k, v in items}


def generate_blended_pattern(prob_dict: dict[str, float], width=512, height=512, top_k=3, seed=42):
    used_probs = normalize_probs(prob_dict, top_k=top_k)
    final = np.zeros((height, width, 3), dtype=np.float32)
    seed_offsets = {
        "sand": 10,
        "rock": 20,
        "seaweed": 30,
        "open_water": 40,
        "coral": 50,
    }
    for cls, weight in used_probs.items():
        pattern = generate_pattern(
            category=cls,
            width=width,
            height=height,
            seed=seed + seed_offsets.get(cls, 0),
        )
        final += weight * np.asarray(pattern.convert("RGB")).astype(np.float32)
    return Image.fromarray(np.clip(final, 0, 255).astype(np.uint8)), used_probs


def load_quality_weights() -> tuple[dict[str, float], str]:
    """
    Load CRITIC quality weights. Fallback to equal weights if unavailable.
    """
    if not QUALITY_WEIGHTS_PATH.exists():
        return DEFAULT_QUALITY_WEIGHTS.copy(), "equal weights fallback"
    try:
        payload = json.loads(QUALITY_WEIGHTS_PATH.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        weights = {
            name: float(metrics[name])
            for name in DEFAULT_QUALITY_WEIGHTS
            if name in metrics
        }
        if set(weights) != set(DEFAULT_QUALITY_WEIGHTS):
            raise ValueError("Missing quality weight keys.")
        total = sum(max(value, 0.0) for value in weights.values())
        if total <= 1e-12:
            raise ValueError("Quality weights sum to zero.")
        weights = {key: max(value, 0.0) / total for key, value in weights.items()}
        return weights, payload.get("method", "configured quality weights")
    except Exception as exc:  # noqa: BLE001
        print(f"[game_api] Could not load quality weights: {exc}")
        return DEFAULT_QUALITY_WEIGHTS.copy(), "equal weights fallback"


def quality_score(background_img: Image.Image, pattern_img: Image.Image) -> dict[str, float]:
    bg = np.asarray(background_img.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE))).astype(np.float32)
    pat = np.asarray(pattern_img.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE))).astype(np.float32)

    mean_bg = bg.mean(axis=(0, 1))
    mean_pat = pat.mean(axis=(0, 1))
    color_distance_norm = float(np.linalg.norm(mean_bg - mean_pat) / np.sqrt(3 * 255**2))

    bg_gray = bg.mean(axis=2)
    pat_gray = pat.mean(axis=2)
    texture_variance_diff_norm = float(
        min(abs(bg_gray.var() - pat_gray.var()) / ((255**2) / 4), 1.0)
    )

    # Simple edge proxy avoids requiring OpenCV in the API process.
    bg_edge = np.abs(np.diff(bg_gray, axis=0)).mean() + np.abs(np.diff(bg_gray, axis=1)).mean()
    pat_edge = np.abs(np.diff(pat_gray, axis=0)).mean() + np.abs(np.diff(pat_gray, axis=1)).mean()
    edge_density_diff_norm = float(min(abs(bg_edge - pat_edge) / 255.0, 1.0))

    hist_bg, _ = np.histogram(bg.reshape(-1, 3), bins=32, range=(0, 255), density=True)
    hist_pat, _ = np.histogram(pat.reshape(-1, 3), bins=32, range=(0, 255), density=True)
    if np.std(hist_bg) < 1e-8 or np.std(hist_pat) < 1e-8:
        histogram_correlation_norm = 0.5
    else:
        corr = float(np.corrcoef(hist_bg, hist_pat)[0, 1])
        histogram_correlation_norm = float((np.nan_to_num(corr) + 1.0) / 2.0)

    weights, method = load_quality_weights()
    score = (
        weights["color_similarity"] * (1.0 - color_distance_norm)
        + weights["histogram_similarity"] * histogram_correlation_norm
        + weights["texture_similarity"] * (1.0 - texture_variance_diff_norm)
        + weights["edge_similarity"] * (1.0 - edge_density_diff_norm)
    )
    return {
        "color_distance_norm": color_distance_norm,
        "histogram_correlation_norm": histogram_correlation_norm,
        "texture_variance_diff_norm": texture_variance_diff_norm,
        "edge_density_diff_norm": edge_density_diff_norm,
        "weighting_method": method,
        "weight_color_similarity": weights["color_similarity"],
        "weight_histogram_similarity": weights["histogram_similarity"],
        "weight_texture_similarity": weights["texture_similarity"],
        "weight_edge_similarity": weights["edge_similarity"],
        "quality_score": float(np.clip(score, 0.0, 1.0)),
    }


def prepare_submarine_background(background_img: Image.Image | None, size=SUBMARINE_SIZE) -> Image.Image:
    width, height = size
    if background_img is not None:
        bg = background_img.convert("RGB")
        ratio = bg.width / bg.height
        target = width / height
        if ratio > target:
            nh = height
            nw = int(height * ratio)
        else:
            nw = width
            nh = int(width / ratio)
        bg = bg.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - width) // 2
        top = (nh - height) // 2
        bg = bg.crop((left, top, left + width, top + height))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=5))
        return Image.blend(bg, Image.new("RGB", size, (16, 67, 105)), 0.35)

    top = np.array([11, 31, 51], dtype=np.float32)
    bottom = np.array([44, 118, 166], dtype=np.float32)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        t = y / max(height - 1, 1)
        arr[y, :, :] = ((1 - t) * top + t * bottom).astype(np.uint8)
    return Image.fromarray(arr)


def submarine_masks(size=SUBMARINE_SIZE):
    shell_mask = Image.new("L", size, 0)
    fin_mask = Image.new("L", size, 0)
    shell = ImageDraw.Draw(shell_mask)
    fins = ImageDraw.Draw(fin_mask)
    shell.rounded_rectangle((185, 220, 835, 360), radius=72, fill=255)
    shell.ellipse((750, 220, 900, 360), fill=255)
    fins.polygon([(170, 282), (100, 220), (100, 344)], fill=255)
    fins.polygon([(480, 220), (555, 148), (615, 220)], fill=255)
    fins.polygon([(520, 360), (600, 432), (660, 360)], fill=255)
    return shell_mask, fin_mask


def apply_pattern_to_submarine(pattern_img: Image.Image, background_img: Image.Image | None) -> Image.Image:
    canvas = prepare_submarine_background(background_img).convert("RGBA")
    shell_mask, fin_mask = submarine_masks()
    full_mask = Image.new("L", SUBMARINE_SIZE, 0)
    full_mask = Image.composite(Image.new("L", SUBMARINE_SIZE, 255), full_mask, shell_mask)
    full_mask = Image.composite(Image.new("L", SUBMARINE_SIZE, 255), full_mask, fin_mask)
    pattern = pattern_img.convert("RGB").resize(SUBMARINE_SIZE, Image.Resampling.LANCZOS).convert("RGBA")

    shadow = Image.new("RGBA", SUBMARINE_SIZE, (0, 0, 0, 0))
    shadow_mask = Image.new("L", SUBMARINE_SIZE, 0)
    sd = ImageDraw.Draw(shadow_mask)
    sd.ellipse((180, 332, 865, 425), fill=92)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=18))
    shadow.paste(Image.new("RGBA", SUBMARINE_SIZE, (0, 0, 0, 72)), (0, 0), shadow_mask)
    canvas.alpha_composite(shadow)

    submarine = Image.new("RGBA", SUBMARINE_SIZE, (0, 0, 0, 0))
    submarine.paste(pattern, (0, 0), full_mask)
    canvas.alpha_composite(submarine)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((185, 220, 835, 360), radius=72, outline=(235, 248, 255, 175), width=3)
    draw.ellipse((750, 220, 900, 360), outline=(235, 248, 255, 175), width=3)
    draw.line((178, 282, 100, 220, 100, 344, 178, 282), fill=(235, 248, 255, 140), width=3)
    draw.line((480, 220, 555, 148, 615, 220), fill=(235, 248, 255, 140), width=3)
    draw.line((520, 360, 600, 432, 660, 360), fill=(235, 248, 255, 140), width=3)
    for x in (420, 500, 580):
        draw.ellipse((x - 24, 260, x + 24, 308), fill=(198, 235, 247, 210), outline=(20, 60, 82, 230), width=3)
        draw.ellipse((x - 11, 270, x + 8, 288), fill=(255, 255, 255, 125))
    draw.line((250, 360, 795, 360), fill=(255, 255, 255, 70), width=2)
    return canvas.convert("RGB")


def create_plain_submarine(background_img: Image.Image | None) -> Image.Image:
    return apply_pattern_to_submarine(Image.new("RGB", SUBMARINE_SIZE, (130, 150, 164)), background_img)


def stealth_level_and_feedback(score: int) -> tuple[str, str]:
    if score < 60:
        return "Low Stealth", "Camouflage mismatch detected."
    if score < 75:
        return "Medium Stealth", "Acceptable adaptation, but still visually noticeable."
    if score < 90:
        return "High Stealth", "Good adaptation to the current background."
    return "Excellent Stealth", "Excellent camouflage alignment."


def load_input_image(payload: dict[str, Any]) -> Image.Image:
    if payload.get("image_base64"):
        data = payload["image_base64"]
        if "," in data:
            data = data.split(",", 1)[1]
        return Image.open(BytesIO(base64.b64decode(data))).convert("RGB")
    if payload.get("image_path"):
        path = Path(payload["image_path"])
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        return Image.open(path).convert("RGB")
    raise ValueError("Request must include image_path or image_base64.")


def analyze_image(image: Image.Image) -> dict[str, Any]:
    ensure_shared_dir()
    image.save(SHARED_DIR / "current_capture.png")

    pred_label, confidence, prob_dict = predict_probabilities(image)
    top1_pattern = generate_pattern(pred_label, PATTERN_SIZE, PATTERN_SIZE, seed=42)
    blended_pattern, _ = generate_blended_pattern(prob_dict, PATTERN_SIZE, PATTERN_SIZE, top_k=3, seed=42)
    camouflaged_submarine = apply_pattern_to_submarine(blended_pattern, image)
    plain_submarine = create_plain_submarine(image)

    metrics = quality_score(image, blended_pattern)
    quality = metrics["quality_score"]
    stealth_score = int(np.clip(round(quality * 100), 0, 100))
    stealth_level, feedback = stealth_level_and_feedback(stealth_score)

    paths = {
        "top1_pattern_path": SHARED_DIR / "top1_pattern.png",
        "blended_pattern_path": SHARED_DIR / "blended_pattern.png",
        "camouflaged_submarine_path": SHARED_DIR / "camouflaged_submarine.png",
        "plain_submarine_path": SHARED_DIR / "plain_submarine.png",
        "result_path": SHARED_DIR / "result.json",
    }
    top1_pattern.save(paths["top1_pattern_path"])
    blended_pattern.save(paths["blended_pattern_path"])
    camouflaged_submarine.save(paths["camouflaged_submarine_path"])
    plain_submarine.save(paths["plain_submarine_path"])

    result = {
        "predicted_class": pred_label,
        "confidence": float(confidence),
        "probabilities": {k: float(v) for k, v in prob_dict.items()},
        "quality_score": float(quality),
        "quality_metrics": metrics,
        "stealth_score": stealth_score,
        "stealth_level": stealth_level,
        "feedback": feedback,
        "top1_pattern_path": str(paths["top1_pattern_path"].relative_to(PROJECT_ROOT)),
        "blended_pattern_path": str(paths["blended_pattern_path"].relative_to(PROJECT_ROOT)),
        "camouflaged_submarine_path": str(paths["camouflaged_submarine_path"].relative_to(PROJECT_ROOT)),
        "plain_submarine_path": str(paths["plain_submarine_path"].relative_to(PROJECT_ROOT)),
        "top1_pattern_abs_path": str(paths["top1_pattern_path"].resolve()),
        "blended_pattern_abs_path": str(paths["blended_pattern_path"].resolve()),
        "camouflaged_submarine_abs_path": str(paths["camouflaged_submarine_path"].resolve()),
        "plain_submarine_abs_path": str(paths["plain_submarine_path"].resolve()),
        "model": "MobileNetV2" if MODEL is not None else "heuristic_fallback",
        "note": "Course-level game-like proof-of-concept demo, not a real submarine deployment system.",
    }
    paths["result_path"].write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class GameApiHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):  # noqa: N802
        json_response(self, 200, {"ok": True})

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            json_response(self, 200, {"status": "ok", "model_loaded": MODEL is not None})
            return
        json_response(self, 404, {"error": "Not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/analyze":
            json_response(self, 404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            image = load_input_image(payload)
            result = analyze_image(image)
            json_response(self, 200, result)
        except Exception as exc:  # noqa: BLE001
            json_response(self, 500, {"error": str(exc)})


def run_stdlib_server() -> None:
    ensure_shared_dir()
    load_inference_model()
    server = ThreadingHTTPServer((HOST, PORT), GameApiHandler)
    print(f"[game_api] Listening on http://{HOST}:{PORT}")
    if MODEL is None:
        print("[game_api] Warning: MobileNetV2 was not loaded; using heuristic fallback.")
        if TORCH_IMPORT_ERROR is not None:
            print(f"[game_api] Torch import issue: {TORCH_IMPORT_ERROR}")
    print("[game_api] POST /analyze with JSON {'image_path': '...'}")
    server.serve_forever()


def main() -> None:
    run_stdlib_server()


if __name__ == "__main__":
    main()
