"""
Gradio Web Demo for Cuttlefish-inspired Adaptive Camouflage System.

Run:
    python app.py

Features:
1. Upload underwater background image
2. MobileNetV2 transfer-learning classification
3. Class probability display
4. Top-1 camouflage pattern generation
5. Probability-blended camouflage pattern generation
6. Grad-CAM visualization
7. Camouflage quality metrics

Required files:
    outputs/transfer/mobilenet_v2_best.pt
    src/pattern_generator.py

Required packages:
    pip install gradio torch torchvision pillow opencv-python matplotlib grad-cam
"""

from pathlib import Path
import json
import sys
import time

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

import torch
import torch.nn as nn
from torchvision import models, transforms

import gradio as gr

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# Make src importable
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
QUALITY_WEIGHTS_PATH = PROJECT_ROOT / "config" / "quality_weights.json"
DEFAULT_QUALITY_WEIGHTS = {
    "color_similarity": 0.25,
    "histogram_similarity": 0.25,
    "texture_similarity": 0.25,
    "edge_similarity": 0.25,
}
sys.path.insert(0, str(SRC_DIR))

from adaptive_analysis import (  # noqa: E402
    adaptive_blend_weights,
    format_attention_text,
    format_uncertainty_text,
    gradcam_attention_metrics,
    uncertainty_metrics,
)
from pattern_generator import generate_pattern  # noqa: E402


MODEL_NAME = "MobileNetV2"
MODEL_PATH = PROJECT_ROOT / "outputs" / "transfer" / "mobilenet_v2_best.pt"
DEFAULT_TOP_K = 3
PATTERN_SIZE = 512


def build_mobilenet_v2(num_classes=5):
    """
    Build the transfer-learning classifier used by the latest project version.
    """
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def get_device(force_cpu=False):
    if force_cpu:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(model_path=MODEL_PATH, force_cpu=False):
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train transfer model first: python src/transfer_learning.py --model mobilenet_v2"
        )

    device = get_device(force_cpu=force_cpu)

    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint.get("classes", ["coral", "open_water", "rock", "sand", "seaweed"])
    image_size = int(checkpoint.get("image_size", 224))
    state_dict = (
        checkpoint.get("model_state_dict")
        or checkpoint.get("state_dict")
        or checkpoint
    )

    model = build_mobilenet_v2(num_classes=len(classes))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, classes, image_size, device


MODEL, CLASSES, IMAGE_SIZE, DEVICE = load_model()


def build_transform(image_size=128):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


TRANSFORM = build_transform(IMAGE_SIZE)


@torch.no_grad()
def predict_probabilities(pil_image: Image.Image):
    input_tensor = TRANSFORM(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)

    logits = MODEL(input_tensor)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    prob_dict = {
        CLASSES[i]: float(probs[i])
        for i in range(len(CLASSES))
    }

    pred_idx = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]
    pred_prob = float(probs[pred_idx])

    return pred_idx, pred_label, pred_prob, prob_dict


def normalize_probs(prob_dict, top_k=3):
    items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)

    if top_k is not None and top_k > 0:
        items = items[:top_k]

    total = sum(v for _, v in items)

    if total <= 1e-8:
        return {k: 0.0 for k, _ in items}

    return {k: float(v / total) for k, v in items}


def generate_blended_pattern(prob_dict, width=512, height=512, top_k=3, seed=42):
    used_probs = normalize_probs(prob_dict, top_k=top_k)

    final = np.zeros((height, width, 3), dtype=np.float32)

    class_seed_offset = {
        "sand": 10,
        "rock": 20,
        "seaweed": 30,
        "open_water": 40,
        "coral": 50,
    }

    for cls, weight in used_probs.items():
        if weight <= 0:
            continue

        pattern = generate_pattern(
            category=cls,
            width=width,
            height=height,
            seed=seed + class_seed_offset.get(cls, 0),
        )

        arr = np.array(pattern).astype(np.float32)

        if arr.shape != final.shape:
            arr = np.array(
                Image.fromarray(arr.astype(np.uint8)).resize((width, height))
            ).astype(np.float32)

        final += weight * arr

    final = np.clip(final, 0, 255).astype(np.uint8)
    return Image.fromarray(final), used_probs


def make_gradcam(pil_image: Image.Image, target_idx: int):
    """
    Generate Grad-CAM overlay for predicted class.
    """
    rgb_float = (
        np.array(pil_image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))
        .astype(np.float32)
        / 255.0
    )

    input_tensor = TRANSFORM(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)

    target_layers = [MODEL.features[-1]]

    try:
        cam = GradCAM(
            model=MODEL,
            target_layers=target_layers,
        )

        targets = [ClassifierOutputTarget(target_idx)]

        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
        )[0, :]

        overlay = show_cam_on_image(
            rgb_float,
            grayscale_cam,
            use_rgb=True,
        )

        return Image.fromarray(overlay), grayscale_cam

    except Exception:
        # Fallback for possible MPS-related Grad-CAM issues
        cpu_model, _, cpu_image_size, cpu_device = load_model(force_cpu=True)
        cpu_transform = build_transform(cpu_image_size)

        rgb_float_cpu = (
            np.array(pil_image.convert("RGB").resize((cpu_image_size, cpu_image_size)))
            .astype(np.float32)
            / 255.0
        )

        input_tensor_cpu = cpu_transform(pil_image.convert("RGB")).unsqueeze(0).to(cpu_device)

        target_layers_cpu = [cpu_model.features[-1]]
        cam = GradCAM(
            model=cpu_model,
            target_layers=target_layers_cpu,
        )

        grayscale_cam = cam(
            input_tensor=input_tensor_cpu,
            targets=[ClassifierOutputTarget(target_idx)],
        )[0, :]

        overlay = show_cam_on_image(
            rgb_float_cpu,
            grayscale_cam,
            use_rgb=True,
        )

        return Image.fromarray(overlay), grayscale_cam


def mean_color_distance(img1, img2):
    img1 = np.array(img1.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE))).astype(np.float32)
    img2 = np.array(img2.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE))).astype(np.float32)

    mean1 = np.mean(img1, axis=(0, 1))
    mean2 = np.mean(img2, axis=(0, 1))

    dist = np.linalg.norm(mean1 - mean2)
    max_dist = np.sqrt(3 * (255 ** 2))

    return float(dist / max_dist)


def histogram_correlation(img1, img2, bins=32):
    arr1 = np.array(img1.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE)))
    arr2 = np.array(img2.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE)))

    bgr1 = cv2.cvtColor(arr1, cv2.COLOR_RGB2BGR)
    bgr2 = cv2.cvtColor(arr2, cv2.COLOR_RGB2BGR)

    hist1 = cv2.calcHist(
        [bgr1],
        [0, 1, 2],
        None,
        [bins, bins, bins],
        [0, 256, 0, 256, 0, 256],
    )
    hist2 = cv2.calcHist(
        [bgr2],
        [0, 1, 2],
        None,
        [bins, bins, bins],
        [0, 256, 0, 256, 0, 256],
    )

    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)

    corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    return float((corr + 1.0) / 2.0)


def edge_density_difference(img1, img2):
    arr1 = np.array(img1.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE)))
    arr2 = np.array(img2.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE)))

    gray1 = cv2.cvtColor(arr1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(arr2, cv2.COLOR_RGB2GRAY)

    e1 = cv2.Canny(gray1, 80, 160)
    e2 = cv2.Canny(gray2, 80, 160)

    d1 = np.sum(e1 > 0) / e1.size
    d2 = np.sum(e2 > 0) / e2.size

    return float(abs(d1 - d2))


def gray_variance_difference(img1, img2):
    arr1 = np.array(img1.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE)))
    arr2 = np.array(img2.convert("RGB").resize((PATTERN_SIZE, PATTERN_SIZE)))

    gray1 = cv2.cvtColor(arr1, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray2 = cv2.cvtColor(arr2, cv2.COLOR_RGB2GRAY).astype(np.float32)

    var1 = np.var(gray1)
    var2 = np.var(gray2)

    max_var = (255 ** 2) / 4
    return float(min(abs(var1 - var2) / max_var, 1.0))


def load_quality_weights():
    """
    Load CRITIC quality weights for the Web Demo.

    If the config is missing or malformed, use equal weights so the demo remains
    runnable.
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
        total = sum(max(v, 0.0) for v in weights.values())
        if total <= 1e-12:
            raise ValueError("Quality weights sum to zero.")
        weights = {k: max(v, 0.0) / total for k, v in weights.items()}
        return weights, payload.get("method", "configured quality weights")
    except Exception as exc:  # noqa: BLE001
        print(f"[Warning] Could not load quality weights: {exc}")
        return DEFAULT_QUALITY_WEIGHTS.copy(), "equal weights fallback"


def quality_score(bg_img, pattern_img):
    color_dist = mean_color_distance(bg_img, pattern_img)
    hist_sim = histogram_correlation(bg_img, pattern_img)
    edge_diff = edge_density_difference(bg_img, pattern_img)
    tex_diff = gray_variance_difference(bg_img, pattern_img)

    color_sim = 1.0 - color_dist
    edge_sim = 1.0 - edge_diff
    texture_sim = 1.0 - tex_diff
    weights, method = load_quality_weights()

    score = (
        weights["color_similarity"] * color_sim
        + weights["histogram_similarity"] * hist_sim
        + weights["texture_similarity"] * texture_sim
        + weights["edge_similarity"] * edge_sim
    )

    return {
        "color_distance_norm": color_dist,
        "histogram_similarity_norm": hist_sim,
        "edge_density_diff_norm": edge_diff,
        "texture_variance_diff_norm": tex_diff,
        "weighting_method": method,
        "weight_color_similarity": weights["color_similarity"],
        "weight_histogram_similarity": weights["histogram_similarity"],
        "weight_texture_similarity": weights["texture_similarity"],
        "weight_edge_similarity": weights["edge_similarity"],
        "quality_score": float(np.clip(score, 0.0, 1.0)),
    }


def format_probabilities(prob_dict, used_probs):
    lines = []
    lines.append(f"{MODEL_NAME} Class Probabilities")
    lines.append("-" * 32)

    for cls, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"{cls:12s}: {prob:.3f}")

    lines.append("")
    lines.append("Blending Weights")
    lines.append("-" * 32)

    for cls, weight in sorted(used_probs.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"{cls:12s}: {weight:.3f}")

    return "\n".join(lines)


def format_metrics(top1_metrics, blended_metrics, pred_label, pred_prob, runtime):
    def fmt_value(value):
        if isinstance(value, (int, float, np.floating)):
            return f"{float(value):.4f}"
        return str(value)

    lines = []
    lines.append(f"Predicted class: {pred_label}")
    lines.append(f"Confidence: {pred_prob:.4f}")
    lines.append(f"Runtime: {runtime:.3f}s")
    lines.append("")
    lines.append("Top-1 Pattern Quality")
    lines.append("-" * 32)
    for k, v in top1_metrics.items():
        lines.append(f"{k:30s}: {fmt_value(v)}")

    lines.append("")
    lines.append("Blended Pattern Quality")
    lines.append("-" * 32)
    for k, v in blended_metrics.items():
        lines.append(f"{k:30s}: {fmt_value(v)}")

    return "\n".join(lines)


def run_demo_pipeline(input_image, top_k, blending_mode):
    """
    Main Gradio callback.
    """
    if input_image is None:
        return [], "No image uploaded.", "No metrics."

    start = time.perf_counter()

    input_image = input_image.convert("RGB")

    pred_idx, pred_label, pred_prob, prob_dict = predict_probabilities(input_image)

    top1_pattern = generate_pattern(
        category=pred_label,
        width=PATTERN_SIZE,
        height=PATTERN_SIZE,
        seed=42,
    )

    adaptive_decision = None
    if blending_mode == "Adaptive Confidence-aware":
        adaptive_decision, used_probs = adaptive_blend_weights(prob_dict)
        blended_pattern, used_probs = generate_blended_pattern(
            prob_dict=used_probs,
            width=PATTERN_SIZE,
            height=PATTERN_SIZE,
            top_k=len(used_probs),
            seed=42,
        )
        blend_title = (
            "Adaptive Confidence-aware Pattern "
            f"(top-{adaptive_decision.top_k}, T={adaptive_decision.temperature})"
        )
    else:
        blended_pattern, used_probs = generate_blended_pattern(
            prob_dict=prob_dict,
            width=PATTERN_SIZE,
            height=PATTERN_SIZE,
            top_k=int(top_k),
            seed=42,
        )
        blend_title = f"Probability-blended Pattern (top-{int(top_k)})"

    gradcam_img, gradcam_heatmap = make_gradcam(input_image, pred_idx)
    uncertainty = uncertainty_metrics(prob_dict)
    attention = gradcam_attention_metrics(gradcam_heatmap)

    top1_metrics = quality_score(input_image, top1_pattern)
    blended_metrics = quality_score(input_image, blended_pattern)

    runtime = time.perf_counter() - start

    prob_text = format_probabilities(prob_dict, used_probs)
    if adaptive_decision is not None:
        prob_text += (
            "\n\nAdaptive Confidence-aware Blending\n"
            "----------------------------------\n"
            f"Confidence level: {adaptive_decision.confidence_level}\n"
            f"Selected top_k   : {adaptive_decision.top_k}\n"
            f"Temperature      : {adaptive_decision.temperature:.2f}\n"
            f"Reason           : {adaptive_decision.reason}\n"
            "Adjusted blend weights are shown above."
        )
    metric_text = format_metrics(
        top1_metrics=top1_metrics,
        blended_metrics=blended_metrics,
        pred_label=pred_label,
        pred_prob=pred_prob,
        runtime=runtime,
    )
    metric_text += "\n\n" + format_uncertainty_text(uncertainty)
    metric_text += "\n\n" + format_attention_text(attention)

    gallery = [
        (input_image, "Input Background"),
        (top1_pattern, f"Top-1 Pattern: {pred_label}"),
        (blended_pattern, blend_title),
        (gradcam_img, "Grad-CAM Heatmap"),
    ]

    return gallery, prob_text, metric_text


def prepare_submarine_background(background_img=None, size=(1024, 576)):
    """
    Create the soft underwater backdrop used by the game submarine view.
    """
    width, height = size

    if background_img is not None:
        bg = background_img.convert("RGB")
        bg_ratio = bg.width / bg.height
        target_ratio = width / height

        if bg_ratio > target_ratio:
            new_height = height
            new_width = int(height * bg_ratio)
        else:
            new_width = width
            new_height = int(width / bg_ratio)

        bg = bg.resize((new_width, new_height), Image.Resampling.LANCZOS)
        left = (new_width - width) // 2
        top = (new_height - height) // 2
        bg = bg.crop((left, top, left + width, top + height))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=5))
        blue_overlay = Image.new("RGB", size, (17, 74, 112))
        return Image.blend(bg, blue_overlay, 0.36)

    top = np.array([12, 51, 83], dtype=np.float32)
    bottom = np.array([58, 142, 177], dtype=np.float32)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        t = y / max(height - 1, 1)
        arr[y, :, :] = ((1 - t) * top + t * bottom).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def _submarine_shape_masks(size=(1024, 576)):
    """
    Return separate masks for the main capsule shell and small fins.
    """
    width, height = size
    shell_mask = Image.new("L", size, 0)
    fin_mask = Image.new("L", size, 0)
    draw_shell = ImageDraw.Draw(shell_mask)
    draw_fin = ImageDraw.Draw(fin_mask)

    body = (185, 220, 835, 360)
    draw_shell.rounded_rectangle(body, radius=72, fill=255)
    draw_shell.ellipse((750, 220, 900, 360), fill=255)

    draw_fin.polygon([(170, 282), (100, 220), (100, 344)], fill=255)
    draw_fin.polygon([(480, 220), (555, 148), (615, 220)], fill=255)
    draw_fin.polygon([(520, 360), (600, 432), (660, 360)], fill=255)
    return shell_mask, fin_mask


def apply_pattern_to_submarine(pattern_img, background_img=None):
    """
    Generate a 2D submarine shell filled with the generated camouflage pattern.

    This is a course-demo visualization, not a 3D or deployable submarine model.
    """
    size = (1024, 576)
    canvas = prepare_submarine_background(background_img, size=size).convert("RGBA")
    shell_mask, fin_mask = _submarine_shape_masks(size=size)
    full_mask = Image.new("L", size, 0)
    full_mask = Image.composite(Image.new("L", size, 255), full_mask, shell_mask)
    full_mask = Image.composite(Image.new("L", size, 255), full_mask, fin_mask)

    pattern = pattern_img.convert("RGB").resize(size, Image.Resampling.LANCZOS).convert("RGBA")

    shadow = Image.new("RGBA", size, (0, 0, 0, 0))
    shadow_mask = Image.new("L", size, 0)
    shadow_draw = ImageDraw.Draw(shadow_mask)
    shadow_draw.ellipse((180, 332, 865, 425), fill=92)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=18))
    shadow_layer = Image.new("RGBA", size, (0, 0, 0, 72))
    shadow.paste(shadow_layer, (0, 0), shadow_mask)
    canvas.alpha_composite(shadow)

    shell = Image.new("RGBA", size, (0, 0, 0, 0))
    shell.paste(pattern, (0, 0), full_mask)
    canvas.alpha_composite(shell)

    draw = ImageDraw.Draw(canvas)

    # Subtle edge lines and fins, kept restrained so the texture remains readable.
    draw.rounded_rectangle((185, 220, 835, 360), radius=72, outline=(235, 248, 255, 170), width=3)
    draw.ellipse((750, 220, 900, 360), outline=(235, 248, 255, 170), width=3)
    draw.line((178, 282, 100, 220, 100, 344, 178, 282), fill=(235, 248, 255, 135), width=3)
    draw.line((480, 220, 555, 148, 615, 220), fill=(235, 248, 255, 135), width=3)
    draw.line((520, 360, 600, 432, 660, 360), fill=(235, 248, 255, 135), width=3)

    for x in (420, 500, 580):
        draw.ellipse((x - 24, 260, x + 24, 308), fill=(198, 235, 247, 205), outline=(20, 60, 82, 220), width=3)
        draw.ellipse((x - 11, 270, x + 8, 288), fill=(255, 255, 255, 120))

    draw.rounded_rectangle((365, 198, 645, 382), radius=92, outline=(20, 60, 82, 75), width=2)
    draw.line((250, 360, 795, 360), fill=(255, 255, 255, 65), width=2)
    return canvas.convert("RGB")


def create_plain_submarine(background_img=None):
    """
    Render the uncamouflaged submarine view for side-by-side comparison.
    """
    size = (1024, 576)
    gray_pattern = Image.new("RGB", size, (126, 145, 156))
    base = apply_pattern_to_submarine(gray_pattern, background_img=background_img)
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((185, 220, 835, 360), radius=72, fill=(160, 172, 181, 55))
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def format_probability_markdown(prob_dict, used_probs):
    rows = ["| Class | Probability | Bar | Blend weight |", "|---|---:|---|---:|"]
    for cls, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
        blocks = max(1, int(round(prob * 20)))
        bar = "█" * blocks + "░" * (20 - blocks)
        weight = used_probs.get(cls, 0.0)
        rows.append(f"| `{cls}` | {prob:.3f} | {bar} | {weight:.3f} |")
    return "\n".join(rows)


def stealth_level_and_feedback(stealth_score):
    if stealth_score < 60:
        return "Low Stealth", "Camouflage mismatch detected. Try another capture."
    if stealth_score < 75:
        return "Medium Stealth", "Acceptable adaptation, but still visually noticeable."
    if stealth_score < 90:
        return "High Stealth", "Good adaptation to the current background."
    return "Excellent Stealth", "Excellent camouflage alignment."


def run_submarine_game(input_image):
    """
    Game-like wrapper around the existing classification/pattern/quality pipeline.
    """
    if input_image is None:
        plain = create_plain_submarine()
        empty_pattern = Image.new("RGB", (PATTERN_SIZE, PATTERN_SIZE), (218, 232, 242))
        return (
            plain,
            plain,
            empty_pattern,
            empty_pattern,
            "Predicted class: waiting for capture",
            "Confidence: -",
            "Upload an underwater environment image and press **Capture & Apply Camouflage**.",
            "Quality score: -",
            "Stealth score: -",
            "Mission status: Waiting for pilot input.",
        )

    start = time.perf_counter()
    input_image = input_image.convert("RGB")

    pred_idx, pred_label, pred_prob, prob_dict = predict_probabilities(input_image)
    top1_pattern = generate_pattern(
        category=pred_label,
        width=PATTERN_SIZE,
        height=PATTERN_SIZE,
        seed=42,
    )
    blended_pattern, used_probs = generate_blended_pattern(
        prob_dict=prob_dict,
        width=PATTERN_SIZE,
        height=PATTERN_SIZE,
        top_k=DEFAULT_TOP_K,
        seed=42,
    )

    original_submarine = create_plain_submarine(background_img=input_image)
    camouflaged_submarine = apply_pattern_to_submarine(
        pattern_img=blended_pattern,
        background_img=input_image,
    )

    blended_metrics = quality_score(input_image, blended_pattern)
    quality = float(blended_metrics["quality_score"])
    stealth_score = int(np.clip(round(quality * 100), 0, 100))
    level, feedback = stealth_level_and_feedback(stealth_score)
    runtime = time.perf_counter() - start

    predicted_class_text = f"Predicted class: **{pred_label}**"
    confidence_text = f"Confidence: **{pred_prob:.3f}**"
    probability_markdown = format_probability_markdown(prob_dict, used_probs)
    quality_score_text = (
        f"Quality score: **{quality:.4f}**\n\n"
        f"Weighting method: **{blended_metrics['weighting_method']}**\n\n"
        f"- Weight color similarity: `{blended_metrics['weight_color_similarity']:.4f}`\n"
        f"- Weight histogram similarity: `{blended_metrics['weight_histogram_similarity']:.4f}`\n"
        f"- Weight texture similarity: `{blended_metrics['weight_texture_similarity']:.4f}`\n"
        f"- Weight edge similarity: `{blended_metrics['weight_edge_similarity']:.4f}`\n\n"
        f"- Color distance: `{blended_metrics['color_distance_norm']:.4f}`\n"
        f"- Histogram similarity: `{blended_metrics['histogram_similarity_norm']:.4f}`\n"
        f"- Texture variance diff: `{blended_metrics['texture_variance_diff_norm']:.4f}`\n"
        f"- Edge density diff: `{blended_metrics['edge_density_diff_norm']:.4f}`"
    )
    stealth_score_text = f"Stealth score: **{stealth_score}/100**\n\nStealth level: **{level}**"
    mission_feedback_text = (
        f"Mission feedback: **{feedback}**\n\n"
        f"Runtime: `{runtime:.3f}s`\n\n"
        "This is a game-like proof-of-concept demo, not a real submarine deployment system."
    )

    return (
        original_submarine,
        camouflaged_submarine,
        top1_pattern,
        blended_pattern,
        predicted_class_text,
        confidence_text,
        probability_markdown,
        quality_score_text,
        stealth_score_text,
        mission_feedback_text,
    )


def find_example_images(max_examples=5):
    """
    Find several sample test images for Gradio Examples.
    """
    test_dir = PROJECT_ROOT / "data" / "demo"

    if not test_dir.exists():
        test_dir = PROJECT_ROOT / "data" / "test"

    if not test_dir.exists():
        return []

    examples = []

    # Case 1: data/demo contains images directly
    direct_images = [
        p for p in sorted(test_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]

    for p in direct_images:
        examples.append([str(p), DEFAULT_TOP_K])
        if len(examples) >= max_examples:
            return examples

    # Case 2: data/test contains class subfolders
    for cls_dir in sorted(test_dir.iterdir()):
        if not cls_dir.is_dir():
            continue

        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                examples.append([str(p), DEFAULT_TOP_K])
                break

        if len(examples) >= max_examples:
            break

    return examples


def find_game_example_images(max_examples=5):
    """
    Return one-column example rows for the submarine game tab.
    """
    for candidate in [PROJECT_ROOT / "data" / "demo_clean", PROJECT_ROOT / "data" / "demo", PROJECT_ROOT / "data" / "test"]:
        if not candidate.exists():
            continue
        examples = []
        direct_images = [
            p for p in sorted(candidate.iterdir())
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
        for p in direct_images:
            examples.append([str(p)])
            if len(examples) >= max_examples:
                return examples
        for cls_dir in sorted(candidate.iterdir()):
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    examples.append([str(p)])
                    break
            if len(examples) >= max_examples:
                return examples
    return []


def build_app():
    css = """
    :root {
        --apple-blue: #007aff;
        --apple-blue-dark: #005ecb;
        --apple-cyan: #32ade6;
        --text-main: #1d1d1f;
        --text-secondary: #6e6e73;
        --surface: rgba(255, 255, 255, 0.78);
        --surface-solid: #ffffff;
        --border: rgba(0, 0, 0, 0.08);
        --shadow: 0 20px 50px rgba(0, 0, 0, 0.10);
    }

    body {
        background:
            radial-gradient(circle at 12% 8%, rgba(0, 122, 255, 0.12), transparent 30%),
            radial-gradient(circle at 85% 15%, rgba(50, 173, 230, 0.12), transparent 28%),
            linear-gradient(180deg, #f5f7fb 0%, #eef2f7 48%, #f8f9fb 100%) !important;
    }

    .gradio-container {
        max-width: 1280px !important;
        margin: auto !important;
        background: transparent !important;
        color: var(--text-main) !important;
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "SF Pro Display",
            "SF Pro Text",
            "Inter",
            "Segoe UI",
            sans-serif !important;
    }

    #main-title {
        padding: 34px 38px;
        border-radius: 34px;
        background:
            linear-gradient(135deg, rgba(255, 255, 255, 0.92), rgba(248, 250, 255, 0.74));
        border: 1px solid rgba(255, 255, 255, 0.70);
        box-shadow: 0 24px 70px rgba(31, 57, 96, 0.16);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        margin-bottom: 26px;
    }

    #main-title h1 {
        font-size: 40px !important;
        line-height: 1.06 !important;
        margin: 0 0 12px 0 !important;
        color: var(--text-main) !important;
        letter-spacing: -0.045em;
        font-weight: 800 !important;
    }

    #main-title p {
        color: var(--text-secondary) !important;
        font-size: 16px !important;
        line-height: 1.65 !important;
        max-width: 980px;
        margin: 0 !important;
    }

    #main-title .highlight {
        color: var(--apple-blue);
        font-weight: 760;
    }

    .panel {
        border-radius: 28px !important;
        background: var(--surface) !important;
        border: 1px solid rgba(255, 255, 255, 0.70) !important;
        box-shadow: var(--shadow) !important;
        padding: 18px !important;
        backdrop-filter: blur(22px);
        -webkit-backdrop-filter: blur(22px);
    }

    h3 {
        color: var(--text-main) !important;
        font-size: 18px !important;
        letter-spacing: -0.02em;
        font-weight: 760 !important;
    }

    .small-note {
        color: var(--text-secondary) !important;
        font-size: 13px !important;
        line-height: 1.65 !important;
    }

    .small-note code {
        background: rgba(0, 0, 0, 0.045) !important;
        color: #2d2d2f !important;
        border-radius: 8px !important;
        padding: 3px 6px !important;
    }

    button.primary,
    .gr-button-primary {
        background: linear-gradient(180deg, #0a84ff 0%, #007aff 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 760 !important;
        min-height: 46px !important;
        box-shadow: 0 10px 26px rgba(0, 122, 255, 0.28) !important;
        transition: all 0.18s ease !important;
    }

    button.primary:hover,
    .gr-button-primary:hover {
        transform: translateY(-1px);
        background: linear-gradient(180deg, #2894ff 0%, #087cff 100%) !important;
        box-shadow: 0 14px 34px rgba(0, 122, 255, 0.34) !important;
    }

    button.primary:active,
    .gr-button-primary:active {
        transform: translateY(0px) scale(0.99);
    }

    label,
    .label,
    .wrap label {
        color: var(--text-main) !important;
        font-weight: 680 !important;
    }

    textarea,
    input {
        background: rgba(255, 255, 255, 0.82) !important;
        color: var(--text-main) !important;
        border-radius: 16px !important;
        border: 1px solid rgba(0, 0, 0, 0.08) !important;
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.03) !important;
    }

    textarea:focus,
    input:focus {
        border: 1px solid rgba(0, 122, 255, 0.48) !important;
        box-shadow: 0 0 0 4px rgba(0, 122, 255, 0.12) !important;
    }

    .prose {
        color: var(--text-main) !important;
    }

    .gallery {
        border-radius: 24px !important;
        overflow: hidden !important;
    }

    /* Component top labels: clean Apple-like pill labels */
    #input-image label,
    #output-gallery label,
    #top-k-slider label,
    #prob-box label,
    #metric-box label,
    #input-image .label-wrap,
    #output-gallery .label-wrap,
    #top-k-slider .label-wrap,
    #prob-box .label-wrap,
    #metric-box .label-wrap,
    #input-image div[data-testid="block-label"],
    #output-gallery div[data-testid="block-label"],
    #top-k-slider div[data-testid="block-label"],
    #prob-box div[data-testid="block-label"],
    #metric-box div[data-testid="block-label"] {
        background: rgba(255, 255, 255, 0.92) !important;
        color: #1d1d1f !important;
        font-weight: 760 !important;
        border-radius: 999px !important;
        border: 1px solid rgba(0, 0, 0, 0.08) !important;
        padding: 6px 14px !important;
        opacity: 1 !important;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.08) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        text-shadow: none !important;
    }

    #input-image label *,
    #output-gallery label *,
    #top-k-slider label *,
    #prob-box label *,
    #metric-box label *,
    #input-image .label-wrap *,
    #output-gallery .label-wrap *,
    #top-k-slider .label-wrap *,
    #prob-box .label-wrap *,
    #metric-box .label-wrap *,
    #input-image div[data-testid="block-label"] *,
    #output-gallery div[data-testid="block-label"] *,
    #top-k-slider div[data-testid="block-label"] *,
    #prob-box div[data-testid="block-label"] *,
    #metric-box div[data-testid="block-label"] * {
        color: #1d1d1f !important;
        font-weight: 760 !important;
        opacity: 1 !important;
    }

    /* Wider fallback for block labels in some Gradio versions */
    div[data-testid="block-label"],
    .block-label,
    .label-wrap {
        background: rgba(255, 255, 255, 0.92) !important;
        color: #1d1d1f !important;
        border-radius: 999px !important;
        font-weight: 760 !important;
        border: 1px solid rgba(0, 0, 0, 0.08) !important;
        opacity: 1 !important;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.08) !important;
    }

    div[data-testid="block-label"] *,
    .block-label *,
    .label-wrap * {
        color: #1d1d1f !important;
        font-weight: 760 !important;
        opacity: 1 !important;
    }

    /* Gallery captions: dark floating capsule for readability */
    div[class*="caption"],
    .gallery-item .caption,
    .thumbnail-item .caption,
    .grid-container .caption,
    .gallery .caption {
        background: rgba(29, 29, 31, 0.88) !important;
        color: #ffffff !important;
        font-weight: 760 !important;
        text-shadow: none !important;
        border-radius: 999px !important;
        padding: 7px 13px !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        opacity: 1 !important;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }

    div[class*="caption"] *,
    .gallery-item .caption *,
    .thumbnail-item .caption *,
    .grid-container .caption *,
    .gallery .caption * {
        color: #ffffff !important;
        font-weight: 760 !important;
        opacity: 1 !important;
    }

    /* Image and gallery cards */
    #input-image,
    #output-gallery {
        border-radius: 24px !important;
        overflow: hidden !important;
    }

    /* Slider styling */
    input[type="range"] {
        accent-color: var(--apple-blue) !important;
    }

    footer {
        display: none !important;
    }

    #game-title {
        padding: 30px 36px;
        border-radius: 30px;
        background: #ffffff;
        border: 1px solid rgba(20, 81, 124, 0.10);
        box-shadow: 0 18px 44px rgba(20, 81, 124, 0.10);
        margin-bottom: 22px;
    }

    #game-title h1 {
        color: #14517C !important;
        font-size: 38px !important;
        line-height: 1.10 !important;
        margin: 0 0 10px 0 !important;
        letter-spacing: -0.035em;
        font-weight: 820 !important;
    }

    #game-title p {
        color: #334155 !important;
        font-size: 15px !important;
        line-height: 1.65 !important;
        margin: 0 !important;
        max-width: 1040px;
    }

    .game-panel {
        border-radius: 26px !important;
        background: #ffffff !important;
        border: 1px solid rgba(20, 81, 124, 0.10) !important;
        box-shadow: 0 16px 42px rgba(15, 23, 42, 0.08) !important;
        padding: 16px !important;
    }

    .game-panel h3,
    .game-panel h2 {
        color: #14517C !important;
    }

    #game-input,
    #plain-submarine,
    #camouflaged-submarine,
    #top1-pattern,
    #blended-pattern {
        border-radius: 20px !important;
        overflow: hidden !important;
    }
    """

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="cyan",
        neutral_hue="slate",
        radius_size="lg",
        text_size="md",
    )

    with gr.Blocks(
        title="Adaptive Camouflage Demo",
        css=css,
        theme=theme,
    ) as demo:
        with gr.Tabs():
            with gr.Tab("Standard Demo"):
                gr.HTML(
                    """
                    <div id="main-title">
                        <h1>Cuttlefish-inspired Adaptive Camouflage System</h1>
                        <p>
                            Upload an underwater background image. The system will run a full pipeline:
                            <span class="highlight">MobileNetV2 classification</span> →
                            <span class="highlight">Top-1 camouflage pattern</span> →
                            <span class="highlight">Probability-blended pattern</span> →
                            <span class="highlight">Grad-CAM interpretation</span> →
                            <span class="highlight">quality metrics</span>.
                        </p>
                    </div>
                    """
                )

                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["panel"]):
                        gr.Markdown("### Input Control")

                        input_image = gr.Image(
                            label="Upload Underwater Background Image",
                            type="pil",
                            height=310,
                            elem_id="input-image",
                        )

                        top_k = gr.Slider(
                            minimum=1,
                            maximum=5,
                            value=DEFAULT_TOP_K,
                            step=1,
                            label="Top-k classes for blended pattern",
                            elem_id="top-k-slider",
                        )

                        blending_mode = gr.Radio(
                            choices=["Manual Top-k", "Adaptive Confidence-aware"],
                            value="Manual Top-k",
                            label="Blending mode",
                        )

                        run_button = gr.Button(
                            "Run Camouflage System",
                            variant="primary",
                        )

                        gr.Markdown(
                            f"""
                            <div class="small-note">
                            <b>Loaded model</b><br>
                            <code>{MODEL_NAME}: {MODEL_PATH}</code><br><br>
                            <b>Device</b>: <code>{DEVICE}</code><br>
                            <b>Input size</b>: <code>{IMAGE_SIZE} × {IMAGE_SIZE}</code><br>
                            <b>Classes</b>: <code>{", ".join(CLASSES)}</code>
                            </div>
                            """
                        )

                    with gr.Column(scale=2, elem_classes=["panel"]):
                        gr.Markdown("### System Outputs")

                        try:
                            gallery = gr.Gallery(
                                label="Input / Top-1 Pattern / Blended Pattern / Grad-CAM",
                                columns=2,
                                height=640,
                                object_fit="contain",
                                elem_id="output-gallery",
                            )
                        except TypeError:
                            gallery = gr.Gallery(
                                label="Input / Top-1 Pattern / Blended Pattern / Grad-CAM",
                                columns=2,
                                height=640,
                                elem_id="output-gallery",
                            )

                with gr.Row():
                    with gr.Column(elem_classes=["panel"]):
                        probabilities = gr.Textbox(
                            label="Classification Probabilities and Blend Weights",
                            lines=13,
                            max_lines=18,
                            elem_id="prob-box",
                        )

                    with gr.Column(elem_classes=["panel"]):
                        metrics = gr.Textbox(
                            label="Camouflage Quality Metrics",
                            lines=18,
                            max_lines=24,
                            elem_id="metric-box",
                        )

                run_button.click(
                    fn=run_demo_pipeline,
                    inputs=[input_image, top_k, blending_mode],
                    outputs=[gallery, probabilities, metrics],
                )

                examples = find_example_images()
                if examples:
                    with gr.Accordion("Example Images", open=False):
                        gr.Examples(
                            examples=examples,
                            inputs=[input_image, top_k],
                        )

                gr.HTML(
                    """
                    <div class="panel small-note" style="margin-top: 18px;">
                        <b>Notes</b><br>
                        MobileNetV2 classification provides the environment probability distribution.
                        The top-1 pattern uses only the most probable class.
                        The probability-blended pattern mixes multiple candidate textures.
                        Adaptive Confidence-aware mode automatically selects top-k and temperature from prediction confidence.
                        Uncertainty detection reports confidence margin and entropy, and Grad-CAM attention metrics describe focus quality.
                        Grad-CAM highlights the regions that contribute most to the MobileNetV2 prediction.
                        The quality score is a heuristic project metric, not perceptual ground truth.
                    </div>
                    """
                )

            with gr.Tab("Submarine Camouflage Game"):
                gr.HTML(
                    """
                    <div id="game-title">
                        <h1>Submarine Camouflage Challenge</h1>
                        <p>
                            Act as a submarine pilot, capture the underwater environment, and apply adaptive camouflage
                            to the submarine shell.
                        </p>
                    </div>
                    """
                )
                gr.Markdown(
                    """
                    ### Submarine Camouflage Challenge

                    You are the pilot of an adaptive camouflage submarine.  
                    Capture the surrounding underwater scene, let the AI classify the environment, and apply the generated camouflage texture to the submarine shell.

                    This is a game-like proof-of-concept demo, not a real submarine deployment system.

                    中文补充：你将扮演潜水艇驾驶员。系统会根据当前海底环境生成伪装纹理，并把纹理应用到潜水艇外壳上。最终得分由 composite camouflage quality score 转换得到。
                    """
                )

                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["game-panel"]):
                        gr.Markdown("### Pilot View / 驾驶员视角")
                        game_input = gr.Image(
                            label="Capture Underwater Environment",
                            type="pil",
                            height=280,
                            elem_id="game-input",
                        )
                        game_button = gr.Button(
                            "Capture & Apply Camouflage",
                            variant="primary",
                        )
                        gr.Markdown(
                            """
                            **Current mission**  
                            Upload or choose a real underwater scene. The AI will classify the environment,
                            generate a camouflage texture, and apply it to the submarine shell.
                            """
                        )
                        game_examples = find_game_example_images()
                        if game_examples:
                            with gr.Accordion("Example Images", open=False):
                                gr.Examples(
                                    examples=game_examples,
                                    inputs=[game_input],
                                )

                    with gr.Column(scale=2, elem_classes=["game-panel"]):
                        gr.Markdown("### Submarine Camouflage View / 潜水艇伪装效果")
                        with gr.Row():
                            plain_submarine = gr.Image(
                                label="Original Submarine",
                                type="pil",
                                height=250,
                                elem_id="plain-submarine",
                            )
                            camouflaged_submarine = gr.Image(
                                label="Camouflaged Submarine",
                                type="pil",
                                height=250,
                                elem_id="camouflaged-submarine",
                            )
                        with gr.Row():
                            game_top1_pattern = gr.Image(
                                label="Top-1 Pattern",
                                type="pil",
                                height=210,
                                elem_id="top1-pattern",
                            )
                            game_blended_pattern = gr.Image(
                                label="Probability-blended Pattern",
                                type="pil",
                                height=210,
                                elem_id="blended-pattern",
                            )

                    with gr.Column(scale=1, elem_classes=["game-panel"]):
                        gr.Markdown("### Mission Control Panel / 任务控制面板")
                        game_predicted_class = gr.Markdown("Predicted class: waiting for capture")
                        game_confidence = gr.Markdown("Confidence: -")
                        game_probability_table = gr.Markdown(
                            "Upload an underwater environment image and press **Capture & Apply Camouflage**."
                        )
                        game_quality_score = gr.Markdown("Quality score: -")
                        game_stealth_score = gr.Markdown("Stealth score: -")
                        game_feedback = gr.Markdown("Mission status: Waiting for pilot input.")

                game_button.click(
                    fn=run_submarine_game,
                    inputs=[game_input],
                    outputs=[
                        plain_submarine,
                        camouflaged_submarine,
                        game_top1_pattern,
                        game_blended_pattern,
                        game_predicted_class,
                        game_confidence,
                        game_probability_table,
                        game_quality_score,
                        game_stealth_score,
                        game_feedback,
                    ],
                )

    return demo


if __name__ == "__main__":
    demo = build_app()
    demo.launch(
        inbrowser=True,
        server_name="127.0.0.1",
        server_port=7860,
    )
