"""
Adaptive blending, uncertainty, and Grad-CAM attention utilities.

The functions in this module are intentionally torch-free so they can be used
by Web Demo callbacks and experiment scripts even when deep-learning
dependencies are unavailable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdaptiveBlendDecision:
    confidence_level: str
    top_k: int
    temperature: float
    reason: str


def select_adaptive_blending(top1_confidence: float) -> AdaptiveBlendDecision:
    """
    Pick top_k and temperature from top-1 confidence.

    High confidence keeps the blend sharper; low confidence uses more classes
    and a warmer temperature to avoid an over-hard camouflage choice.
    """
    if top1_confidence >= 0.75:
        return AdaptiveBlendDecision(
            confidence_level="high",
            top_k=2,
            temperature=0.6,
            reason="High confidence: use a sharper two-class blend.",
        )
    if top1_confidence >= 0.45:
        return AdaptiveBlendDecision(
            confidence_level="medium",
            top_k=3,
            temperature=1.0,
            reason="Medium confidence: use the standard top-3 blend.",
        )
    return AdaptiveBlendDecision(
        confidence_level="low",
        top_k=4,
        temperature=1.35,
        reason="Low confidence: use a wider, smoother blend.",
    )


def temperature_adjusted_weights(prob_dict: dict[str, float], top_k: int, temperature: float) -> dict[str, float]:
    """
    Apply temperature softmax to top-k probabilities.

    The input probabilities are converted to log-probabilities before dividing
    by temperature. Returned weights sum to one.
    """
    items = sorted(prob_dict.items(), key=lambda item: item[1], reverse=True)[:top_k]
    if not items:
        return {}

    labels = [label for label, _prob in items]
    probs = np.array([max(float(prob), 1e-12) for _label, prob in items], dtype=np.float64)
    logits = np.log(probs) / max(float(temperature), 1e-6)
    logits = logits - logits.max()
    weights = np.exp(logits)
    weights = weights / max(weights.sum(), 1e-12)
    return {label: float(weight) for label, weight in zip(labels, weights)}


def adaptive_blend_weights(prob_dict: dict[str, float]) -> tuple[AdaptiveBlendDecision, dict[str, float]]:
    top1_confidence = max(prob_dict.values()) if prob_dict else 0.0
    decision = select_adaptive_blending(top1_confidence)
    weights = temperature_adjusted_weights(prob_dict, decision.top_k, decision.temperature)
    return decision, weights


def uncertainty_metrics(prob_dict: dict[str, float]) -> dict[str, float | str]:
    """
    Compute confidence, margin, entropy, normalized entropy, and label.
    """
    if not prob_dict:
        return {
            "top1_confidence": 0.0,
            "top2_confidence": 0.0,
            "margin": 0.0,
            "entropy": 0.0,
            "normalized_entropy": 1.0,
            "uncertainty_label": "Possible out-of-distribution or mixed scene",
            "recommendation": "Use adaptive blending and inspect the input image.",
        }

    values = np.array([max(float(v), 1e-12) for v in prob_dict.values()], dtype=np.float64)
    values = values / values.sum()
    sorted_values = np.sort(values)[::-1]
    top1 = float(sorted_values[0])
    top2 = float(sorted_values[1]) if len(sorted_values) > 1 else 0.0
    margin = top1 - top2
    entropy = float(-np.sum(values * np.log(values)))
    normalized_entropy = float(entropy / math.log(len(values))) if len(values) > 1 else 0.0

    if top1 >= 0.75 and margin >= 0.25 and normalized_entropy <= 0.55:
        label = "Reliable prediction"
        recommendation = "Manual top-k or adaptive blending are both acceptable."
    elif top1 >= 0.50 and margin >= 0.12 and normalized_entropy <= 0.75:
        label = "Moderately reliable prediction"
        recommendation = "Adaptive blending is recommended for a smoother transition."
    elif top1 >= 0.35 and normalized_entropy <= 0.90:
        label = "Uncertain prediction"
        recommendation = "Use adaptive blending and mention uncertainty in the demo."
    else:
        label = "Possible out-of-distribution or mixed scene"
        recommendation = "Use adaptive blending; consider human review of this sample."

    return {
        "top1_confidence": top1,
        "top2_confidence": top2,
        "margin": float(margin),
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "uncertainty_label": label,
        "recommendation": recommendation,
    }


def format_uncertainty_text(metrics: dict[str, float | str]) -> str:
    return (
        "Uncertainty Detection\n"
        "---------------------\n"
        f"Top-1 confidence      : {float(metrics['top1_confidence']):.4f}\n"
        f"Top-2 confidence      : {float(metrics['top2_confidence']):.4f}\n"
        f"Margin                : {float(metrics['margin']):.4f}\n"
        f"Entropy               : {float(metrics['entropy']):.4f}\n"
        f"Normalized entropy    : {float(metrics['normalized_entropy']):.4f}\n"
        f"Label                 : {metrics['uncertainty_label']}\n"
        f"Recommendation        : {metrics['recommendation']}"
    )


def gradcam_attention_metrics(heatmap: np.ndarray | None) -> dict[str, float | str]:
    """
    Compute attention concentration metrics from a Grad-CAM heatmap.
    """
    if heatmap is None:
        return {
            "attention_entropy": 0.0,
            "high_attention_area_ratio": 0.0,
            "center_bias_score": 0.0,
            "focus_quality_label": "Grad-CAM unavailable",
            "attention_explanation": "Grad-CAM could not be generated in the current environment.",
        }

    arr = np.asarray(heatmap, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    arr = arr - np.nanmin(arr)
    max_value = np.nanmax(arr)
    if not np.isfinite(max_value) or max_value <= 1e-12:
        return {
            "attention_entropy": 0.0,
            "high_attention_area_ratio": 0.0,
            "center_bias_score": 0.0,
            "focus_quality_label": "Diffuse or empty attention",
            "attention_explanation": "The heatmap has almost no usable activation.",
        }
    arr = arr / max_value

    probs = arr.reshape(-1)
    probs = probs / max(probs.sum(), 1e-12)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / math.log(len(probs)))
    high_area = float(np.mean(arr >= 0.60))

    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    dist = dist / max(dist.max(), 1e-12)
    weighted_dist = float(np.sum(dist.reshape(-1) * probs))
    center_bias = float(np.clip(1.0 - weighted_dist, 0.0, 1.0))

    if entropy <= 0.45 and 0.03 <= high_area <= 0.35:
        label = "Focused attention"
        explanation = "The model focuses on a limited region with clear discriminative evidence."
    elif entropy <= 0.70:
        label = "Moderately focused attention"
        explanation = "The model attention is reasonably concentrated but still covers multiple regions."
    else:
        label = "Diffuse attention"
        explanation = "The model attention is spread broadly; prediction may rely on weak or mixed cues."

    return {
        "attention_entropy": entropy,
        "high_attention_area_ratio": high_area,
        "center_bias_score": center_bias,
        "focus_quality_label": label,
        "attention_explanation": explanation,
    }


def format_attention_text(metrics: dict[str, float | str]) -> str:
    return (
        "Grad-CAM Attention Metrics\n"
        "--------------------------\n"
        f"Attention entropy       : {float(metrics['attention_entropy']):.4f}\n"
        f"High-attention area     : {float(metrics['high_attention_area_ratio']):.4f}\n"
        f"Center-bias score       : {float(metrics['center_bias_score']):.4f}\n"
        f"Focus quality label     : {metrics['focus_quality_label']}\n"
        f"Explanation             : {metrics['attention_explanation']}"
    )
