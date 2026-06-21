from __future__ import annotations

import threading
import uuid
from pathlib import Path

import numpy as np

cv2 = None
torch = None
xrv = None
Image = None


_MODEL = None
_MODEL_LOCK = threading.Lock()

TB_FINDING_WEIGHTS = {
    "Infiltration": 0.30,
    "Pneumonia": 0.25,
    "Consolidation": 0.20,
    "Fibrosis": 0.15,
    "Nodule": 0.05,
    "Mass": 0.05,
}

ACTIVE_FINDING_THRESHOLD = 0.20
SUSPECTED_THRESHOLD = 0.45
POSITIVE_THRESHOLD = 0.75


def _ensure_dependencies() -> None:
    global cv2, torch, xrv, Image
    if cv2 is None:
        import cv2 as cv2_module
        cv2 = cv2_module
    if torch is None:
        import torch as torch_module
        torch = torch_module
    if xrv is None:
        import torchxrayvision as xrv_module
        xrv = xrv_module
    if Image is None:
        from PIL import Image as image_module
        Image = image_module


def _load_model():
    _ensure_dependencies()
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                model = xrv.models.DenseNet(weights="densenet121-res224-nih")
                model.eval()
                _MODEL = model
    return _MODEL


def _load_image(image_path: str) -> np.ndarray:
    _ensure_dependencies()
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"X-ray file not found: {image_path}")
    return np.array(Image.open(path).convert("L"))


def _preprocess(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _ensure_dependencies()
    resized = cv2.resize(image, (224, 224))
    # TorchXRayVision models are trained on normalized raw X-rays. Heavy
    # contrast enhancement makes ribs/noise look pathological and caused
    # false TB positives, so keep preprocessing intentionally conservative.
    normalized = resized.astype(np.float32)
    normalized = (normalized / 255.0) * 2048 - 1024
    return normalized, resized


def _calculate_tb_score(predictions: dict[str, float]) -> tuple[float, list[str]]:
    weighted_score = 0.0
    total_weight = 0.0
    found_names: list[str] = []
    for finding, weight in TB_FINDING_WEIGHTS.items():
        finding_score = max(0.0, min(1.0, float(predictions.get(finding, 0.0))))
        weighted_score += weight * finding_score
        total_weight += weight
        if finding_score >= ACTIVE_FINDING_THRESHOLD:
            found_names.append(finding)

    score = weighted_score / (total_weight or 1.0)

    # Conservative evidence bonuses. The NIH model is not a TB classifier, so
    # multiple compatible findings should raise suspicion, not force diagnosis.
    if len(found_names) >= 3:
        score += 0.10
    elif len(found_names) == 2:
        score += 0.05
    if "Infiltration" in found_names and "Fibrosis" in found_names:
        score += 0.08
    if "Pneumonia" in found_names and "Consolidation" in found_names:
        score += 0.05

    return min(float(score), 1.0), found_names


def _severity(score: float) -> str:
    if score >= POSITIVE_THRESHOLD:
        return "Severe"
    if score >= 0.60:
        return "Moderate"
    if score >= SUSPECTED_THRESHOLD:
        return "Mild"
    return "None"


def _classify_tb(model_score: float, patch_score: float, active_findings: list[str]) -> tuple[str, float, str]:
    combined = (model_score * 0.78) + (patch_score * 0.22)
    has_lung_pattern = len(active_findings) >= 2
    has_strong_pattern = len(active_findings) >= 3

    if combined >= POSITIVE_THRESHOLD and has_strong_pattern and patch_score >= 0.20:
        return "TB Positive", combined, "high"
    if combined >= SUSPECTED_THRESHOLD and (has_lung_pattern or patch_score >= 0.25):
        return "TB Suspected", combined, "medium"
    return "Normal", combined, "low"


def _white_patch_analysis(image: np.ndarray) -> dict:
    h, w = image.shape
    spine_mask = np.ones_like(image, dtype=np.uint8)
    spine_mask[:, int(w * 0.42):int(w * 0.58)] = 0
    masked = image * spine_mask

    _, thresh = cv2.threshold(masked, 220, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.dilate(cv2.erode(thresh, kernel, iterations=2), kernel, iterations=2)

    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    patches = []
    valid_area = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 800:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect_ratio = bw / (bh + 1e-5)
        if aspect_ratio > 4.0 or y > h * 0.80:
            continue
        valid_area += area
        side = "Left Lung" if x + bw // 2 < w // 2 else "Right Lung"
        cy = y + bh // 2
        zone = "Upper" if cy < h // 3 else "Mid" if cy < (2 * h) // 3 else "Lower"
        risk = "High" if area > 3000 else "Moderate" if area > 1500 else "Low"
        patches.append({
            "location": f"{zone} {side}",
            "risk": risk,
            "area": int(area),
            "bbox": [int(x), int(y), int(bw), int(bh)],
        })

    patches = sorted(patches, key=lambda item: item["area"], reverse=True)[:5]
    bilateral = any("Left" in p["location"] for p in patches) and any("Right" in p["location"] for p in patches)
    upper_lobe = any("Upper" in p["location"] for p in patches)
    patch_risk_score = min(len(patches) * 0.08 + (0.15 if bilateral else 0) + (0.10 if upper_lobe else 0), 0.65)
    opacity = valid_area / float(image.size)
    
    return {
        "opacity_percentage": round(opacity, 2),
        "total_patches": len(patches),
        "patches": patches,
        "bilateral": bilateral,
        "upper_lobe": upper_lobe,
        "patch_risk_score": round(patch_risk_score, 4),
    }


def _generate_heatmap(model, tensor, pred_dict: dict[str, float], display_image: np.ndarray, output_dir: Path, is_tb_positive: bool = False) -> tuple[str | None, dict]:
    activations = {}
    gradients = {}

    def forward_hook(_, __, output):
        activations["features"] = output

    def backward_hook(_, __, grad_output):
        gradients["features"] = grad_output[0]

    target_layer = model.features.denseblock4
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        tensor.requires_grad_(True)
        output = model(tensor)
        pathology_list = list(model.pathologies)
        combined = np.zeros((7, 7), dtype=np.float32)
        total_weight = 0.0

        for pathology, weight in TB_FINDING_WEIGHTS.items():
            if pathology not in pathology_list or pred_dict.get(pathology, 0.0) <= 0.05:
                continue
            idx = pathology_list.index(pathology)
            model.zero_grad()
            output[0][idx].backward(retain_graph=True)
            grads = gradients["features"].detach().cpu().numpy()[0]
            acts = activations["features"].detach().cpu().numpy()[0]
            pooled = grads.mean(axis=(1, 2))
            heatmap = np.zeros(acts.shape[1:], dtype=np.float32)
            for channel, channel_weight in enumerate(pooled):
                heatmap += channel_weight * acts[channel]
            heatmap = np.maximum(heatmap, 0)
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            weighted = weight * float(pred_dict[pathology])
            combined += heatmap * weighted
            total_weight += weighted

        if total_weight > 0:
            combined = combined / total_weight
            
        combined = np.maximum(combined, 0)
        if combined.max() > 0:
            combined /= combined.max()
            
        # Threshold to remove low-confidence noise
        combined[combined < 0.4] = 0
            
        resized = cv2.resize(combined, (224, 224))
        original_rgb = np.stack([display_image] * 3, axis=-1)
        if is_tb_positive:
            colored = cv2.applyColorMap(np.uint8(255 * resized), cv2.COLORMAP_JET)
            colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            superimposed = cv2.addWeighted(original_rgb, 0.6, colored, 0.4, 0)
        else:
            superimposed = original_rgb

        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex}_heatmap.png"
        heatmap_path = output_dir / filename
        cv2.imwrite(str(heatmap_path), cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))

        h, w = resized.shape
        analysis = {
            "left_lung_mean": round(float(resized[:, : w // 3].mean()), 4),
            "right_lung_mean": round(float(resized[:, 2 * w // 3:].mean()), 4),
            "upper_zone_mean": round(float(resized[: h // 2, :].mean()), 4),
            "lower_zone_mean": round(float(resized[h // 2:, :].mean()), 4),
        }
        analysis["most_suspicious"] = (
            "Left Lung" if analysis["left_lung_mean"] > analysis["right_lung_mean"] else "Right Lung"
        )
        return str(heatmap_path), analysis
    finally:
        fh.remove()
        bh.remove()


def analyze_xray(image_path: str, output_dir: str = "data/outputs") -> dict:
    _ensure_dependencies()
    raw_image = _load_image(image_path)
    processed, display_image = _preprocess(raw_image)
    model = _load_model()
    tensor = torch.from_numpy(processed[np.newaxis, np.newaxis, :, :]).float()

    with torch.no_grad():
        predictions = model(tensor)[0].detach().cpu().numpy()

    pred_dict = {name: float(value) for name, value in zip(model.pathologies, predictions)}
    model_score, active_findings = _calculate_tb_score(pred_dict)
    white_patches = _white_patch_analysis(display_image)
    prediction, tb_score, risk_level = _classify_tb(
        model_score,
        white_patches["patch_risk_score"],
        active_findings,
    )
    confidence = tb_score if prediction != "Normal" else 1.0 - tb_score
    heatmap_path, heatmap_analysis = _generate_heatmap(model, tensor, pred_dict, display_image, Path(output_dir), prediction != "Normal")

    return {
        "tb_score": round(tb_score * 100, 2),
        "tb_score_raw": round(tb_score, 4),
        "model_score_raw": round(model_score, 4),
        "prediction": prediction,
        "confidence": round(float(confidence), 4),
        "risk_level": risk_level,
        "severity": _severity(tb_score),
        "active_findings": active_findings,
        "heatmap_path": heatmap_path,
        "white_patch_analysis": white_patches,
        "heatmap_analysis": heatmap_analysis,
        "tb_findings": {key: round(float(value), 4) for key, value in pred_dict.items()},
    }
