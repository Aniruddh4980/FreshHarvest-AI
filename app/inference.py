from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

PRODUCE = ["Banana", "Lemon", "Lulo", "Mango", "Orange", "Strawberry", "Tamarillo", "Tomato"]
CLASSES = [f"{s}_{p}" for p in PRODUCE for s in ["F", "S"]]
SPOILED_INDICES = [i for i, c in enumerate(CLASSES) if c.startswith("S_")]
FRESH_INDICES = [i for i, c in enumerate(CLASSES) if c.startswith("F_")]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def build_classifier(arch: str = "efficientnet_v2_s", num_classes: int = 16) -> Tuple[nn.Module, nn.Module]:
    if arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        target_layer = model.features[-1]
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        target_layer = model.features[-1]
    elif arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        target_layer = model.features[-1]
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model, target_layer


def load_trained_model(weights_path: str, arch: str = "efficientnet_v2_s", device: torch.device | None = None) -> Tuple[nn.Module, nn.Module]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, target_layer = build_classifier(arch=arch, num_classes=len(CLASSES))
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, target_layer


def _jet_colormap(heatmap_01: np.ndarray) -> np.ndarray:
    """Pure NumPy jet-like RGB colormap in uint8 [H, W, 3] without requiring matplotlib."""
    x = np.clip(heatmap_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


class GradCAMExplainer:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_handle = target_layer.register_forward_hook(self._on_forward)
        self._bwd_handle = target_layer.register_full_backward_hook(self._on_backward)

    def _on_forward(self, module, inp, out):
        self.activations = out.detach()

    def _on_backward(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def compute(self, input_tensor: torch.Tensor, target_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[:, target_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def analyze_produce_image(
    pil_image: Image.Image,
    model: nn.Module,
    target_layer: nn.Module,
    device: torch.device,
    spoilage_threshold: float = 0.35,
    overlay_alpha: float = 0.45,
) -> Dict:
    rgb_image = pil_image.convert("RGB")
    resized_rgb = rgb_image.resize((224, 224), Image.Resampling.BILINEAR)
    input_tensor = EVAL_TRANSFORM(rgb_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_idx = int(np.argmax(probs))
    top_class = CLASSES[top_idx]
    top_conf = float(probs[top_idx])

    p_spoiled = float(probs[SPOILED_INDICES].sum())
    p_fresh = float(probs[FRESH_INDICES].sum())
    is_spoiled = p_spoiled > spoilage_threshold

    # Aggregate fruit-level probabilities (F_<fruit> + S_<fruit>)
    fruit_scores: List[Tuple[str, float, float, float]] = []
    for i, fruit in enumerate(PRODUCE):
        f_prob = float(probs[2 * i])
        s_prob = float(probs[2 * i + 1])
        fruit_scores.append((fruit, f_prob + s_prob, f_prob, s_prob))
    fruit_scores.sort(key=lambda item: item[1], reverse=True)
    detected_fruit = fruit_scores[0][0]

    # Explain either the predicted spoiled class or top predicted class
    explain_idx = top_idx
    if is_spoiled and not top_class.startswith("S_"):
        spoiled_top = int(SPOILED_INDICES[int(np.argmax(probs[SPOILED_INDICES]))])
        explain_idx = spoiled_top

    explainer = GradCAMExplainer(model, target_layer)
    try:
        heatmap = explainer.compute(input_tensor, target_idx=explain_idx)
    finally:
        explainer.close()

    base_arr = np.asarray(resized_rgb, dtype=np.float32)
    jet_arr = _jet_colormap(heatmap).astype(np.float32)
    blended = np.clip((1.0 - overlay_alpha) * base_arr + overlay_alpha * jet_arr, 0, 255).astype(np.uint8)

    top5_indices = np.argsort(probs)[::-1][:5]
    top5 = [
        {
            "class": CLASSES[int(idx)],
            "state": "Spoiled" if CLASSES[int(idx)].startswith("S_") else "Fresh",
            "fruit": CLASSES[int(idx)].split("_", 1)[1],
            "probability": float(probs[int(idx)]),
        }
        for idx in top5_indices
    ]

    return {
        "decision": "SPOILED" if is_spoiled else "FRESH",
        "action": "REJECT FROM LINE" if is_spoiled else "PASS TO PACKING",
        "detected_fruit": detected_fruit,
        "predicted_class": top_class,
        "explained_class": CLASSES[explain_idx],
        "class_confidence": top_conf,
        "p_spoiled": p_spoiled,
        "p_fresh": p_fresh,
        "threshold": spoilage_threshold,
        "top5": top5,
        "fruit_breakdown": fruit_scores,
        "resized_rgb": resized_rgb,
        "heatmap_rgb": Image.fromarray(_jet_colormap(heatmap)),
        "overlay_rgb": Image.fromarray(blended),
    }
