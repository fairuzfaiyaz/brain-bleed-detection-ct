"""Pretrained 2D CNN with six yes/no outputs, and its heatmap."""

import torch
import torch.nn.functional as F
import torchvision

from . import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(pretrained=True):
    """ResNet-50 pretrained on ImageNet, with a new 6-output layer."""
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def normalize(images):
    """uint8 N x H x W x 3 -> float N x 3 x H x W with ImageNet statistics."""
    x = images.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def save_checkpoint(path, model, config):
    torch.save({"model": model.state_dict(), "config": config, "classes": CLASSES}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["classes"] != CLASSES:
        raise ValueError(f"unexpected classes in checkpoint: {ck['classes']}")
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["config"]


@torch.no_grad()
def predict_with_heatmaps(model, images):
    """Probabilities (N x 6) and heatmaps (N x 6 x H x W, each scaled to 0..1).

    ResNet ends in average pooling and one linear layer. For that shape Grad-CAM
    has a closed form: weight the last feature maps by the output's own weights.
    """
    features = {}
    hook = model.layer4.register_forward_hook(lambda m, i, o: features.update(a=o))
    try:
        probs = torch.sigmoid(model(normalize(images)).float())
    finally:
        hook.remove()
    cam = torch.einsum("ck,nkhw->nchw", model.fc.weight.float(), features["a"].float())
    cam = F.interpolate(cam.relu(), size=images.shape[1:3], mode="bilinear",
                        align_corners=False)
    return probs, cam / cam.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
