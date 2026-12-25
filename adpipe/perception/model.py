"""MobileNetV3-Large encoder + slim U-Net decoder. Normalisation is inside the model, so the
exported ONNX file takes plain RGB in [0, 1] and cannot be fed with mismatched preprocessing."""
import segmentation_models_pytorch as smp
import torch
from torch import nn

from .. import config as C


class SegNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.net = smp.Unet("tu-mobilenetv3_large_100", encoder_weights=True if pretrained else None,
                            decoder_channels=(128, 64, 48, 32, 16), classes=len(C.CLASSES))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def load_checkpoint(path=C.SEG / "best.pt") -> "SegNet":
    m = SegNet(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return m.eval()
