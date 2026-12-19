import copy
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.logger import get_logger
from utils.init_func import init_weight

logger = get_logger()

# Match the presets in dual_vmamba.py. Using RGBXTransformer directly allows
# selecting a checkpoint without loading the preset's hard-coded path first.
# Each entry gives the first width, third stage depth, drop path and weights.
_VARIANTS = {
    "relgnet_tiny": (96, 9, 0.2, "vssmtiny_dp01_ckpt_epoch_292.pth"),
    "relgnet_small": (96, 27, 0.3, "vssmsmall_dp03_ckpt_epoch_238.pth"),
    "relgnet_base": (128, 27, 0.6, "vssmbase_dp06_ckpt_epoch_241.pth"),
}
_ALIASES = {
    "sigma_tiny": "relgnet_tiny",
    "sigma_small": "relgnet_small",
    "sigma_base": "relgnet_base",
}
_DEFAULT_LOSS = object()


def _checkpoint(cfg, filename, training):
    """None or an empty string preserves the default training preset."""
    value = getattr(cfg, "pretrained_model", None)
    if value is False:
        return None
    if value is None or value == "":
        if not training:
            return None
        value = True
    path = (Path("pretrained") / "vmamba" / filename
            if value is True else Path(value).expanduser())
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.is_file():
        raise FileNotFoundError(
            f"VMamba checkpoint not found: {path}. Set cfg.pretrained_model "
            "to the correct file, or False to skip backbone pretraining."
        )
    return path


class EncoderDecoder(nn.Module):
    """Return logits without labels and the segmentation loss with labels."""

    def __init__(self, cfg=None, criterion=_DEFAULT_LOSS, norm_layer=nn.BatchNorm2d):
        super().__init__()
        if cfg is None:
            raise ValueError("EncoderDecoder requires a dataset configuration.")
        name = _ALIASES.get(cfg.backbone, cfg.backbone)
        if name not in _VARIANTS:
            raise ValueError(
                f"Unknown backbone {cfg.backbone!r}. Choose from {', '.join(_VARIANTS)}."
            )
        if cfg.decoder != "MambaDecoder":
            raise ValueError(f"Expected MambaDecoder, got {cfg.decoder!r}.")

        from .encoders.dual_vmamba import RGBXTransformer
        from .decoders.MambaDecoder import MambaDecoder

        dim, depth, drop_path, filename = _VARIANTS[name]
        checkpoint = _checkpoint(cfg, filename, training=criterion is not None)
        self.channels = [dim * (2 ** i) for i in range(4)]
        self.norm_layer = norm_layer
        self.aux_head = None
        self.deep_supervision = False

        logger.info(f"Building {name} with MambaDecoder")
        self.backbone = RGBXTransformer(
            dims=dim,
            depths=[2, 2, depth, 2],
            mlp_ratio=0.0,
            downsample_version="v1",
            drop_path_rate=drop_path,
            pretrained=None,
        )
        if checkpoint is not None:
            self._load_backbone(checkpoint)

        self.decode_head = MambaDecoder(
            img_size=[cfg.image_height, cfg.image_width],
            in_channels=self.channels,
            num_classes=cfg.num_classes,
            embed_dim=self.channels[0],
            deep_supervision=self.deep_supervision,
        )
        if criterion is _DEFAULT_LOSS:
            criterion = nn.CrossEntropyLoss(reduction="mean", ignore_index=255)
        self.criterion = criterion
        if criterion is not None:
            self.init_weights(cfg)

    def _load_backbone(self, path):
        """Load VMamba classification weights once, allowing head differences."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise TypeError(f"Expected a VMamba state dictionary in {path}.")
        weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        if not isinstance(weights, Mapping):
            raise TypeError(f"Invalid VMamba state dictionary in {path}.")
        if weights and all(key.startswith("module.") for key in weights):
            weights = {key[7:]: value for key, value in weights.items()}
        encoder = self.backbone.vssm
        # VSSM._load_from_state_dict maps legacy VMamba key names.
        result = encoder.load_state_dict(weights, strict=False)
        missing = set(result.missing_keys)
        if not any(k.startswith("layers.") and k not in missing
                   for k in encoder.state_dict()):
            raise ValueError(f"No VMamba stage weights matched {path}.")
        logger.info(f"Loaded VMamba weights from {path}")
        missing_body = sorted(k for k in missing if not k.startswith("outnorm"))
        if missing_body:
            logger.warning(f"Missing {len(missing_body)} backbone keys: {missing_body[:5]}")
        extra = [k for k in result.unexpected_keys if not k.startswith("classifier.")]
        if extra:
            logger.warning(f"Unexpected {len(extra)} backbone keys: {extra[:5]}")

    def init_weights(self, cfg, pretrained=None):
        """Initialize the decoder, optionally loading an explicit VMamba file."""
        if pretrained:
            self._load_backbone(pretrained)
        init_weight(
            self.decode_head, nn.init.kaiming_normal_, self.norm_layer,
            cfg.bn_eps, cfg.bn_momentum, mode="fan_in", nonlinearity="relu",
        )

    def encode_decode(self, rgb, modal_x):
        features = self.backbone(rgb, modal_x)
        logits = self.decode_head(features)
        return F.interpolate(
            logits, size=rgb.shape[2:], mode="bilinear", align_corners=False
        )

    def forward(self, rgb, modal_x, label=None):
        logits = self.encode_decode(rgb, modal_x)
        if label is None:
            return logits
        if self.criterion is None:
            raise ValueError("Provide a criterion when passing labels.")
        return self.criterion(logits, label.long())

    def flops(self, shape=(3, 480, 640)):
        """Estimate FLOPs for a single RGB/X pair. Divide by 1e9 for GFLOPs."""
        from fvcore.nn import flop_count

        operations = {
            "aten::silu": None,
            "aten::neg": None,
            "aten::exp": None,
            "aten::flip": None,
            "prim::PythonOp.CrossScan": None,
            "prim::PythonOp.CrossMerge": None,
        }
        for op in ("SelectiveScan", "SelectiveScanFn", "SelectiveScanMamba",
                   "SelectiveScanOflex", "SelectiveScanCore", "SelectiveScanNRow"):
            operations[f"prim::PythonOp.{op}"] = selective_scan_flop_jit

        model = copy.deepcopy(self).cuda().eval()
        device = next(model.parameters()).device
        inputs = tuple(torch.randn((1, *shape), device=device) for _ in range(2))
        with torch.no_grad():
            counts, unsupported = flop_count(
                model=model, inputs=inputs, supported_ops=operations
            )
        if unsupported:
            logger.warning(f"Operators excluded from FLOPs: {dict(unsupported)}")
        return sum(counts.values()) * 1e9


# VMamba selective scan estimate. Retain the original public helper names.
def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True,
                            with_Z=False, with_complex=False):
    if with_complex:
        raise ValueError("Complex-valued selective scan is unsupported.")
    return B * L * D * (9 * N + int(with_D) + int(with_Z))


def selective_scan_flop_jit(inputs, outputs):
    batch, channels, length = inputs[0].type().sizes()
    state = inputs[2].type().sizes()[1]
    return flops_selective_scan_fn(B=batch, D=channels, L=length, N=state)
