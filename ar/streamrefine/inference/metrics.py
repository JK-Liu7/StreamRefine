"""Image-space metrics matching the portable volume convention."""

from __future__ import annotations
import math
from typing import Any, Mapping, Sequence

METRIC_NAMES = ("mae", "psnr", "ssim", "lpips")


def _batch_5d(value: Any):
    import torch

    tensor = torch.as_tensor(value).detach().float()
    if type(tensor) is not torch.Tensor:
        tensor = tensor.as_subclass(torch.Tensor)
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 5 or int(tensor.shape[1]) != 1:
        raise ValueError(
            f"Metric volumes must be [1,D,H,W] or [B,1,D,H,W], got {tuple(tensor.shape)}"
        )
    return tensor.contiguous()


def crop_to_original_hwd(volume_cdhw: Any, original_shape_hwd: Sequence[int]):
    """Crop end padding while retaining model `[C,D,H,W]` layout."""
    h, w, d = (int(v) for v in original_shape_hwd)
    return volume_cdhw[..., :d, :h, :w].contiguous()


def _ssim(prediction: Any, target: Any, data_range: float) -> float:
    try:
        from monai.metrics import SSIMMetric
    except ImportError as exc:
        raise RuntimeError("MONAI is required for the configured SSIM metric") from exc
    metric = SSIMMetric(spatial_dims=3, data_range=float(data_range), reduction="mean")
    value = metric(prediction, target)
    return float(value.mean().item())


def axial_slice_wise_lpips(
    prediction: Any, target: Any, *, batch_size: int = 16, model: Any = None
) -> float:
    """portable-compatible 2D LPIPS over the first (axial/depth) spatial axis."""
    import torch

    pred = _batch_5d(prediction)
    gt = _batch_5d(target)
    if pred.shape != gt.shape:
        raise ValueError("LPIPS prediction and target shapes differ")
    if model is None:
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError(
                "The lpips package is required when metrics.lpips=true"
            ) from exc
        model = lpips.LPIPS(net="alex").to(pred.device).eval()
        model.requires_grad_(False)
    total, count = (0.0, 0)
    for batch_index in range(pred.shape[0]):
        pred_slices = pred[batch_index].permute(1, 0, 2, 3).repeat(1, 3, 1, 1)
        gt_slices = gt[batch_index].permute(1, 0, 2, 3).repeat(1, 3, 1, 1)
        for start in range(0, pred_slices.shape[0], int(batch_size)):
            with torch.inference_mode():
                values = model(
                    pred_slices[start : start + int(batch_size)],
                    gt_slices[start : start + int(batch_size)],
                )
            total += float(values.float().sum().item())
            count += int(values.numel())
    return total / max(1, count)


def compute_volume_metrics(
    prediction: Any,
    target: Any,
    *,
    enabled: Mapping[str, Any] | None = None,
    data_range: float = 2.0,
    lpips_model: Any = None,
    lpips_batch_size: int = 16,
) -> dict[str, float]:
    import torch

    pred = _batch_5d(prediction)
    gt = _batch_5d(target).to(pred.device)
    if pred.shape != gt.shape:
        raise ValueError(
            f"Metric shapes differ: prediction={tuple(pred.shape)}, target={tuple(gt.shape)}"
        )
    if not torch.isfinite(pred).all() or not torch.isfinite(gt).all():
        raise ValueError("Metric inputs contain NaN or Inf")
    settings = dict(enabled or {name: True for name in METRIC_NAMES})
    result: dict[str, float] = {}
    error = pred - gt
    if bool(settings.get("mae", True)):
        result["mae"] = float(error.abs().mean().item())
    if bool(settings.get("psnr", True)):
        mse = float(error.square().mean().item())
        result["psnr"] = (
            math.inf
            if mse == 0.0
            else 20.0 * math.log10(float(data_range)) - 10.0 * math.log10(mse)
        )
    if bool(settings.get("ssim", True)):
        result["ssim"] = _ssim(pred, gt, float(data_range))
    if bool(settings.get("lpips", True)):
        result["lpips"] = axial_slice_wise_lpips(
            pred, gt, batch_size=int(lpips_batch_size), model=lpips_model
        )
    return result
