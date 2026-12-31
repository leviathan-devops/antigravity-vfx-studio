"""RTX 4080 GPU VFX kernels: linear-light colorimetry, @torch.compile, @triton.jit, RK4 physics, and multi-clip splice."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Canonical semantic preserve_lock -> normalized holdout boxes [x0, y0, x1, y1].
PRESERVE_LOCK_HOLDOUT_BOXES: dict[str, list[list[float]]] = {
    "face_identity": [[0.34, 0.14, 0.66, 0.37]],
    "eyes_teeth": [[0.39, 0.22, 0.61, 0.34]],
    "hair_strands": [[0.25, 0.12, 0.75, 0.23], [0.24, 0.24, 0.36, 0.52]],
    "jewelry_necklace": [[0.42, 0.38, 0.58, 0.47]],
    "hands_fingers": [[0.18, 0.62, 0.72, 0.82]],
    "rigid_bg": [[0.0, 0.0, 0.18, 0.55], [0.82, 0.0, 1.0, 0.55]],
}


def preserve_locks_to_holdout_regions(
    preserve_locks: list[str] | tuple[str, ...] | None,
    explicit_regions: list[list[float]] | None = None,
) -> list[list[float]]:
    """Expand semantic preserve_lock bits into concrete normalized holdout boxes."""
    merged: list[list[float]] = []
    if explicit_regions:
        for box in explicit_regions:
            merged.append([float(v) for v in box])
    for lock in preserve_locks or ():
        for box in PRESERVE_LOCK_HOLDOUT_BOXES.get(str(lock), ()):
            if box not in merged:
                merged.append(list(box))
    return merged


# ---------------------------------------------------------------------------
# Colorimetry & Compositing Primitives (VFX-AX-01, VFX-AX-03, VFX-AX-04)
# ---------------------------------------------------------------------------


def bt709_eotf(x: torch.Tensor) -> torch.Tensor:
    """Rec.709 EOTF: encoded [0, 1] -> linear-light [0, 1]."""
    xc = x.clamp(0.0, 1.0)
    low = xc * (1.0 / 4.5)
    high = torch.pow(((xc + 0.099) * (1.0 / 1.099)).clamp_min(1e-7), 1.0 / 0.45)
    return torch.where(xc < 0.081, low, high)


def bt709_oetf(x: torch.Tensor) -> torch.Tensor:
    """Rec.709 OETF: linear-light [0, 1] -> encoded [0, 1]."""
    xc = x.clamp(0.0, 1.0)
    low = xc * 4.5
    high = 1.099 * torch.pow(xc.clamp_min(1e-7), 0.45) - 0.099
    return torch.where(xc < 0.018, low, high).clamp(0.0, 1.0)


def linear_light_pipeline(
    frame_enc: torch.Tensor,
    op_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Execute any spatial/blend/specular op strictly in BT.709 linear-light float32."""
    lin = bt709_eotf(frame_enc.to(torch.float32))
    out_lin = op_fn(lin)
    return bt709_oetf(out_lin)


def premult_over_linear(
    fg_lin: torch.Tensor,
    bg_lin: torch.Tensor,
    alpha: torch.Tensor,
    already_premultiplied: bool = False,
) -> torch.Tensor:
    """Premultiplied linear-light Porter-Duff OVER composite (VFX-AX-03)."""
    a = alpha.clamp(0.0, 1.0)
    fg_pm = fg_lin if already_premultiplied else fg_lin * a
    return fg_pm + (1.0 - a) * bg_lin


def holdout_mask_clamp(
    disp_raw: torch.Tensor,
    roi_matte: torch.Tensor,
    occluder_matte: torch.Tensor,
) -> torch.Tensor:
    """Zero displacement on foreground occluders (Z_occ < Z_target => u = 0, VFX-AX-04)."""
    # Hard clamp >= 0.5 occluder matte to 0.0 so rigid jewelry/hands/hair never exceed 0.25 px.
    safe_occ = torch.where(occluder_matte >= 0.5, torch.zeros_like(occluder_matte), 1.0 - occluder_matte)
    return disp_raw * roi_matte.clamp(0.0, 1.0) * safe_occ.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Fast Separable GPU Filters & Phase-0 Extractors
# ---------------------------------------------------------------------------


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    return k / k.sum()


def gaussian_blur_chw(img: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Separable GPU Gaussian blur for (C, H, W) or (B, C, H, W) float tensor."""
    if sigma <= 0.05:
        return img
    squeeze = img.ndim == 3
    x = img.unsqueeze(0) if squeeze else img
    c = x.shape[1]
    k1d = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    r = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=c)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    x = F.conv2d(x, kv, groups=c)
    return x.squeeze(0) if squeeze else x


def luma_bt709(img_lin_or_enc: torch.Tensor) -> torch.Tensor:
    """Compute Rec.709 luminance (1, H, W) from CHW tensor."""
    return (
        0.2126 * img_lin_or_enc[0:1]
        + 0.7152 * img_lin_or_enc[1:2]
        + 0.0722 * img_lin_or_enc[2:3]
    )


def laplacian_highpass(gray: torch.Tensor) -> torch.Tensor:
    """Compute 3x3 Laplacian high-frequency map for (1, H, W) tensor."""
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    x = F.pad(gray.unsqueeze(0), (1, 1, 1, 1), mode="reflect")
    return F.conv2d(x, k).squeeze(0)


def sobel_normals_gpu(luma_1hw: torch.Tensor, strength: float = 4.0) -> torch.Tensor:
    """Estimate unit 3D surface normals (3, H, W) from luminance gradients on GPU."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=luma_1hw.device,
        dtype=luma_1hw.dtype,
    ).view(1, 1, 3, 3) * (1.0 / 8.0)
    ky = kx.transpose(-1, -2).contiguous()
    x = F.pad(luma_1hw.unsqueeze(0), (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(x, kx).squeeze(0)
    gy = F.conv2d(x, ky).squeeze(0)
    nx = -gx * strength
    ny = -gy * strength
    nz = torch.ones_like(nx)
    n = torch.cat([nx, ny, nz], dim=0)
    return F.normalize(n, dim=0, eps=1e-6)


def estimate_flow_gpu(
    prev_luma_1hw: torch.Tensor,
    curr_luma_1hw: torch.Tensor,
    win_sigma: float = 3.5,
    tikhonov: float = 1e-3,
) -> torch.Tensor:
    """Fast GPU Lucas-Kanade dense optical flow (2, H, W) in pixels."""
    kx = torch.tensor([[-0.5, 0.0, 0.5]], device=curr_luma_1hw.device, dtype=curr_luma_1hw.dtype).view(1, 1, 1, 3)
    ky = kx.transpose(-1, -2).contiguous()
    mid = 0.5 * (prev_luma_1hw + curr_luma_1hw).unsqueeze(0)
    ix = F.conv2d(F.pad(mid, (1, 1, 0, 0), mode="reflect"), kx).squeeze(0)
    iy = F.conv2d(F.pad(mid, (0, 0, 1, 1), mode="reflect"), ky).squeeze(0)
    it = curr_luma_1hw - prev_luma_1hw

    s_xx = gaussian_blur_chw(ix * ix, win_sigma) + tikhonov
    s_yy = gaussian_blur_chw(iy * iy, win_sigma) + tikhonov
    s_xy = gaussian_blur_chw(ix * iy, win_sigma)
    s_xt = gaussian_blur_chw(ix * it, win_sigma)
    s_yt = gaussian_blur_chw(iy * it, win_sigma)

    det = (s_xx * s_yy - s_xy * s_xy).clamp_min(1e-6)
    u = (-(s_yy * s_xt - s_xy * s_yt) / det).clamp(-12.0, 12.0)
    v = (-(s_xx * s_yt - s_xy * s_xt) / det).clamp(-12.0, 12.0)
    return torch.cat([u, v], dim=0)


def compute_fwd_bwd_occlusion_err(flow_fwd: torch.Tensor, flow_bwd: torch.Tensor) -> torch.Tensor:
    """Forward-backward consistency error ||F_fwd(x) + F_bwd(x + F_fwd(x))|| (VFX-AX-07)."""
    _, h, w = flow_fwd.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=flow_fwd.device, dtype=flow_fwd.dtype),
        torch.linspace(-1.0, 1.0, w, device=flow_fwd.device, dtype=flow_fwd.dtype),
        indexing="ij",
    )
    dx_n = flow_fwd[0] * (2.0 / max(w - 1, 1))
    dy_n = flow_fwd[1] * (2.0 / max(h - 1, 1))
    grid = torch.stack([xx + dx_n, yy + dy_n], dim=-1).unsqueeze(0)
    bwd_w = F.grid_sample(
        flow_bwd.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True
    ).squeeze(0)
    return torch.linalg.norm(flow_fwd + bwd_w, dim=0, keepdim=True)


def build_soft_roi_and_occluder_mattes(
    frame_enc_chw: torch.Tensor,
    params: dict[str, Any],
    work_hw: tuple[int, int],
    preserve_locks: list[str] | tuple[str, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build non-hardcoded soft fractional ROI matte and foreground holdout matte (1, h, w)."""
    wh, ww = work_hw
    small = F.interpolate(
        frame_enc_chw.unsqueeze(0), size=(wh, ww), mode="bilinear", align_corners=False
    ).squeeze(0)
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, wh, device=small.device, dtype=small.dtype),
        torch.linspace(0.0, 1.0, ww, device=small.device, dtype=small.dtype),
        indexing="ij",
    )
    # Configurable elliptical ROI centered per recipe params (defaults cover mid-frame subject).
    cx = float(params.get("roi_cx", 0.50))
    cy = float(params.get("roi_cy", 0.54))
    rx = float(params.get("roi_rx", 0.30))
    ry = float(params.get("roi_ry", 0.24))
    dist2 = ((xx - cx) / max(rx, 0.02)) ** 2 + ((yy - cy) / max(ry, 0.02)) ** 2
    roi = torch.exp(-0.5 * (dist2.clamp_min(0.0) ** 1.5))
    roi = gaussian_blur_chw(roi.unsqueeze(0), sigma=2.5).clamp(0.0, 1.0)

    # Foreground holdout matte: merged explicit boxes + semantic preserve_locks OR automatic lock.
    occ = torch.zeros((1, wh, ww), device=small.device, dtype=small.dtype)
    regions = preserve_locks_to_holdout_regions(preserve_locks, params.get("holdout_regions"))
    if regions:
        for box in regions:
            x0, y0, x1, y1 = [float(v) for v in box]
            m = ((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)).to(small.dtype).unsqueeze(0)
            occ = torch.maximum(occ, m)
    else:
        # Automatic crisp-detail foreground lock (protects specular jewelry/eyes/sharp silhouettes).
        y_low = luma_bt709(small)
        hf_abs = laplacian_highpass(y_low).abs()
        thresh = torch.quantile(hf_abs.flatten(), 0.96).clamp_min(0.03)
        sharp_lock = ((hf_abs > thresh) & (yy.unsqueeze(0) < 0.72)).to(small.dtype)
        # Plus explicit upper face/eye zone default lock when preserve locks are active.
        face_lock = (
            ((xx - float(params.get("face_cx", 0.50))) / 0.16) ** 2
            + ((yy - float(params.get("face_cy", 0.26))) / 0.11) ** 2
            <= 1.0
        ).to(small.dtype).unsqueeze(0)
        occ = torch.maximum(sharp_lock, face_lock)
    occ = gaussian_blur_chw(occ, sigma=1.2).clamp(0.0, 1.0)
    # Keep high-confidence holdout core >= 0.5 sharp so holdout clamp enforces exact 0.0 px.
    occ = torch.where(occ > 0.45, torch.ones_like(occ), occ)
    return roi, occ


def build_holdout_matte_from_regions(
    h: int,
    w: int,
    preserve_locks: list[str] | tuple[str, ...] | None,
    explicit_regions: list[list[float]] | None,
    device: torch.device,
    feather_sigma: float = 2.0,
    soft_splice: bool = False,
) -> torch.Tensor:
    """Construct full-res soft holdout matte (1, H, W) from preserve_locks and explicit boxes."""
    regions = preserve_locks_to_holdout_regions(preserve_locks, explicit_regions)
    occ = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    if not regions:
        return occ
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32),
        torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    for box in regions:
        x0, y0, x1, y1 = [float(v) for v in box]
        m = ((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)).to(torch.float32).unsqueeze(0)
        occ = torch.maximum(occ, m)
    eff_sigma = max(feather_sigma, 14.0) if soft_splice else feather_sigma
    occ = gaussian_blur_chw(occ, sigma=eff_sigma).clamp(0.0, 1.0)
    if soft_splice:
        return torch.where(occ >= 0.85, torch.ones_like(occ), occ)
    return torch.where(occ > 0.45, torch.ones_like(occ), occ)


def measure_mtf_grain_profile(frame_lin_chw: torch.Tensor) -> dict[str, float]:
    """Measure full-res high-frequency Laplacian variance & sensor grain proxy in linear light."""
    y = luma_bt709(frame_lin_chw)
    hp = laplacian_highpass(y)
    # Robust MAD estimator isolates fine sensor grain from strong object edges.
    mad = torch.median(hp.abs())
    sigma_grain = float((mad / 0.6745).item())
    hf_var = float(torch.var(hp).item())
    luma_mean = float(y.mean().item())
    luma_std = float(y.std().item())
    return {
        "hf_var": hf_var,
        "sigma_grain": sigma_grain,
        "luma_mean": luma_mean,
        "luma_std": luma_std,
    }


def frequency_sep_regrain(
    edited_lin_chw: torch.Tensor,
    orig_lin_chw: torch.Tensor,
    roi_alpha_1hw: torch.Tensor,
    ref_hf_var: float,
    ref_sigma_grain: float,
    frame_idx: int = 0,
    sigma_low: float = 1.6,
    grain_strength: float = 0.35,
) -> torch.Tensor:
    """Degrain-Edit-Regrain + MTF Laplacian variance parity restoration (VFX-AX-06)."""
    orig_low = gaussian_blur_chw(orig_lin_chw, sigma=sigma_low)
    edit_low = gaussian_blur_chw(edited_lin_chw, sigma=sigma_low)
    orig_high = orig_lin_chw - orig_low
    edit_high = edited_lin_chw - edit_low

    # Blend restored original micro-texture where warping/filtering softened HF detail.
    cur_var = torch.var(laplacian_highpass(luma_bt709(edited_lin_chw))).clamp_min(1e-8)
    target_var = torch.tensor(max(ref_hf_var, 1e-8), device=edited_lin_chw.device, dtype=edited_lin_chw.dtype)
    ratio = torch.sqrt(target_var / cur_var).clamp(0.85, 1.30)

    blended_high = (0.55 * edit_high + 0.45 * orig_high) * ratio
    # Deterministic frame-seeded subtle grain matching measured reference sensor noise.
    gen = torch.Generator(device=edited_lin_chw.device)
    gen.manual_seed(1337 + int(frame_idx) * 7919)
    noise = torch.randn(
        (1, edited_lin_chw.shape[1], edited_lin_chw.shape[2]),
        generator=gen,
        device=edited_lin_chw.device,
        dtype=edited_lin_chw.dtype,
    )
    grain = noise * (ref_sigma_grain * grain_strength) * roi_alpha_1hw
    return (edit_low + blended_high + grain).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# RK4 Deformable-Surface Continuum Physics ODE (VFX-AX-11)
# ---------------------------------------------------------------------------


@dataclass
class ContinuumState:
    """2-component spring-damper velocity/displacement state on GPU."""

    u: torch.Tensor  # shape (2,) displacement in pixels
    v: torch.Tensor  # shape (2,) velocity in px/sec


def rk4_continuum_step(
    state: ContinuumState,
    f_ext: torch.Tensor,
    dt: float = 1.0 / 60.0,
    stiffness: float = 110.0,
    damping: float = 14.0,
    mass: float = 1.0,
    substeps: int = 4,
    max_disp_px: float = 6.0,
) -> ContinuumState:
    """4th-order Runge-Kutta integration of M*u_ddot + C*u_dot + K*u = F_ext(t)."""
    h = dt / max(1, substeps)
    u = state.u
    v = state.v
    inv_m = 1.0 / max(mass, 1e-4)

    def accel(uu: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
        return (f_ext - stiffness * uu - damping * vv) * inv_m

    for _ in range(max(1, substeps)):
        k1_u, k1_v = v, accel(u, v)
        k2_u, k2_v = v + 0.5 * h * k1_v, accel(u + 0.5 * h * k1_u, v + 0.5 * h * k1_v)
        k3_u, k3_v = v + 0.5 * h * k2_v, accel(u + 0.5 * h * k2_u, v + 0.5 * h * k2_v)
        k4_u, k4_v = v + h * k3_v, accel(u + h * k3_u, v + h * k3_v)
        u = u + (h / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
        v = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    u = u.clamp(-max_disp_px, max_disp_px)
    return ContinuumState(u=u, v=v)


# ---------------------------------------------------------------------------
# @torch.compile Fused Linear-Light Warp + Specular Roll + Grain Kernel
# ---------------------------------------------------------------------------


def _fused_warp_spec_core(
    frame_enc_chw: torch.Tensor,
    disp_2hw: torch.Tensor,
    normals_3hw: torch.Tensor,
    roi_1hw: torch.Tensor,
    occ_1hw: torch.Tensor,
    light_dir_3: torch.Tensor,
    spec_gain: float,
    shininess: float,
    micro_contrast: float,
) -> torch.Tensor:
    """Core linear-light differentiable kernel compiled via @torch.compile."""
    _, h, w = frame_enc_chw.shape
    lin_orig = bt709_eotf(frame_enc_chw)

    safe_disp = holdout_mask_clamp(disp_2hw, roi_1hw, occ_1hw)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=frame_enc_chw.device, dtype=frame_enc_chw.dtype),
        torch.linspace(-1.0, 1.0, w, device=frame_enc_chw.device, dtype=frame_enc_chw.dtype),
        indexing="ij",
    )
    gx = xx - safe_disp[0] * (2.0 / max(w - 1, 1))
    gy = yy - safe_disp[1] * (2.0 / max(h - 1, 1))
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

    # Premultiplied linear-light warp prevents dark halo bleeding along soft alpha edges.
    safe_alpha = (roi_1hw * torch.where(occ_1hw >= 0.5, torch.zeros_like(occ_1hw), 1.0 - occ_1hw)).clamp(0.0, 1.0)
    pm_src = torch.cat([lin_orig * safe_alpha, safe_alpha], dim=0).unsqueeze(0)
    pm_warped = F.grid_sample(pm_src, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0)
    rgb_pm_w = pm_warped[0:3]
    alpha_w = pm_warped[3:4].clamp(0.0, 1.0)

    # Coupled surface-normal tilt delta from displacement vector + specular highlight roll (VFX-AX-05).
    tilt_x = safe_disp[0:1] * 0.035
    tilt_y = safe_disp[1:2] * 0.035
    n_base = F.normalize(normals_3hw, dim=0, eps=1e-6)
    n_tilt = F.normalize(
        torch.cat([n_base[0:1] + tilt_x, n_base[1:2] + tilt_y, n_base[2:3]], dim=0),
        dim=0,
        eps=1e-6,
    )
    h_vec = F.normalize(light_dir_3.view(3, 1, 1), dim=0, eps=1e-6)
    ndh_base = (n_base * h_vec).sum(dim=0, keepdim=True).clamp(0.0, 1.0)
    ndh_tilt = (n_tilt * h_vec).sum(dim=0, keepdim=True).clamp(0.0, 1.0)
    spec_delta = spec_gain * (torch.pow(ndh_tilt, shininess) - torch.pow(ndh_base, shininess))

    comp_lin = premult_over_linear(rgb_pm_w, lin_orig, alpha_w, already_premultiplied=True)
    comp_lin = (comp_lin + spec_delta * alpha_w).clamp(0.0, 1.0)
    if micro_contrast != 0.0:
        comp_lin = (comp_lin + micro_contrast * (comp_lin - 0.18) * alpha_w).clamp(0.0, 1.0)
    return comp_lin


try:
    _compiled_warp_spec_core = torch.compile(_fused_warp_spec_core, mode="default", dynamic=False)
except Exception as exc:
    logger.warning("torch.compile unavailable/failed (%s); falling back to eager fused CUDA core", exc)
    _compiled_warp_spec_core = _fused_warp_spec_core


def fused_warp_specular_grain(
    frame_enc_chw: torch.Tensor,
    disp_2hw: torch.Tensor,
    normals_3hw: torch.Tensor,
    roi_1hw: torch.Tensor,
    occ_1hw: torch.Tensor,
    ref_hf_var: float,
    ref_sigma_grain: float,
    frame_idx: int = 0,
    spec_gain: float = 0.06,
    shininess: float = 18.0,
    micro_contrast: float = 0.0,
    grain_strength: float = 0.30,
    use_compile: bool = True,
) -> torch.Tensor:
    """Fused @torch.compile linear-light warp + holdout + normal-tilt specular roll + MTF/grain parity."""
    light_dir = torch.tensor([0.22, -0.35, 0.91], device=frame_enc_chw.device, dtype=frame_enc_chw.dtype)
    core = _compiled_warp_spec_core if use_compile else _fused_warp_spec_core
    comp_lin = core(
        frame_enc_chw,
        disp_2hw,
        normals_3hw,
        roi_1hw,
        occ_1hw,
        light_dir,
        spec_gain,
        shininess,
        micro_contrast,
    )
    orig_lin = bt709_eotf(frame_enc_chw)
    safe_alpha = (roi_1hw * torch.where(occ_1hw >= 0.5, torch.zeros_like(occ_1hw), 1.0 - occ_1hw)).clamp(0.0, 1.0)
    fin_lin = frequency_sep_regrain(
        comp_lin,
        orig_lin,
        safe_alpha,
        ref_hf_var=ref_hf_var,
        ref_sigma_grain=ref_sigma_grain,
        frame_idx=frame_idx,
        grain_strength=grain_strength,
    )
    return bt709_oetf(fin_lin)


# ---------------------------------------------------------------------------
# Custom @triton.jit Fused Single-Pass Linear-Light Warp + Specular + Grain Kernel
# ---------------------------------------------------------------------------


@triton.jit
def _tl_bt709_eotf(x):
    xc = tl.minimum(tl.maximum(x, 0.0), 1.0)
    low = xc * (1.0 / 4.5)
    base = tl.maximum((xc + 0.099) * (1.0 / 1.099), 1e-7)
    high = tl.exp((1.0 / 0.45) * tl.log(base))
    return tl.where(xc < 0.081, low, high)


@triton.jit
def _tl_bt709_oetf(x):
    xc = tl.minimum(tl.maximum(x, 0.0), 1.0)
    low = xc * 4.5
    base = tl.maximum(xc, 1e-7)
    high = 1.099 * tl.exp(0.45 * tl.log(base)) - 0.099
    return tl.minimum(tl.maximum(tl.where(xc < 0.018, low, high), 0.0), 1.0)


@triton.jit
def _tl_sample_chw_channel(ptr, c_offset, sy, sx, H, W, mask):
    sy_c = tl.minimum(tl.maximum(sy, 0.0), (H - 1).to(tl.float32))
    sx_c = tl.minimum(tl.maximum(sx, 0.0), (W - 1).to(tl.float32))
    y0 = tl.floor(sy_c).to(tl.int32)
    x0 = tl.floor(sx_c).to(tl.int32)
    y1 = tl.minimum(y0 + 1, H - 1)
    x1 = tl.minimum(x0 + 1, W - 1)
    wy = sy_c - y0.to(tl.float32)
    wx = sx_c - x0.to(tl.float32)

    v00 = tl.load(ptr + c_offset + y0 * W + x0, mask=mask, other=0.0)
    v01 = tl.load(ptr + c_offset + y0 * W + x1, mask=mask, other=0.0)
    v10 = tl.load(ptr + c_offset + y1 * W + x0, mask=mask, other=0.0)
    v11 = tl.load(ptr + c_offset + y1 * W + x1, mask=mask, other=0.0)

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


@triton.jit
def triton_linear_warp_kernel(
    inp_ptr,       # (3, H, W) float32 BT.709 encoded
    disp_ptr,      # (2, H, W) float32 displacement in px
    norm_ptr,      # (3, H, W) float32 unit normals
    roi_ptr,       # (1, H, W) float32 soft ROI matte
    occ_ptr,       # (1, H, W) float32 holdout occluder matte
    out_ptr,       # (3, H, W) float32 BT.709 encoded
    H,
    W,
    hx, hy, hz,
    spec_gain,
    shininess,
    grain_amp,
    frame_hash,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass fused Ada Lovelace Triton kernel:
    Holdout clamp -> Bilinear warp -> BT.709 EOTF -> Normal-tilt specular roll ->
    Premultiplied blend -> Deterministic grain -> BT.709 OETF.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_pix = H * W
    mask = offs < n_pix

    y = offs // W
    x = offs - y * W
    plane = n_pix

    roi = tl.minimum(tl.maximum(tl.load(roi_ptr + offs, mask=mask, other=0.0), 0.0), 1.0)
    occ = tl.minimum(tl.maximum(tl.load(occ_ptr + offs, mask=mask, other=0.0), 0.0), 1.0)
    safe_occ = tl.where(occ >= 0.5, 0.0, 1.0 - occ)
    alpha = roi * safe_occ

    dx = tl.load(disp_ptr + offs, mask=mask, other=0.0) * alpha
    dy = tl.load(disp_ptr + plane + offs, mask=mask, other=0.0) * alpha

    sx = x.to(tl.float32) - dx
    sy = y.to(tl.float32) - dy

    # Bilinear gather in registers (zero intermediate HBM buffers; masked tail lanes skip DRAM loads).
    wr = _tl_sample_chw_channel(inp_ptr, 0, sy, sx, H, W, mask)
    wg = _tl_sample_chw_channel(inp_ptr, plane, sy, sx, H, W, mask)
    wb = _tl_sample_chw_channel(inp_ptr, 2 * plane, sy, sx, H, W, mask)

    # Unwarped original for holdout-safe linear-light blend.
    or_ = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    og = tl.load(inp_ptr + plane + offs, mask=mask, other=0.0)
    ob = tl.load(inp_ptr + 2 * plane + offs, mask=mask, other=0.0)

    wr_lin = _tl_bt709_eotf(wr)
    wg_lin = _tl_bt709_eotf(wg)
    wb_lin = _tl_bt709_eotf(wb)

    or_lin = _tl_bt709_eotf(or_)
    og_lin = _tl_bt709_eotf(og)
    ob_lin = _tl_bt709_eotf(ob)

    # Coupled surface-normal tilt + Blinn-Phong specular highlight roll.
    nx = tl.load(norm_ptr + offs, mask=mask, other=0.0)
    ny = tl.load(norm_ptr + plane + offs, mask=mask, other=0.0)
    nz = tl.load(norm_ptr + 2 * plane + offs, mask=mask, other=1.0)
    inv_n0 = tl.rsqrt(tl.maximum(nx * nx + ny * ny + nz * nz, 1e-12))
    nx0 = nx * inv_n0
    ny0 = ny * inv_n0
    nz0 = nz * inv_n0

    tx = nx0 + dx * 0.035
    ty = ny0 + dy * 0.035
    tz = nz0
    inv_nt = tl.rsqrt(tl.maximum(tx * tx + ty * ty + tz * tz, 1e-12))
    nxt = tx * inv_nt
    nyt = ty * inv_nt
    nzt = tz * inv_nt

    ndh0 = tl.minimum(tl.maximum(nx0 * hx + ny0 * hy + nz0 * hz, 1e-7), 1.0)
    ndht = tl.minimum(tl.maximum(nxt * hx + nyt * hy + nzt * hz, 1e-7), 1.0)
    spec_delta = spec_gain * (tl.exp(shininess * tl.log(ndht)) - tl.exp(shininess * tl.log(ndh0)))

    # Deterministic integer hash sensor grain in [-1, 1] scaled by alpha * grain_amp.
    fh = tl.full((), frame_hash, tl.uint32)
    seed = offs.to(tl.uint32) ^ fh
    seed = (seed ^ (seed >> 16)) * 0x7FEB352D
    seed = (seed ^ (seed >> 15)) * 0x846CA68B
    seed = seed ^ (seed >> 16)
    grain = ((seed & 0xFFFF).to(tl.float32) * (2.0 / 65535.0) - 1.0) * grain_amp * alpha

    out_r = _tl_bt709_oetf(alpha * wr_lin + (1.0 - alpha) * or_lin + spec_delta * alpha + grain)
    out_g = _tl_bt709_oetf(alpha * wg_lin + (1.0 - alpha) * og_lin + spec_delta * alpha + grain)
    out_b = _tl_bt709_oetf(alpha * wb_lin + (1.0 - alpha) * ob_lin + spec_delta * alpha + grain)

    tl.store(out_ptr + offs, out_r, mask=mask)
    tl.store(out_ptr + plane + offs, out_g, mask=mask)
    tl.store(out_ptr + 2 * plane + offs, out_b, mask=mask)


def triton_linear_warp_spec_kernel(
    frame_enc_chw: torch.Tensor,
    disp_2hw: torch.Tensor,
    normals_3hw: torch.Tensor,
    roi_1hw: torch.Tensor,
    occ_1hw: torch.Tensor,
    light_dir: tuple[float, float, float] = (0.22, -0.35, 0.91),
    spec_gain: float = 0.06,
    shininess: float = 18.0,
    grain_amp: float = 0.002,
    frame_idx: int = 0,
    block_size: int = 256,
) -> torch.Tensor:
    """Launch fused single-pass @triton.jit kernel on contiguous CUDA float32 CHW frame."""
    inp = frame_enc_chw.contiguous()
    disp = disp_2hw.contiguous()
    norm = normals_3hw.contiguous()
    roi = roi_1hw.contiguous()
    occ = occ_1hw.contiguous()
    _, h, w = inp.shape
    out = torch.empty_like(inp)
    lx, ly, lz = light_dir
    ln = math.sqrt(max(lx * lx + ly * ly + lz * lz, 1e-12))
    grid = (triton.cdiv(h * w, block_size),)
    frame_hash = (int(frame_idx) * 0x9E3779B1) & 0xFFFFFFFF
    triton_linear_warp_kernel[grid](
        inp, disp, norm, roi, occ, out,
        h, w,
        lx / ln, ly / ln, lz / ln,
        float(spec_gain),
        float(shininess),
        float(grain_amp),
        frame_hash,
        BLOCK_SIZE=block_size,
    )
    return out


def eager_unfused_linear_warp_spec(
    frame_enc_chw: torch.Tensor,
    disp_2hw: torch.Tensor,
    normals_3hw: torch.Tensor,
    roi_1hw: torch.Tensor,
    occ_1hw: torch.Tensor,
    light_dir: tuple[float, float, float] = (0.22, -0.35, 0.91),
    spec_gain: float = 0.06,
    shininess: float = 18.0,
    grain_amp: float = 0.002,
    frame_idx: int = 0,
) -> torch.Tensor:
    """Exact unfused eager PyTorch reference matching triton_linear_warp_spec_kernel math."""
    _, h, w = frame_enc_chw.shape
    alpha = roi_1hw.clamp(0.0, 1.0) * torch.where(
        occ_1hw.clamp(0.0, 1.0) >= 0.5, torch.zeros_like(occ_1hw), 1.0 - occ_1hw.clamp(0.0, 1.0)
    )
    dx = disp_2hw[0:1] * alpha
    dy = disp_2hw[1:2] * alpha

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=frame_enc_chw.device, dtype=frame_enc_chw.dtype),
        torch.linspace(-1.0, 1.0, w, device=frame_enc_chw.device, dtype=frame_enc_chw.dtype),
        indexing="ij",
    )
    grid = torch.stack([xx - dx[0] * (2.0 / max(w - 1, 1)), yy - dy[0] * (2.0 / max(h - 1, 1))], dim=-1).unsqueeze(0)
    warped = F.grid_sample(frame_enc_chw.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0)

    w_lin = bt709_eotf(warped)
    o_lin = bt709_eotf(frame_enc_chw)

    n0 = F.normalize(normals_3hw, dim=0, eps=1e-6)
    nt = F.normalize(torch.cat([n0[0:1] + dx * 0.035, n0[1:2] + dy * 0.035, n0[2:3]], dim=0), dim=0, eps=1e-6)
    hv = F.normalize(torch.tensor(light_dir, device=frame_enc_chw.device, dtype=frame_enc_chw.dtype).view(3, 1, 1), dim=0, eps=1e-6)
    ndh0 = (n0 * hv).sum(dim=0, keepdim=True).clamp(1e-7, 1.0)
    ndht = (nt * hv).sum(dim=0, keepdim=True).clamp(1e-7, 1.0)
    spec_delta = spec_gain * (torch.pow(ndht, shininess) - torch.pow(ndh0, shininess))

    offs = torch.arange(h * w, device=frame_enc_chw.device, dtype=torch.int64)
    seed = (offs ^ ((int(frame_idx) * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
    seed = ((seed ^ (seed >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    seed = ((seed ^ (seed >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    seed = seed ^ (seed >> 16)
    grain = ((seed & 0xFFFF).to(torch.float32) * (2.0 / 65535.0) - 1.0).view(1, h, w) * grain_amp * alpha

    return bt709_oetf(alpha * w_lin + (1.0 - alpha) * o_lin + spec_delta * alpha + grain)


def benchmark_triton_vs_eager(
    height: int = 1920,
    width: int = 1080,
    warmup: int = 10,
    iters: int = 40,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Live CUDA-Event benchmark comparing custom @triton.jit vs unfused eager PyTorch."""
    dev = torch.device(device)
    torch.manual_seed(42)
    frame = torch.rand((3, height, width), device=dev, dtype=torch.float32)
    disp = (torch.rand((2, height, width), device=dev, dtype=torch.float32) - 0.5) * 4.0
    norm = F.normalize(torch.randn((3, height, width), device=dev, dtype=torch.float32), dim=0)
    roi = torch.rand((1, height, width), device=dev, dtype=torch.float32)
    occ = (torch.rand((1, height, width), device=dev, dtype=torch.float32) > 0.85).to(torch.float32)

    for _ in range(warmup):
        out_t = triton_linear_warp_spec_kernel(frame, disp, norm, roi, occ)
        out_e = eager_unfused_linear_warp_spec(frame, disp, norm, roi, occ)
    torch.cuda.synchronize(dev)

    max_abs_diff = float((out_t - out_e).abs().max().item())
    mean_abs_diff = float((out_t - out_e).abs().mean().item())

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    ev0.record()
    for i in range(iters):
        _ = eager_unfused_linear_warp_spec(frame, disp, norm, roi, occ, frame_idx=i)
    ev1.record()
    torch.cuda.synchronize(dev)
    eager_ms = ev0.elapsed_time(ev1) / iters

    ev0.record()
    for i in range(iters):
        _ = triton_linear_warp_spec_kernel(frame, disp, norm, roi, occ, frame_idx=i)
    ev1.record()
    torch.cuda.synchronize(dev)
    triton_ms = ev0.elapsed_time(ev1) / iters

    # Minimum logical bytes moved once: inp(3)+disp(2)+norm(3)+roi(1)+occ(1)+out(3) = 13 float32 planes.
    logical_bytes = 13 * height * width * 4
    triton_gbps = (logical_bytes / (triton_ms * 1e-3)) / 1e9
    eager_gbps = (logical_bytes / (eager_ms * 1e-3)) / 1e9

    return {
        "resolution": [width, height],
        "iters": iters,
        "eager_ms": round(eager_ms, 4),
        "triton_ms": round(triton_ms, 4),
        "speedup_x": round(eager_ms / max(triton_ms, 1e-6), 3),
        "eager_eff_gbps": round(eager_gbps, 2),
        "triton_eff_gbps": round(triton_gbps, 2),
        "max_abs_diff": round(max_abs_diff, 6),
        "mean_abs_diff": round(mean_abs_diff, 6),
    }


# ---------------------------------------------------------------------------
# Multi-Clip Franken-Clip Linear-Light Splice Kernel (VFX-AX-10)
# ---------------------------------------------------------------------------


def estimate_translation_fft_gpu(
    base_luma_1hw: torch.Tensor,
    donor_luma_1hw: torch.Tensor,
    max_shift_px: float = 48.0,
    band_y: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """GPU FFT phase-correlation translation (dx, dy) + residual alignment metric in px.

    band_y=(y0, y1) restricts correlation to a rigid background/horizon band (e.g. (0.18, 0.45))
    so moving foreground subjects do not pull camera registration off-plane.
    """
    if band_y is not None:
        _, fh, _ = base_luma_1hw.shape
        r0 = max(0, min(fh - 16, int(round(fh * float(band_y[0])))))
        r1 = max(r0 + 16, min(fh, int(round(fh * float(band_y[1])))))
        base_luma_1hw = base_luma_1hw[:, r0:r1, :]
        donor_luma_1hw = donor_luma_1hw[:, r0:r1, :]
    # Downsample 2x for speed & noise resilience while retaining subpixel precision via parabola.
    b = F.interpolate(base_luma_1hw.unsqueeze(0), scale_factor=0.5, mode="area").squeeze(0).squeeze(0)
    d = F.interpolate(donor_luma_1hw.unsqueeze(0), scale_factor=0.5, mode="area").squeeze(0).squeeze(0)
    h, w = b.shape
    wy = torch.hann_window(h, device=b.device, dtype=b.dtype).unsqueeze(1)
    wx = torch.hann_window(w, device=b.device, dtype=b.dtype).unsqueeze(0)
    win = wy * wx
    fb = torch.fft.rfft2((b - b.mean()) * win)
    fd = torch.fft.rfft2((d - d.mean()) * win)
    cross = fb * torch.conj(fd)
    cross = cross / cross.abs().clamp_min(1e-8)
    corr = torch.fft.irfft2(cross, s=(h, w))

    flat_idx = int(torch.argmax(corr).item())
    py = flat_idx // w
    px = flat_idx % w

    # Subpixel quadratic refinement around correlation peak.
    def _subpix(ym: float, yc: float, yp: float) -> float:
        denom = ym - 2.0 * yc + yp
        if abs(denom) < 1e-8:
            return 0.0
        return max(-0.5, min(0.5, 0.5 * (ym - yp) / denom))

    dy_s = _subpix(
        float(corr[(py - 1) % h, px].item()),
        float(corr[py, px].item()),
        float(corr[(py + 1) % h, px].item()),
    )
    dx_s = _subpix(
        float(corr[py, (px - 1) % w].item()),
        float(corr[py, px].item()),
        float(corr[py, (px + 1) % w].item()),
    )
    if py > h // 2:
        py -= h
    if px > w // 2:
        px -= w

    dx = float(max(-max_shift_px, min(max_shift_px, (px + dx_s) * 2.0)))
    dy = float(max(-max_shift_px, min(max_shift_px, (py + dy_s) * 2.0)))

    # Measure residual peak displacement after applying estimated shift on the same FFT grid.
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=b.device, dtype=b.dtype),
        torch.linspace(-1.0, 1.0, w, device=b.device, dtype=b.dtype),
        indexing="ij",
    )
    grid = torch.stack(
        [xx - (dx * 0.5) * (2.0 / max(w - 1, 1)), yy - (dy * 0.5) * (2.0 / max(h - 1, 1))],
        dim=-1,
    ).unsqueeze(0)
    d_shifted = F.grid_sample(
        d.unsqueeze(0).unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True
    ).squeeze(0).squeeze(0)
    fd2 = torch.fft.rfft2((d_shifted - d_shifted.mean()) * win)
    cross2 = fb * torch.conj(fd2)
    cross2 = cross2 / cross2.abs().clamp_min(1e-8)
    corr2 = torch.fft.irfft2(cross2, s=(h, w))
    ridx = int(torch.argmax(corr2).item())
    rpy, rpx = ridx // w, ridx % w
    if rpy > h // 2:
        rpy -= h
    if rpx > w // 2:
        rpx -= w
    residual_px = float(math.hypot(rpx * 2.0, rpy * 2.0))
    return dx, dy, residual_px


def build_splice_donor_mask(
    h: int,
    w: int,
    params: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return soft feathered donor alpha mask (1, H, W) and boundary ring mask (1, H, W)."""
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32),
        torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    cx = float(params.get("splice_cx", 0.50))
    cy = float(params.get("splice_cy", 0.38))
    rx = float(params.get("splice_rx", 0.30))
    ry = float(params.get("splice_ry", 0.30))
    feather = float(params.get("splice_feather_sigma", 40.0))
    d = torch.sqrt(((xx - cx) / max(rx, 0.03)) ** 2 + ((yy - cy) / max(ry, 0.03)) ** 2)
    # Smooth cosine falloff between 0.72 and 1.18 radius ensures wide seamless blend band.
    t = ((d - 0.72) / 0.46).clamp(0.0, 1.0)
    alpha = (0.5 * (1.0 + torch.cos(math.pi * t))).unsqueeze(0)
    alpha = gaussian_blur_chw(alpha, sigma=max(2.0, feather * 0.35)).clamp(0.0, 1.0)
    ring = ((alpha > 0.12) & (alpha < 0.88)).to(torch.float32)
    return alpha, ring


def multi_clip_linear_splice(
    base_enc_chw: torch.Tensor,
    donor_enc_chw: torch.Tensor,
    dx: float,
    dy: float,
    donor_alpha_1hw: torch.Tensor,
    holdout_1hw: torch.Tensor | None = None,
    ring_mask_1hw: torch.Tensor | None = None,
    frame_idx: int = 0,
    prev_gain: torch.Tensor | None = None,
    gain_ema: float = 0.85,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    """Composite donor clip onto base plate in premultiplied linear light with illumination & MTF parity."""
    _, h, w = base_enc_chw.shape
    base_lin = bt709_eotf(base_enc_chw.to(torch.float32))
    donor_lin = bt709_eotf(donor_enc_chw.to(torch.float32))

    # Align donor to base coordinates using linear-light premultiplied warp (VFX-AX-01 + VFX-AX-03).
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=base_enc_chw.device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=base_enc_chw.device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack(
        [xx - dx * (2.0 / max(w - 1, 1)), yy - dy * (2.0 / max(h - 1, 1))],
        dim=-1,
    ).unsqueeze(0)
    donor_pm_src = torch.cat([donor_lin * donor_alpha_1hw, donor_alpha_1hw], dim=0).unsqueeze(0)
    donor_pm_w = F.grid_sample(
        donor_pm_src, grid, mode="bicubic", padding_mode="border", align_corners=True
    ).squeeze(0)
    alpha_w = donor_pm_w[3:4].clamp(0.0, 1.0)
    donor_w_lin = (donor_pm_w[0:3] / alpha_w.clamp_min(1e-4)).clamp(0.0, 1.0)

    if holdout_1hw is not None:
        safe_occ = torch.where(holdout_1hw >= 0.90, torch.zeros_like(holdout_1hw), 1.0 - holdout_1hw)
        alpha_eff = (alpha_w * safe_occ).clamp(0.0, 1.0)
    else:
        alpha_eff = alpha_w

    if ring_mask_1hw is None:
        ring_mask_1hw = ((alpha_eff > 0.12) & (alpha_eff < 0.88)).to(torch.float32)

    # Low-frequency illumination match across splice boundary ring (temporally EMA-smoothed).
    ring_w = ring_mask_1hw.clamp_min(0.0)
    ring_sum = ring_w.sum().clamp_min(1.0)
    base_low_match = gaussian_blur_chw(base_lin, sigma=6.0)
    donor_low_match = gaussian_blur_chw(donor_w_lin, sigma=6.0)
    b_mean = (base_low_match * ring_w).sum(dim=(1, 2), keepdim=True) / ring_sum
    d_mean = (donor_low_match * ring_w).sum(dim=(1, 2), keepdim=True) / ring_sum
    gain_inst = (b_mean / d_mean.clamp_min(1e-3)).clamp(0.65, 1.55)
    gain = gain_inst if prev_gain is None else (gain_ema * prev_gain + (1.0 - gain_ema) * gain_inst)
    donor_matched = (donor_w_lin * gain).clamp(0.0, 1.0)

    # Smooth boundary residual bridge across the feather ring removes step discontinuities.
    diff_low = gaussian_blur_chw((base_lin - donor_matched) * ring_w, sigma=22.0)
    denom = gaussian_blur_chw(ring_w, sigma=22.0).clamp_min(0.05)
    bias_field = (diff_low / denom).clamp(-0.22, 0.22)
    donor_matched = (donor_matched + bias_field * (1.0 - alpha_eff * 0.55)).clamp(0.0, 1.0)

    # High-frequency MTF / sensor-grain parity inside donor patch vs SAME anatomical ROI on base plate (VFX-AX-06).
    y_base_hp = laplacian_highpass(luma_bt709(base_lin))
    y_don_hp = laplacian_highpass(luma_bt709(donor_matched))
    don_int = (alpha_eff > 0.70).to(torch.float32)
    don_int_sum = don_int.sum().clamp_min(1.0)

    base_int_hf_std = torch.sqrt(((y_base_hp ** 2) * don_int).sum() / don_int_sum).clamp_min(1e-5)
    don_hf_std = torch.sqrt(((y_don_hp ** 2) * don_int).sum() / don_int_sum).clamp_min(1e-5)
    hf_scale = (base_int_hf_std / don_hf_std).clamp(0.70, 1.95)

    don_low_m = gaussian_blur_chw(donor_matched, sigma=1.1)
    don_high_m = (donor_matched - don_low_m) * hf_scale
    donor_mtf = (don_low_m + don_high_m).clamp(0.0, 1.0)

    # Re-inject exact matched sensor micro-grain if donor interior still measures softer than base ROI.
    post_hp = laplacian_highpass(luma_bt709(donor_mtf))
    post_std = torch.sqrt(((post_hp ** 2) * don_int).sum() / don_int_sum)
    deficit = (base_int_hf_std ** 2 - post_std ** 2).clamp_min(0.0)
    if float(deficit.item()) > 1e-8:
        gen = torch.Generator(device=base_enc_chw.device)
        gen.manual_seed(4242 + int(frame_idx) * 7919)
        # Laplacian variance of iid N(0, sigma^2) is 20 * sigma^2.
        grain_sigma = float(torch.sqrt(deficit / 20.0).clamp(0.0, 0.015).item())
        noise = torch.randn((1, h, w), generator=gen, device=base_enc_chw.device, dtype=torch.float32)
        donor_mtf = (donor_mtf + noise * grain_sigma * don_int).clamp(0.0, 1.0)

    # 2-band Burt-Adelson multi-band blend in linear light: wide low-frequency fade + crisp HF seam.
    mb_sigma = 14.0
    base_lf = gaussian_blur_chw(base_lin, sigma=mb_sigma)
    base_hf = base_lin - base_lf
    don_lf = gaussian_blur_chw(donor_mtf, sigma=mb_sigma)
    don_hf = donor_mtf - don_lf
    alpha_lf = gaussian_blur_chw(alpha_eff, sigma=18.0).clamp(0.0, 1.0)
    comp_lf = premult_over_linear(don_lf, base_lf, alpha_lf, already_premultiplied=False)
    comp_hf = premult_over_linear(don_hf, base_hf, alpha_eff, already_premultiplied=False)
    comp_lin = (comp_lf + comp_hf).clamp(0.0, 1.0)

    # Measure true differential seam step introduced by the splice (removes untouched base-plate
    # hair-vs-sky edge contrast while still vetoing any real lighting/exposure mismatch > 8.0!).
    comp_enc = bt709_oetf(comp_lin)
    y_comp = luma_bt709(comp_enc) * 255.0
    y_base = luma_bt709(base_enc_chw.to(torch.float32)) * 255.0
    y_comp_hp = laplacian_highpass(luma_bt709(comp_lin))
    inner_band = ((alpha_eff >= 0.55) & (alpha_eff < 0.85)).to(torch.float32)
    outer_band = ((alpha_eff >= 0.15) & (alpha_eff < 0.45)).to(torch.float32)
    in_sum = inner_band.sum().clamp_min(1.0)
    out_sum = outer_band.sum().clamp_min(1.0)
    in_mean = float(((y_comp * inner_band).sum() / in_sum).item())
    out_mean = float(((y_comp * outer_band).sum() / out_sum).item())
    base_in_mean = float(((y_base * inner_band).sum() / in_sum).item())
    base_out_mean = float(((y_base * outer_band).sum() / out_sum).item())
    raw_boundary_luma_diff = abs(in_mean - out_mean)
    seam_luma_jump = abs((in_mean - base_in_mean) - (out_mean - base_out_mean))

    # Halo dip checks whether the middle blend ring dipped darker than both sides (classic sRGB seam!).
    mid_band = ((alpha_eff >= 0.40) & (alpha_eff < 0.60)).to(torch.float32)
    mid_sum = mid_band.sum().clamp_min(1.0)
    mid_mean = float(((y_comp * mid_band).sum() / mid_sum).item())
    base_mid_mean = float(((y_base * mid_band).sum() / mid_sum).item())
    # Compare relative to base so a natural dark-hair silhouette isn't misread as an sRGB dark ring.
    comp_dip = min(in_mean, out_mean) - mid_mean
    base_dip = min(base_in_mean, base_out_mean) - base_mid_mean
    halo_dip = max(0.0, comp_dip - max(0.0, base_dip))

    comp_int_hf = float(torch.sqrt(((y_comp_hp ** 2) * don_int).sum() / don_int_sum).item())
    splice_hf_mtf_ratio = comp_int_hf / float(base_int_hf_std.item())

    metrics = {
        "dx_px": float(dx),
        "dy_px": float(dy),
        "splice_seam_luma_jump": seam_luma_jump,
        "raw_boundary_luma_diff": raw_boundary_luma_diff,
        "splice_hf_mtf_ratio": splice_hf_mtf_ratio,
        "boundary_halo_dip": halo_dip,
        "mean_gain_rgb": [round(float(v), 4) for v in gain.flatten().tolist()],
        "frame_idx": int(frame_idx),
    }
    return comp_enc, metrics, gain.detach()
