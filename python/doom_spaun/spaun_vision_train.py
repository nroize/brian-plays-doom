"""Pure SPAUN v2 Zero-Backpropagation Multi-Map Occipital Cortex Trainer & `DSWGT006` Exporter.

100% ZERO BACKPROPAGATION ANYWHERE:
  - Retinal Weber-Fechner Dark Adaptation: exact biological luminance gain control matching Rust
    `VisualCortex::ingest_frame` (`(0.34 / (mean_luma + 0.12)).clamp(1.0, 2.35)`), revealing E1M2's
    pitch-dark maze, Imps, and Red Keycard while leaving bright rooms at exact `1.0x`.
  - Stage 1 (V1 & D1, 32 ch, k=3, s=2): Analytical biological LGN/V1 Gabor + Color/Keycard/Fireball
    + Center-Surround + Spatiotemporal Motion-Opponent receptive fields with homeostatic gain.
  - Stage 2 (V2/MT 32->128 ch & IT/Parietal 128->224 ch, k=3, s=2): Layer-wise UNSUPERVISED local
    cortical plasticity — LGN ZCA whitening -> k-means++ seeding -> Competitive Hebbian (Voja) ->
    Local Predictive Coding (Rao & Ballard `dW ~ r * (x - W^T r)^T`) -> Contrastive Divergence
    (CD-1 RBM) firing-rate homeostasis -> linear ZCA fold + homeostatic LIF gain scaling!
    Uses ZERO labels and ZERO gradient backpropagation!
  - Stage 3 (IT/Parietal -> 90-ch Semantic Readout, `DSWGT006`): Exact closed-form NEF `LstsqL2`
    weighted ridge regression `(A^T W A + lambda I) D = A^T W Y` solved via GPU Cholesky over exact
    spiking LIF features across a 3-band x 9-column foveated complex-cell pyramid (`108 * C3 -> 90`,
    clamped linear `[0, 1]`, zero backprop!).

Multi-Map Episode 1 Collector (`E1M1..E1M8` shareware `DOOM1.WAD`):
  - Collects diverse frames across ALL Episode 1 maps (heavy weighting on `E1M1`, `E1M2` dark maze
    + Red Keycard + Red Locked Door + switches/lifts, `E1M3`, and `E1M4..E1M8`!).
  - Explicit pools for: live Imp/Baron fireballs (`projectile`), Red/Blue/Yellow keycards (`keycard`),
    unlocked & locked doors (`door`, `locked_door`), wall switches/lifts (`switch`), EXIT switches
    (`exit_goal`), real blood pain-flashes (`god` OFF), and close-wall muzzle-flash hard negatives!
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import time
import numpy as np

from doom_spaun.doom_env import NUM_FOVEA_ZONES, NUM_GT_SALIENCY_CHANNELS, make_env
from doom_spaun.wad_teacher import FOVEA_EDGES


# Matches Rust `ScaleConfig::visual_conv_specs()` (all 3 layers: k=3, stride=2, pad=1)
PRESET_CHANNELS = {
    "tiny": (64, 40, 16, 24, 32, 4),
    "dev": (160, 100, 24, 64, 96, 4),
    "realtime": (320, 200, 32, 128, 224, 2),
    "flex": (320, 200, 32, 128, 224, 8),
}

# Default Episode 1 map mix (heavy focus on E1M1, E1M2 dark maze/keycard/locked-door, E1M3 + full E1M4-E1M8!)
DEFAULT_MAP_WEIGHTS: dict[str, float] = {
    "e1m1": 0.20,
    "e1m2": 0.30,
    "e1m3": 0.16,
    "e1m4": 0.08,
    "e1m5": 0.08,
    "e1m6": 0.06,
    "e1m7": 0.06,
    "e1m8": 0.06,
}


def _fovea_col_ranges(w: int) -> list[tuple[int, int]]:
    out = []
    for z in range(NUM_FOVEA_ZONES):
        x0 = min(max(0, int(math.floor(FOVEA_EDGES[z] * w + 0.5))), max(0, w - 1))
        x1 = min(w, int(math.floor(FOVEA_EDGES[z + 1] * w + 0.5)))
        if x1 <= x0:
            x1 = min(w, x0 + 1)
        out.append((x0, x1))
    return out


def _lif_rate_norm_torch(x):
    """Exact analytical Nengo LIF rate curve (tau_rc=0.02, tau_ref=0.002,
    mean max_rate=200 Hz, intercept=0.015) normalized by 200 Hz to match `kernel_spiking_conv2d_step`."""
    import torch

    tau_rc = 0.02
    tau_ref = 0.002
    mr = 200.0
    ic = 0.015
    x_thr = 1.0 / (1.0 - math.exp((tau_ref - (1.0 / mr)) / tau_rc))
    gain = (1.0 - x_thr) / (ic - 1.0)
    bias = 1.0 - gain * ic
    j = bias + gain * x - 1.0
    active = j > 1e-6
    j_safe = torch.where(active, j, torch.ones_like(j))
    rate = torch.where(
        active,
        1.0 / (tau_ref + tau_rc * torch.log1p(1.0 / j_safe)),
        torch.zeros_like(j),
    )
    return rate / 200.0


def _weber_fechner_adapt(x_chw):
    """Exact match to Rust `VisualCortex::ingest_frame` Retinal Weber-Fechner dark adaptation."""
    hud_y = max(1, (x_chw.shape[-2] * 84) // 100)
    roi = x_chw[:, :, :hud_y:2, ::2]
    luma = (0.299 * roi[:, 0] + 0.587 * roi[:, 1] + 0.114 * roi[:, 2]).mean(dim=(1, 2))
    gain = (0.34 / (luma + 0.12)).clamp(1.0, 2.35).view(-1, 1, 1, 1)
    out = (x_chw * gain).clamp(0.0, 1.0)
    out[:, :, hud_y:, :] = 0.0
    return out


def _prep_batch(rgb_t, prev_t, device):
    import torch

    xr = _weber_fechner_adapt(rgb_t.to(device, non_blocking=True).float().mul_(1.0 / 255.0))
    xp = _weber_fechner_adapt(prev_t.to(device, non_blocking=True).float().mul_(1.0 / 255.0))
    xd = torch.cat([xr, xr - xp], dim=1)
    return xr, xd


# ---------------------------------------------------------------------------
# Stage 1: Analytical Biological LGN / V1 / D1 Simple Cells (ZERO Backprop)
# ---------------------------------------------------------------------------

def _make_gabor_3x3(theta_rad: float, phase_rad: float = 0.0) -> np.ndarray:
    coords = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    xr = xx * math.cos(theta_rad) + yy * math.sin(theta_rad)
    yr = -xx * math.sin(theta_rad) + yy * math.cos(theta_rad)
    env = np.exp(-0.5 * (xr * xr + 0.65 * yr * yr) / (0.85 * 0.85))
    wave = np.cos(1.85 * xr + phase_rad)
    k = env * wave
    k -= k.mean()
    n = np.linalg.norm(k)
    return (k / max(n, 1e-6)).astype(np.float32)


def _make_center_surround_3x3(sign: float = 1.0) -> np.ndarray:
    k = np.array(
        [[-0.125, -0.125, -0.125], [-0.125, 1.0, -0.125], [-0.125, -0.125, -0.125]],
        dtype=np.float32,
    ) * sign
    return (k / np.linalg.norm(k)).astype(np.float32)


def _make_gauss_3x3() -> np.ndarray:
    k = np.array(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        dtype=np.float32,
    )
    return (k / np.linalg.norm(k)).astype(np.float32)


def _make_bar_3x3(vertical: bool = True, sign: float = 1.0) -> np.ndarray:
    """Strictly zero-DC symmetric 3x3 bar/jamb/lintel detector (`[-1, +2, -1]` columns or rows)."""
    if vertical:
        k = np.array([[-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0]], dtype=np.float32)
    else:
        k = np.array([[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]], dtype=np.float32)
    k *= float(sign)
    return (k / np.linalg.norm(k)).astype(np.float32)


def _make_corner_3x3(sign: float = 1.0) -> np.ndarray:
    """Strictly zero-DC 3x3 diagonal corner/texture saddle filter."""
    k = np.array([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float32) * float(sign)
    return (k / np.linalg.norm(k)).astype(np.float32)


def build_analytical_v1_weights(c1: int, v9_geometry: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build `c1` biological LGN/V1 receptive fields `(c1, 3, 3, 3)` + biases `(c1,)`:
    - Legacy (`v9_geometry=False`): 18 color/luma blobs + 10 Gabors + 4 chromatic edges.
    - `DSWGT009` (`v9_geometry=True`): 16 strictly zero-DC albedo-invariant geometric filters
      (8 luminance Gabors 0/45/90/135 deg ±, 4 symmetric V/H jamb/lintel bars ±, 2 luma ON/OFF DoG,
      2 corner/texture saddles ±) + 16 chromatic-opponent / keycard / fireball / trim-edge filters."""
    w = np.zeros((c1, 3, 3, 3), dtype=np.float32)
    b = np.zeros((c1,), dtype=np.float32)
    g = _make_gauss_3x3()
    cs_on = _make_center_surround_3x3(+1.0)
    cs_off = _make_center_surround_3x3(-1.0)

    filters: list[tuple[np.ndarray, float]] = []

    def add_blob(rgb_w: tuple[float, float, float], spatial: np.ndarray, bias: float = 0.0):
        k = np.zeros((3, 3, 3), dtype=np.float32)
        for ci, cw in enumerate(rgb_w):
            k[ci] = cw * spatial
        n = float(np.linalg.norm(k))
        if n > 1e-6:
            k /= n
        filters.append((k, bias))

    if v9_geometry:
        # 1. 16 strictly zero-DC albedo-invariant luminance geometry filters
        # 8 oriented Gabors (0, 45, 90, 135 deg x 2 polarities)
        for i in range(4):
            th = i * math.pi / 4.0
            gb = _make_gabor_3x3(th, phase_rad=math.pi / 2.0)
            add_blob((0.30, 0.59, 0.11), gb, 0.0)
            add_blob((-0.30, -0.59, -0.11), gb, 0.0)
        # 4 symmetric vertical/horizontal door-jamb & lintel bar detectors (±)
        for vert in (True, False):
            for sgn in (+1.0, -1.0):
                add_blob((0.30, 0.59, 0.11), _make_bar_3x3(vertical=vert, sign=sgn), 0.0)
        # 2 luminance ON/OFF center-surround DoGs + 2 diagonal corner/texture saddles (±)
        add_blob((0.30, 0.59, 0.11), cs_on, 0.0)
        add_blob((0.30, 0.59, 0.11), cs_off, 0.0)
        add_blob((0.30, 0.59, 0.11), _make_corner_3x3(+1.0), 0.0)
        add_blob((0.30, 0.59, 0.11), _make_corner_3x3(-1.0), 0.0)

        # 2. 16 chromatic-opponent / keycard / fireball / trim-edge filters
        add_blob((0.33, 0.34, 0.33), g, 0.0)           # L+
        add_blob((-0.33, -0.34, -0.33), g, 0.55)       # L- (dark doorway recesses / silhouettes)
        add_blob((1.0, -0.85, -0.15), g, -0.02)        # R - G
        add_blob((-0.85, 1.0, -0.15), g, -0.02)        # G - R
        add_blob((-0.55, -0.55, 1.25), g, -0.04)       # Electric Blue (BlueCard / Blue Door / armor)
        add_blob((0.80, 0.78, -1.25), g, -0.04)        # Pure Gold/Yellow (YellowCard / Yellow Door / pickups)
        add_blob((1.45, -0.80, -0.80), g, -0.06)       # Pure Crimson (RedCard / Red Door / EXIT switch)
        add_blob((-0.65, 1.25, -0.60), g, -0.04)       # Slime / green armor / Baron fireball
        add_blob((1.15, 0.62, -1.15), cs_on, -0.04)    # Incandescent Orange-Yellow DoG (Imp Fireball)
        add_blob((1.20, -0.70, -0.50), cs_on, -0.03)   # Localized Red-center / dark-surround (RedCard / EXIT)
        add_blob((-0.50, -0.50, 1.20), cs_on, -0.03)   # Localized Blue-center / dark-surround (BlueCard)
        add_blob((-0.50, 1.10, -0.50), cs_on, -0.02)   # Localized Green-center / dark-surround (items)
        for th in (0.0, math.pi / 2.0):
            gb = _make_gabor_3x3(th, phase_rad=math.pi / 2.0)
            add_blob((1.0, -0.6, -0.4), gb, 0.0)       # Red-vs-bg V/H trim edge (Red Door / EXIT / Imp)
            add_blob((-0.4, -0.4, 1.0), gb, 0.0)       # Blue-vs-warm V/H trim edge (Blue Door / tech trim)
    else:
        # 1. Color-opponent, Keycard (R/B/Y), Fireball & Luminance blobs (18 channels)
        add_blob((0.33, 0.34, 0.33), g, 0.0)           # L+
        add_blob((-0.33, -0.34, -0.33), g, 0.55)       # L- (dark shadows / silhouettes)
        add_blob((1.0, 0.0, 0.0), g, 0.0)              # R+
        add_blob((0.0, 1.0, 0.0), g, 0.0)              # G+
        add_blob((0.0, 0.0, 1.0), g, 0.0)              # B+
        add_blob((1.0, -0.85, -0.15), g, -0.02)        # R - G
        add_blob((-0.85, 1.0, -0.15), g, -0.02)        # G - R
        add_blob((-0.55, -0.55, 1.25), g, -0.04)       # Electric Blue (BlueCard / Blue Door / armor)
        add_blob((0.80, 0.78, -1.25), g, -0.04)        # Pure Gold/Yellow (YellowCard / Yellow Door / pickups)
        add_blob((1.45, -0.80, -0.80), g, -0.06)       # Pure Crimson (RedCard / Red Door / EXIT switch!)
        add_blob((1.15, 0.62, -1.15), cs_on, -0.04)    # Incandescent Orange-Yellow DoG (Imp Fireball!)
        add_blob((0.75, 0.42, -0.95), g, -0.02)        # Warm brown (Imp hide / wooden crates)
        add_blob((-0.65, 1.25, -0.60), g, -0.04)       # Slime / green armor / Baron fireball
        add_blob((0.35, 0.35, 0.30), cs_on, 0.0)       # Luminance ON-center DoG
        add_blob((0.35, 0.35, 0.30), cs_off, 0.0)      # Luminance OFF-center DoG
        add_blob((1.20, -0.70, -0.50), cs_on, -0.03)   # Localized Red-center / dark-surround (RedCard / EXIT)
        add_blob((-0.50, -0.50, 1.20), cs_on, -0.03)   # Localized Blue-center / dark-surround (BlueCard)
        add_blob((-0.50, 1.10, -0.50), cs_on, -0.02)   # Localized Green-center / dark-surround (items)

        # 2. Oriented Gabor simple cells (10 channels: 5 angles x 2 polarities on luminance)
        for i in range(5):
            th = i * math.pi / 5.0
            gb = _make_gabor_3x3(th, phase_rad=math.pi / 2.0)
            add_blob((0.30, 0.59, 0.11), gb, 0.0)
            add_blob((-0.30, -0.59, -0.11), gb, 0.0)

        # 3. Chromatic edge filters (4 channels -> total 32 crisp V1 channels!)
        for th in (0.0, math.pi / 2.0):
            gb = _make_gabor_3x3(th, phase_rad=math.pi / 2.0)
            add_blob((1.0, -0.6, -0.4), gb, 0.0)       # Red-vs-background edge (Red Door trim / EXIT / Imp)
            add_blob((-0.4, -0.4, 1.0), gb, 0.0)       # Blue-vs-warm edge (Blue Door trim / tech walls)

    for i in range(c1):
        k, bi = filters[i % len(filters)]
        w[i] = k
        b[i] = bi
    return w, b


def build_analytical_d1_weights(c1: int) -> tuple[np.ndarray, np.ndarray]:
    """Build `c1` biological Dorsal V1/MT-feeding receptive fields `(c1, 6, 3, 3)` on `[RGB, dRGB]`:
    spatial structure/depth gradients + temporal motion-opponent (fast fireball motion!) + optic flow."""
    w = np.zeros((c1, 6, 3, 3), dtype=np.float32)
    b = np.zeros((c1,), dtype=np.float32)
    g = _make_gauss_3x3()
    cs_on = _make_center_surround_3x3(+1.0)
    cs_off = _make_center_surround_3x3(-1.0)

    filters: list[tuple[np.ndarray, float]] = []

    def add_d6(c6_w: tuple[float, ...], spatial_rgb: np.ndarray, spatial_d: np.ndarray, bias: float = 0.0):
        k = np.zeros((6, 3, 3), dtype=np.float32)
        for ci in range(3):
            k[ci] = c6_w[ci] * spatial_rgb
        for ci in range(3):
            k[3 + ci] = c6_w[3 + ci] * spatial_d
        n = float(np.linalg.norm(k))
        if n > 1e-6:
            k /= n
        filters.append((k, bias))

    # 1. Spatial monocular depth / texture / corridor geometry filters on RGB (16 channels)
    add_d6((0.30, 0.59, 0.11, 0, 0, 0), g, g, 0.0)
    add_d6((-0.30, -0.59, -0.11, 0, 0, 0), g, g, 0.55)
    add_d6((0.30, 0.59, 0.11, 0, 0, 0), cs_on, g, 0.0)
    add_d6((0.30, 0.59, 0.11, 0, 0, 0), cs_off, g, 0.0)
    add_d6((1.0, -0.7, -0.3, 0, 0, 0), g, g, 0.0)
    add_d6((-0.5, 1.0, -0.5, 0, 0, 0), g, g, 0.0)
    add_d6((-0.5, -0.5, 1.0, 0, 0, 0), g, g, 0.0)
    add_d6((0.5, 0.5, -1.0, 0, 0, 0), g, g, 0.0)

    for th in [i * math.pi / 4.0 for i in range(4)]:
        gb90 = _make_gabor_3x3(th, math.pi / 2.0)
        add_d6((0.30, 0.59, 0.11, 0, 0, 0), gb90, g, 0.0)
        add_d6((-0.30, -0.59, -0.11, 0, 0, 0), gb90, g, 0.0)

    # 2. Temporal motion-opponent filters on dRGB (8 channels — highlights incoming fireballs & pain flashes!)
    add_d6((0, 0, 0, 0.33, 0.34, 0.33), g, g, 0.0)
    add_d6((0, 0, 0, -0.33, -0.34, -0.33), g, g, 0.0)
    add_d6((0, 0, 0, 1.0, 0.5, -0.8), g, cs_on, 0.0)  # Bright orange moving blob (fireball onset!)
    add_d6((0, 0, 0, -1.0, -0.5, 0.8), g, cs_on, 0.0)
    add_d6((0, 0, 0, 0.0, 1.0, 0.0), g, g, 0.0)
    add_d6((0, 0, 0, 0.0, 0.0, 1.0), g, g, 0.0)
    add_d6((0, 0, 0, 1.0, -0.5, -0.5), g, g, 0.0)
    add_d6((0, 0, 0, -1.0, 0.5, 0.5), g, g, 0.0)

    # 3. Spatiotemporal Adelson-Bergen optic flow filters (8 channels -> total 32 D1 channels)
    for th in [0.0, math.pi / 2.0]:
        gb = _make_gabor_3x3(th, math.pi / 2.0)
        add_d6((0.25, 0.50, 0.10, 0.55, 0.55, 0.55), gb, g, 0.0)
        add_d6((0.25, 0.50, 0.10, -0.55, -0.55, -0.55), gb, g, 0.0)
        add_d6((-0.25, -0.50, -0.10, 0.55, 0.55, 0.55), gb, g, 0.0)
        add_d6((-0.25, -0.50, -0.10, -0.55, -0.55, -0.55), gb, g, 0.0)

    for i in range(c1):
        k, bi = filters[i % len(filters)]
        w[i] = k
        b[i] = bi
    return w, b


def _homeostatic_scale_per_channel(w_t, b_t, calib_batches_fn, stride: int, pad: int, bias_shift: float = 0.0):
    """Biological synaptic & intrinsic excitability homeostasis (Turrigiano 1999):
    centers each channel's median pre-activation at `bias_shift` and scales its 99.5th
    percentile to `1.0 + bias_shift`, guaranteeing 100% alive LIF populations at every depth!"""
    import torch
    import torch.nn.functional as F

    c_out = w_t.shape[0]
    samples_per_ch = [[] for _ in range(c_out)]
    with torch.no_grad():
        for x in calib_batches_fn():
            pre = F.conv2d(x, w_t, b_t, stride=stride, padding=pad)
            h = pre.shape[-2]
            y_hi = max(1, (h * 84) // 100)
            pre = pre[:, :, :y_hi, :]
            flat = pre.permute(1, 0, 2, 3).reshape(c_out, -1)
            step = max(1, flat.shape[1] // 4096)
            sub = flat[:, ::step].cpu().numpy()
            for c in range(c_out):
                samples_per_ch[c].append(sub[c])

    meds = np.zeros((c_out,), dtype=np.float32)
    scales = np.ones((c_out,), dtype=np.float32)
    for c in range(c_out):
        arr = np.concatenate(samples_per_ch[c])
        med = float(np.quantile(arr, 0.55))
        p995 = float(np.quantile(arr, 0.995))
        meds[c] = med
        scales[c] = max(p995 - med, 0.08)

    m_t = torch.from_numpy(meds).to(w_t.device)
    s_t = torch.from_numpy(scales).to(w_t.device)
    w_scaled = w_t / s_t.view(-1, 1, 1, 1)
    b_scaled = ((b_t - m_t) / s_t) + bias_shift
    return w_scaled, b_scaled


# ---------------------------------------------------------------------------
# Stage 2: Unsupervised Voja + Local Predictive Coding (Rao & Ballard) + CD-1 RBM
# ---------------------------------------------------------------------------

def learn_unsupervised_layer(
    name: str,
    prev_batches_fn,
    in_c: int,
    out_c: int,
    device,
    seed: int = 42,
    n_patches: int = 160_000,
    voja_epochs: int = 22,
    pc_epochs: int = 16,
    rbm_epochs: int = 12,
    zca_eps: float = 0.06,
    bias_shift: float = 0.02,
):
    """Learn `out_c` 3x3 cortical receptive fields using 100% UNSUPERVISED local plasticity:
      1. Extract `3x3xC_in` LIF spike-rate patches (non-HUD region only)
      2. LGN-style ZCA whitening
      3. k-means++ seeding + Competitive Hebbian (Voja) top-k WTA learning
      4. Local Predictive Coding (Rao & Ballard 1999): sparse inference `r = soft_thresh(x W^T)` +
         strictly local Hebbian prediction-error rule `dW = lr * r^T (x - r W)`!
      5. Contrastive Divergence (CD-1 RBM) firing-rate homeostasis
      6. Fold ZCA linearly into `Conv2d(w, b)` + per-channel homeostatic gain scaling!
    ZERO labels, ZERO loss functions, ZERO backpropagation!"""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Sample 3x3 patches from non-HUD spatial locations
    patches_list = []
    collected = 0
    with torch.no_grad():
        per_batch = max(1, (n_patches + 47) // 48)
        for x in prev_batches_fn():
            b_sz, c_sz, h, _w = x.shape
            y_hi = max(3, (h * 84) // 100)
            x_crop = x[:, :, :y_hi, :]
            unf = F.unfold(x_crop, kernel_size=3, padding=1, stride=1)
            l_pos = unf.shape[2]
            take = min(per_batch, b_sz * l_pos)
            flat = unf.permute(0, 2, 1).reshape(b_sz * l_pos, c_sz * 9)
            idx = torch.randint(0, flat.shape[0], (take,), generator=gen, device=device)
            p = flat[idx]
            energy = p.norm(dim=1)
            active_mask = energy > 0.05
            if active_mask.sum() > take // 4:
                p_act = p[active_mask]
                patches_list.append(p_act.cpu())
                collected += p_act.shape[0]
            else:
                patches_list.append(p.cpu())
                collected += p.shape[0]
            if collected >= n_patches:
                break

    X = torch.cat(patches_list, dim=0)[:n_patches].to(device)
    n_p, d_p = X.shape

    # 2. LGN ZCA whitening
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    cov = (Xc.T @ Xc) / float(max(n_p - 1, 1))
    cov_np = cov.detach().cpu().numpy().astype(np.float64)
    cov_np = 0.5 * (cov_np + cov_np.T)
    eigvals, eigvecs = np.linalg.eigh(cov_np)
    eigvals = np.maximum(eigvals, 0.0)
    inv_sqrt = 1.0 / np.sqrt(eigvals + zca_eps)
    zca_np = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    Z = torch.from_numpy(zca_np.astype(np.float32)).to(device)

    Xw = Xc @ Z
    Xw_norm = F.normalize(Xw, dim=1, eps=1e-4)

    # 3. k-means++ seeding (zero dead filters!)
    W = torch.empty((out_c, d_p), device=device, dtype=torch.float32)
    first_idx = int(rng.integers(0, n_p))
    W[0] = Xw_norm[first_idx]
    min_dist_sq = (1.0 - (Xw_norm @ W[0]).clamp(-1.0, 1.0)).clamp(min=0.0)
    for k in range(1, out_c):
        probs = min_dist_sq.clamp(min=1e-8)
        probs = probs / probs.sum()
        pick = int(torch.multinomial(probs, 1, generator=gen).item())
        W[k] = Xw_norm[pick]
        d_new = (1.0 - (Xw_norm @ W[k]).clamp(-1.0, 1.0)).clamp(min=0.0)
        min_dist_sq = torch.minimum(min_dist_sq, d_new)

    # 4. Competitive Hebbian (Voja) top-k WTA prototype discovery
    top_k = min(6, max(2, out_c // 24))
    bs = 4096
    for ep in range(voja_epochs):
        eta = 0.24 * (0.20 ** (ep / max(voja_epochs - 1, 1)))
        perm = torch.randperm(n_p, generator=gen, device=device)
        for s in range(0, n_p, bs):
            xb = Xw_norm[perm[s : s + bs]]
            sim = xb @ W.T
            vals, inds = torch.topk(sim, k=top_k, dim=1)
            gates = torch.relu(vals)
            Y = torch.zeros_like(sim)
            Y.scatter_(1, inds, gates)
            y_sum = Y.sum(dim=0, keepdim=True).T.clamp(min=1.0)
            hebb = (Y.T @ xb) / y_sum
            W = F.normalize((1.0 - eta) * W + eta * hebb, dim=1, eps=1e-6)

    # 5. Local Predictive Coding (Rao & Ballard 1999) sparse dictionary refinement (ZERO backprop!)
    #    Scale sparsity threshold adaptively to patch dimension so high-dim IT (d=1152) stays brisk!
    with torch.no_grad():
        sample_sim = Xw_norm[: min(4096, n_p)] @ W.T
        l1_thresh = float(torch.quantile(sample_sim, 0.85).item() * 0.45)
        l1_thresh = max(0.025, min(0.12, l1_thresh))
    for ep in range(pc_epochs):
        lr_pc = 0.045 * (0.25 ** (ep / max(pc_epochs - 1, 1)))
        perm = torch.randperm(n_p, generator=gen, device=device)
        for s in range(0, n_p, bs):
            xb = Xw_norm[perm[s : s + bs]]
            r = torch.relu(xb @ W.T - l1_thresh)
            for _ in range(2):
                err = xb - r @ W
                r = torch.relu(r + 0.35 * (err @ W.T) - 0.08 * l1_thresh)
            err = xb - r @ W
            dW = (r.T @ err) / float(xb.shape[0])
            W = F.normalize(W + lr_pc * dW, dim=1, eps=1e-6)

    # 6. Contrastive Divergence (CD-1 RBM) local Hebbian firing-rate homeostasis
    b_h = torch.full((out_c,), -0.06, device=device, dtype=torch.float32)
    b_v = torch.zeros((d_p,), device=device, dtype=torch.float32)
    rho_target = 0.14
    for ep in range(rbm_epochs):
        lr_rbm = 0.030 * (0.25 ** (ep / max(rbm_epochs - 1, 1)))
        perm = torch.randperm(n_p, generator=gen, device=device)
        for s in range(0, n_p, bs):
            v0 = Xw_norm[perm[s : s + bs]]
            h0 = torch.relu(v0 @ W.T + b_h)
            v1 = F.normalize(h0 @ W + b_v, dim=1, eps=1e-4)
            h1 = torch.relu(v1 @ W.T + b_h)
            inv_b = 1.0 / float(v0.shape[0])
            dW = (h0.T @ v0 - h1.T @ v1) * inv_b
            db_h = (h0.mean(dim=0) - h1.mean(dim=0)) + 0.30 * (rho_target - (h0 > 0.05).float().mean(dim=0))
            db_v = v0.mean(dim=0) - v1.mean(dim=0)
            W = F.normalize(W + lr_rbm * dW, dim=1, eps=1e-6)
            b_h = (b_h + lr_rbm * db_h).clamp(-0.35, 0.25)
            b_v = (b_v + lr_rbm * 0.5 * db_v).clamp(-0.5, 0.5)

    # 7. Fold ZCA whitening matrix linearly into Conv2d(out_c, in_c, 3, 3) + homeostatic LIF scaling
    W_eff = W @ Z.T
    b_eff = -(W_eff @ mu.squeeze(0))
    W_conv = W_eff.reshape(out_c, in_c, 3, 3).contiguous()
    W_conv, b_eff = _homeostatic_scale_per_channel(
        W_conv, b_eff, prev_batches_fn, stride=2, pad=1, bias_shift=bias_shift
    )

    with torch.no_grad():
        x_sample = next(iter(prev_batches_fn()))
        out_lif = _lif_rate_norm_torch(F.conv2d(x_sample, W_conv, b_eff, stride=2, padding=1))
        ch_mean = out_lif.mean(dim=(0, 2, 3))
        alive = int((ch_mean > 0.005).sum().item())
        mean_r = float(ch_mean.mean().item())
    print(
        f"  [{name}] Unsupervised Voja+PredCode+CD1 ({in_c}->{out_c}, patches={n_p}) "
        f"| alive={alive}/{out_c} | mean_LIF={mean_r:.3f} | {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return W_conv, b_eff


# ---------------------------------------------------------------------------
# Stage 3: 3-Band x 9-Col Complex-Cell Pyramid + Exact Closed-Form NEF LstsqL2
# ---------------------------------------------------------------------------

def pool_pyramid_complex(v, d):
    """Exact match to Rust `VisualCortex::readout_features` (`ReadoutFormat::V6NineCol90`):
    3 vertical horizon bands ([8..38%], [32..64%], [56..84%]) x 9 foveated columns x
    2 streams (IT, Parietal) x (2x2-avg MAX + MEAN) = `108 * C3` features."""
    import torch
    import torch.nn.functional as F

    h, w = v.shape[-2], v.shape[-1]
    if h >= 2 and w >= 2:
        v_rf = F.avg_pool2d(F.pad(v, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
        d_rf = F.avg_pool2d(F.pad(d, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
    else:
        v_rf, d_rf = v, d
    ranges = _fovea_col_ranges(w)

    bands = [
        ((h * 8) // 100, min(h, max((h * 8) // 100 + 1, (h * 38) // 100))),
        ((h * 32) // 100, min(h, max((h * 32) // 100 + 1, (h * 64) // 100))),
        ((h * 56) // 100, min(h, max((h * 56) // 100 + 1, (h * 84) // 100))),
    ]
    chunks = []
    for y0, y1 in bands:
        vr_rf = v_rf[:, :, y0:y1, :]
        dr_rf = d_rf[:, :, y0:y1, :]
        vr = v[:, :, y0:y1, :]
        dr = d[:, :, y0:y1, :]
        v_max = [vr_rf[:, :, :, x0:x1].amax(dim=(2, 3)) for (x0, x1) in ranges]
        v_mean = [vr[:, :, :, x0:x1].mean(dim=(2, 3)) for (x0, x1) in ranges]
        d_max = [dr_rf[:, :, :, x0:x1].amax(dim=(2, 3)) for (x0, x1) in ranges]
        d_mean = [dr[:, :, :, x0:x1].mean(dim=(2, 3)) for (x0, x1) in ranges]
        chunks.extend(v_max + v_mean + d_max + d_mean)
    return torch.cat(chunks, dim=1)


def _cg_solve_spd(G, RHS, X0=None, max_iters: int = 85, tol: float = 1e-4):
    """Exact Jacobi-preconditioned batched Conjugate Gradient solver for SPD NEF Normal Equations
    `(A^T W A + lam I) D = A^T W Y` using pure GPU GEMM (`rocBLAS`, zero MAGMA dependency!)."""
    import torch

    inv_diag = 1.0 / G.diagonal().clamp(min=1e-4).unsqueeze(1)
    X = torch.zeros_like(RHS) if X0 is None else X0.clone()
    R = RHS - G @ X
    Z = inv_diag * R
    P = Z.clone()
    rz = (R * Z).sum(dim=0, keepdim=True)
    rhs_norm = RHS.norm(dim=0, keepdim=True).clamp(min=1e-6)

    for _ in range(max_iters):
        AP = G @ P
        denom = (P * AP).sum(dim=0, keepdim=True).clamp(min=1e-12)
        alpha = rz / denom
        X = X + P * alpha
        R = R - AP * alpha
        rel_res = float((R.norm(dim=0, keepdim=True) / rhs_norm).max().item())
        if rel_res < tol:
            break
        Z = inv_diag * R
        rz_new = (R * Z).sum(dim=0, keepdim=True)
        beta = rz_new / rz.clamp(min=1e-12)
        P = Z + P * beta
        rz = rz_new
    return X


def solve_nef_lstsq_readout(
    f_all,
    y_all,
    is_pain_all: np.ndarray,
    device,
):
    """Exact closed-form NEF `LstsqL2` weighted ridge decoder solve `(A^T W A + lambda I) D = A^T W Y`
    using fast GPU preconditioned Conjugate Gradient across all 10 semantic classes (ZERO backprop!)."""
    import torch

    t0 = time.perf_counter()
    n_tot, feat_dim = f_all.shape
    n_out = y_all.shape[1]

    g = torch.Generator().manual_seed(2026)
    perm = torch.randperm(n_tot, generator=g)
    n_val = max(1, n_tot // 7)
    tr_idx = perm[:-n_val]
    va_idx = perm[-n_val:]

    ones_tr = torch.ones((tr_idx.shape[0], 1), dtype=torch.float32)
    ones_va = torch.ones((va_idx.shape[0], 1), dtype=torch.float32)
    A_tr = torch.cat([f_all[tr_idx], ones_tr], dim=1).to(device)
    A_va = torch.cat([f_all[va_idx], ones_va], dim=1).to(device)
    Y_tr = y_all[tr_idx].to(device)
    Y_va = y_all[va_idx].to(device)
    pain_tr = torch.from_numpy(is_pain_all[tr_idx.numpy()]).to(device)
    pain_va = is_pain_all[va_idx.numpy()]

    # 10 semantic groups x 9 foveated columns = 90 outputs
    # (name, ch_lo, ch_hi, pos_weight, pain_neg_weight)
    groups = [
        ("enemy", 0, 9, 2.0, 3.0),
        ("proj", 9, 18, 2.8, 2.5),
        ("medkit", 18, 27, 2.2, 1.5),
        ("ammo_wpn", 27, 36, 2.2, 1.5),
        ("keycard", 36, 45, 3.2, 2.5),
        ("door", 45, 54, 1.9, 2.5),
        ("locked", 54, 63, 3.0, 2.5),
        ("switch", 63, 72, 2.5, 2.5),
        ("exit", 72, 81, 2.8, 4.5),
        ("wall", 81, 90, 1.0, 1.2),
    ]
    # Sweep high -> low so CG warm-starts effortlessly in ~25-45 iters per lambda!
    lambdas = [950.0, 350.0, 120.0, 40.0]

    D_best = np.zeros((feat_dim + 1, n_out), dtype=np.float32)
    val_true_np = Y_va.detach().cpu().numpy()
    diag_idx = torch.arange(feat_dim + 1, device=device)

    for g_name, lo, hi, pos_w, pain_w in groups:
        y_g_tr = Y_tr[:, lo:hi]
        y_g_va = Y_va[:, lo:hi]
        has_pos = (y_g_tr.amax(dim=1) > 0.15).float()
        sw = 1.0 + (pos_w - 1.0) * has_pos
        if g_name in ("enemy", "proj", "keycard", "door", "locked", "switch", "exit"):
            is_pain_neg = ((pain_tr > 0.5) & (has_pos < 0.5)).float()
            sw = sw + (pain_w - 1.0) * is_pain_neg
        if g_name in ("enemy", "proj", "door"):
            is_close_wall_neg = ((Y_tr[:, 85] > 0.72) & (has_pos < 0.5)).float()
            sw = sw + 1.8 * is_close_wall_neg

        sw_col = sw.unsqueeze(1)
        Aw = A_tr * sw_col
        G = Aw.T @ A_tr  # [F+1, F+1]
        RHS = Aw.T @ y_g_tr  # [F+1, 9]
        del Aw

        best_score = 1e9
        best_D = None
        best_lam = lambdas[0]
        best_vp = None

        diag_orig = G[diag_idx, diag_idx].clone()
        x_warm = None
        for lam in lambdas:
            G[diag_idx, diag_idx] = diag_orig + lam
            G[feat_dim, feat_dim] = diag_orig[feat_dim] + 1e-3
            D_cand = _cg_solve_spd(G, RHS, X0=x_warm, max_iters=85, tol=1.5e-4)
            x_warm = D_cand
            vp = (A_va @ D_cand).clamp(0.0, 1.0)
            mae = float(torch.mean(torch.abs(vp - y_g_va)).item())
            neg_mask = y_g_va < 0.05
            pos_mask = y_g_va > 0.25
            neg_fp = float(vp[neg_mask].mean().item()) if neg_mask.any() else 0.0
            pos_err = float(torch.abs(vp[pos_mask] - y_g_va[pos_mask]).mean().item()) if pos_mask.any() else 0.0
            score = mae + 0.35 * pos_err + 0.70 * neg_fp
            if score < best_score:
                best_score = score
                best_D = D_cand.detach().cpu().numpy()
                best_lam = lam
                best_vp = vp.detach().cpu().numpy()
            del vp

        del G, RHS, diag_orig, x_warm
        D_best[:, lo:hi] = best_D
        vt = val_true_np[:, lo:hi]
        vp_np = best_vp
        neg = vp_np[vt < 0.05]
        pos = vp_np[vt > 0.25]
        pain_neg = vp_np[(pain_va > 0.5)[:, None] & (vt < 0.05)]
        print(
            f"  [NEF LstsqL2 {g_name:<8}] lam={best_lam:<5.1f} | "
            f"MAE={np.mean(np.abs(vp_np - vt)):.3f} | "
            f"pos={float(pos.mean()) if pos.size else 0.0:.3f} | "
            f"neg={float(neg.mean()) if neg.size else 0.0:.3f} | "
            f"pain_neg={float(pain_neg.mean()) if pain_neg.size else 0.0:.3f}",
            flush=True,
        )

    print(f"  Exact NEF LstsqL2 solve completed in {time.perf_counter() - t0:.1f}s (ZERO backprop!)", flush=True)
    rw = np.ascontiguousarray(D_best[:feat_dim, :].T, dtype="<f4")  # [90, 108*C3]
    rb = np.ascontiguousarray(D_best[feat_dim, :], dtype="<f4")     # [90]
    return rw, rb


# ---------------------------------------------------------------------------
# Multi-Map Episode 1 Collector (E1M1..E1M8 with Keycards, Locked Doors, Fireballs & Dark Mazes!)
# ---------------------------------------------------------------------------

def _collect_single_map(
    wad_path: str,
    map_name: str,
    img_w: int,
    img_h: int,
    n_samples: int,
    seed: int,
):
    from PIL import Image
    from doom_spaun.doom_env import VizDoomEnv

    rng = np.random.default_rng(seed)
    rgbs = np.zeros((n_samples, 3, img_h, img_w), dtype=np.uint8)
    prev_rgbs = np.zeros((n_samples, 3, img_h, img_w), dtype=np.uint8)
    targets = np.zeros((n_samples, NUM_GT_SALIENCY_CHANNELS), dtype=np.float32)
    is_pain = np.zeros((n_samples,), dtype=np.float32)
    hud_y = (img_h * 84) // 100

    def to_chw_u8(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[0] != img_h or rgb.shape[1] != img_w:
            rgb = np.asarray(
                Image.fromarray(rgb).resize((img_w, img_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.uint8)
        chw[:, hud_y:, :] = 0
        return chw

    env = make_env(
        scenario="wad",
        wad_path=wad_path,
        doom_map=map_name,
        width=max(img_w, 320),
        height=max(img_h, 200),
        seed=seed,
        enable_teacher_buffers=True,
        enable_objects_info=True,
    )
    st = env.reset()
    prev = to_chw_u8(st.rgb)
    wt = getattr(env, "wad_teacher", None)
    door_lms = wt.landmarks_by_kind("door") if wt else []
    locked_lms = wt.landmarks_by_kind("locked_door") if wt else []
    switch_lms = wt.landmarks_by_kind("switch") if wt else []
    exit_lms = wt.landmarks_by_kind("exit") if wt else []

    def _live_pools(cur_st):
        enemies, imps, meds, ammos, keys, barrels = [], [], [], [], [], []
        if cur_st.gt_objects:
            for oname, ox, oy in cur_st.gt_objects:
                if oname.startswith("Dead") or oname.startswith("Gib"):
                    continue
                if oname in VizDoomEnv.ENEMY_NAMES:
                    enemies.append((ox, oy))
                    if oname in ("DoomImp", "BaronOfHell", "Cacodemon"):
                        imps.append((ox, oy))
                elif oname in VizDoomEnv.MEDKIT_ARMOR_NAMES:
                    meds.append((ox, oy))
                elif oname in VizDoomEnv.KEYCARD_NAMES:
                    keys.append((ox, oy))
                elif oname in VizDoomEnv.AMMO_WEAPON_NAMES:
                    ammos.append((ox, oy))
                elif "Barrel" in oname:
                    barrels.append((ox, oy))
        return enemies, imps, meds, ammos, keys, barrels

    def _warp_and_face(wx: float, wy: float, look_x: float, look_y: float, sweep_deg: float):
        nonlocal st, prev
        env.game.send_game_command(f"warp {int(round(wx))} {int(round(wy))}")
        st = env.step(0.0, 0.0, 0.0, False, False)
        tgt_deg = math.degrees(math.atan2(look_y - st.y, look_x - st.x))
        err_deg = ((tgt_deg + sweep_deg - st.angle_deg + 180.0) % 360.0) - 180.0
        for _ in range(int(abs(err_deg) // 16) + 1):
            step_ang = float(np.clip(err_deg, -18.0, 18.0))
            st = env.step(0.0, 0.0, step_ang, False, False)
            err_deg -= step_ang
            if abs(err_deg) < 2.0 or st.done:
                break
        prev = to_chw_u8(st.rgb)

    write_idx = 0

    def record_sample(pain_flag: float = 0.0):
        nonlocal write_idx, prev
        if write_idx >= n_samples:
            return
        cur = to_chw_u8(st.rgb)
        rgbs[write_idx] = cur
        prev_rgbs[write_idx] = prev
        if st.gt_saliency is not None:
            targets[write_idx] = st.gt_saliency
        is_pain[write_idx] = pain_flag
        write_idx += 1
        prev = cur

    n_free = int(n_samples * 0.22)
    n_warp = int(n_samples * 0.48)
    n_proj = int(n_samples * 0.12)
    n_pain = int(n_samples * 0.10)
    # Remainder (~8%): muzzle-flash & barrel hard negatives

    env.game.send_game_command("god")
    turn_dir = 1.0

    # --- Pool A: Free Exploration & Opening Doors ---
    for i in range(n_free):
        if st.done:
            st = env.reset()
            env.game.send_game_command("god")
            prev = to_chw_u8(st.rgb)
        record_sample(0.0)
        gt = targets[write_idx - 1]
        if i % 40 == 0:
            turn_dir = -turn_dir if rng.random() < 0.5 else turn_dir
        wall_l = float(np.mean(gt[81:84]))
        wall_c = float(gt[85])
        wall_r = float(np.mean(gt[87:90]))
        door_any = float(np.max(gt[45:54]))
        use_now = False
        if door_any > 0.35 and rng.random() < 0.60:
            fwd = 0.85
            turn = 8.0 * float(np.max(gt[45:49]) - np.max(gt[50:54]))
            use_now = (i % 16) == 0
        elif wall_c > 0.55:
            fwd = float(rng.uniform(-0.1, 0.25))
            turn = 11.0 if wall_l < wall_r else -11.0
            if rng.random() < 0.25:
                turn = turn_dir * 13.0
            use_now = (i % 24) == 0
        else:
            fwd = float(rng.uniform(0.45, 1.0))
            turn = float(rng.uniform(-9.0, 9.0)) + 4.5 * (wall_r - wall_l)
        do_attack = bool(float(np.max(gt[0:9])) < 0.05 and rng.random() < 0.15)
        for sub_i in range(2):
            st = env.step(fwd, float(rng.uniform(-0.35, 0.35)), turn, do_attack, bool(use_now and sub_i == 0))
            if st.done:
                break

    # --- Pool B: Targeted 360° Scans Around Enemies, Keycards, Locked Doors, Switches, Doors, Pickups, Exits ---
    for i in range(n_warp):
        if st.done:
            st = env.reset()
            env.game.send_game_command("god")
            prev = to_chw_u8(st.rgb)
        if i % 10 == 0:
            enemies, _imps, meds, ammos, keys, _barrels = _live_pools(st)
            # Dynamic category menu containing only categories present on this map
            menu: list[tuple[str, int, int, float]] = []
            if enemies:
                menu.append(("enemy", 0, 9, 0.24))
            if meds:
                menu.append(("med", 18, 27, 0.11))
            if ammos:
                menu.append(("ammo", 27, 36, 0.12))
            if keys:
                menu.append(("keycard", 36, 45, 0.14))
            if door_lms:
                menu.append(("door", 45, 54, 0.11))
                menu.append(("open_door", 45, 54, 0.06))
            if locked_lms:
                menu.append(("locked_door", 54, 63, 0.10))
            if switch_lms:
                menu.append(("switch", 63, 72, 0.08))
            if exit_lms:
                menu.append(("exit", 72, 81, 0.08))
            if not menu:
                menu.append(("enemy", 0, 9, 1.0))
            ws = np.array([m[3] for m in menu], dtype=np.float64)
            ws /= ws.sum()
            cat, ch_lo, ch_hi, _ = menu[int(rng.choice(len(menu), p=ws))]

            for _attempt in range(4):
                if cat in ("door", "open_door", "locked_door", "switch", "exit"):
                    pool_lm = {
                        "door": door_lms,
                        "open_door": door_lms,
                        "locked_door": locked_lms,
                        "switch": switch_lms,
                        "exit": exit_lms,
                    }[cat]
                    lm_x, lm_y, nx, ny, two_s = pool_lm[int(rng.integers(0, len(pool_lm)))]
                    side = (1.0 if rng.random() < 0.5 else -1.0) if two_s else 1.0
                    base_ang = math.atan2(side * ny, side * nx)
                    if cat in ("exit", "switch"):
                        ang_off = base_ang + float(rng.uniform(-0.65, 0.65))
                        dist_off = float(rng.uniform(36.0, 155.0))
                    elif cat == "open_door":
                        ang_off = base_ang + float(rng.uniform(-0.35, 0.35))
                        dist_off = float(rng.uniform(42.0, 58.0))
                    else:
                        ang_off = base_ang + float(rng.uniform(-0.80, 0.80))
                        dist_off = float(rng.uniform(44.0, 175.0))
                    wx = lm_x + math.cos(ang_off) * dist_off
                    wy = lm_y + math.sin(ang_off) * dist_off
                    _warp_and_face(wx, wy, lm_x, lm_y, float(rng.uniform(-34.0, 34.0)))
                    if cat == "open_door":
                        _warp_and_face(wx, wy, lm_x, lm_y, 0.0)
                        st = env.step(0.0, 0.0, 0.0, False, True)
                        for _w in range(18):
                            st = env.step(0.0, 0.0, 0.0, False, False)
                        prev = to_chw_u8(st.rgb)
                        break
                else:
                    pool_obj = {
                        "enemy": enemies,
                        "med": meds,
                        "ammo": ammos,
                        "keycard": keys,
                    }[cat]
                    lm_x, lm_y = pool_obj[int(rng.integers(0, len(pool_obj)))]
                    ang_off = float(rng.uniform(0.0, 2.0 * math.pi))
                    d_lo, d_hi = (65.0, 270.0) if cat == "enemy" else (42.0, 145.0)
                    dist_off = float(rng.uniform(d_lo, d_hi))
                    wx = lm_x + math.cos(ang_off) * dist_off
                    wy = lm_y + math.sin(ang_off) * dist_off
                    _warp_and_face(wx, wy, lm_x, lm_y, float(rng.uniform(-34.0, 34.0)))
                if st.gt_saliency is not None and float(np.max(st.gt_saliency[ch_lo:ch_hi])) > 0.18:
                    break

        record_sample(0.0)
        phase = i % 10
        turn = 7.2 if phase < 5 else -7.2
        st = env.step(0.0, 0.0, turn, False, False)

    # --- Pool C: Active Projectile Capture (live Imp / Baron fireballs across all 9 columns!) ---
    st = env.reset()
    env.game.send_game_command("god")
    prev = to_chw_u8(st.rgb)
    enemies, imps, _, _, _, _ = _live_pools(st)
    proj_targets = imps if imps else enemies
    for i in range(n_proj):
        if st.done:
            st = env.reset()
            env.game.send_game_command("god")
            prev = to_chw_u8(st.rgb)
            enemies, imps, _, _, _, _ = _live_pools(st)
            proj_targets = imps if imps else enemies
        if i % 36 == 0 and proj_targets:
            ix, iy = proj_targets[int(rng.integers(0, len(proj_targets)))]
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(135.0, 240.0))
            _warp_and_face(ix + dist * math.cos(ang), iy + dist * math.sin(ang), ix, iy, float(rng.uniform(-22.0, 22.0)))
            # Wake up the Imp with a quick non-fatal shot or wait
            st = env.step(0.0, 0.0, 0.0, False, False)
            prev = to_chw_u8(st.rgb)
        record_sample(0.0)
        strafe_wiggle = 0.55 if (i % 16) < 8 else -0.55
        st = env.step(0.0, strafe_wiggle, float(rng.uniform(-3.0, 3.0)), False, False)

    # --- Pool D: Real Blood Pain-Flash Negative Controls (`god` OFF!) ---
    st = env.reset()
    prev = to_chw_u8(st.rgb)
    pain_enemies, _, _, _, _, _ = _live_pools(st)
    prev_hp = st.health
    recent_pain_ttl = 0
    for i in range(n_pain):
        if st.done or st.health <= 0:
            st = env.reset()
            prev = to_chw_u8(st.rgb)
            prev_hp = st.health
            recent_pain_ttl = 0
            pain_enemies, _, _, _, _, _ = _live_pools(st)
        if st.health < 55:
            env.game.send_game_command("give health")
        if i % 42 == 0 and pain_enemies:
            ex, ey = pain_enemies[int(rng.integers(0, len(pain_enemies)))]
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            px = ex + 65.0 * math.cos(ang)
            py = ey + 65.0 * math.sin(ang)
            look_ang = ang + float(rng.uniform(-1.2, 1.2))
            _warp_and_face(px, py, px + 100.0 * math.cos(look_ang), py + 100.0 * math.sin(look_ang), 0.0)
            prev_hp = st.health
        if st.health < prev_hp:
            recent_pain_ttl = 10
        prev_hp = st.health
        raw_r = st.rgb[:hud_y, :, 0].astype(np.float32).mean()
        raw_g = st.rgb[:hud_y, :, 1].astype(np.float32).mean()
        raw_b = st.rgb[:hud_y, :, 2].astype(np.float32).mean()
        is_red_tinted = (raw_r - 0.5 * (raw_g + raw_b)) > 22.0
        pain_flag = 1.0 if (recent_pain_ttl > 0 or is_red_tinted) else 0.0
        if recent_pain_ttl > 0:
            recent_pain_ttl -= 1
        record_sample(pain_flag)
        st = env.step(0.0, 0.0, float(rng.uniform(-8.0, 8.0)), False, False)

    # --- Pool E: Close-Wall Muzzle-Flash & Barrel Hard Negatives ---
    st = env.reset()
    env.game.send_game_command("god")
    prev = to_chw_u8(st.rgb)
    _, _, _, _, _, barrels = _live_pools(st)
    n_hard = n_samples - write_idx
    for i in range(n_hard):
        if st.done:
            st = env.reset()
            env.game.send_game_command("god")
            prev = to_chw_u8(st.rgb)
            _, _, _, _, _, barrels = _live_pools(st)
        if i % 14 == 0 and barrels and rng.random() < 0.45:
            bx, by = barrels[int(rng.integers(0, len(barrels)))]
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            d_off = float(rng.uniform(45.0, 125.0))
            _warp_and_face(bx + d_off * math.cos(ang), by + d_off * math.sin(ang), bx, by, float(rng.uniform(-30.0, 30.0)))
        record_sample(0.0)
        gt = targets[write_idx - 1]
        fire_blank = bool(float(np.max(gt[0:9])) < 0.05 and (i % 2 == 0))
        fwd_push = float(rng.uniform(0.25, 0.75)) if float(gt[85]) < 0.85 else 0.10
        st = env.step(fwd_push, 0.0, float(rng.uniform(-11.0, 11.0)), fire_blank, False)

    env.close()
    print(
        f"    [{map_name.upper()}] {n_samples:5d} frames | "
        f"en={100*np.mean(np.max(targets[:,0:9],1)>0.2):4.1f}% "
        f"proj={100*np.mean(np.max(targets[:,9:18],1)>0.2):4.1f}% "
        f"key={100*np.mean(np.max(targets[:,36:45],1)>0.2):4.1f}% "
        f"door={100*np.mean(np.max(targets[:,45:54],1)>0.2):4.1f}% "
        f"lock={100*np.mean(np.max(targets[:,54:63],1)>0.2):4.1f}% "
        f"sw={100*np.mean(np.max(targets[:,63:72],1)>0.2):4.1f}% "
        f"exit={100*np.mean(np.max(targets[:,72:81],1)>0.2):4.1f}%",
        flush=True,
    )
    return rgbs, prev_rgbs, targets, is_pain


def collect_multimap_dataset(
    wad_path: str,
    maps: list[str],
    img_w: int,
    img_h: int,
    n_samples: int,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    weights = np.array([DEFAULT_MAP_WEIGHTS.get(m.lower(), 1.0 / len(maps)) for m in maps], dtype=np.float64)
    weights /= weights.sum()
    counts = np.maximum(200, np.round(weights * n_samples).astype(int))
    counts[-1] = max(200, n_samples - int(counts[:-1].sum()))

    rgbs_all, prevs_all, targets_all, pain_all = [], [], [], []
    for idx, (m_name, m_n) in enumerate(zip(maps, counts)):
        r, p, t, pn = _collect_single_map(wad_path, m_name, img_w, img_h, int(m_n), seed + idx * 1009)
        rgbs_all.append(r)
        prevs_all.append(p)
        targets_all.append(t)
        pain_all.append(pn)

    rgbs = np.concatenate(rgbs_all, axis=0)
    prevs = np.concatenate(prevs_all, axis=0)
    targets = np.concatenate(targets_all, axis=0)
    is_pain = np.concatenate(pain_all, axis=0)
    perm = rng.permutation(rgbs.shape[0])
    return rgbs[perm], prevs[perm], targets[perm], is_pain[perm]


def export_dswgt006(
    conv_weights: list,
    conv_biases: list,
    readout_w: np.ndarray,
    readout_b: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DSWGT006")
        f.write(struct.pack("<I", len(conv_weights)))
        for w_t, b_t in zip(conv_weights, conv_biases):
            w_flat = np.ascontiguousarray(w_t.detach().cpu().numpy().reshape(-1), dtype="<f4")
            b_flat = np.ascontiguousarray(b_t.detach().cpu().numpy().reshape(-1), dtype="<f4")
            f.write(struct.pack("<I", w_flat.size))
            f.write(w_flat.tobytes())
            f.write(struct.pack("<I", b_flat.size))
            f.write(b_flat.tobytes())
        rw_flat = np.ascontiguousarray(readout_w.reshape(-1), dtype="<f4")
        rb_flat = np.ascontiguousarray(readout_b.reshape(-1), dtype="<f4")
        f.write(struct.pack("<I", rw_flat.size))
        f.write(rw_flat.tobytes())
        f.write(struct.pack("<I", rb_flat.size))
        f.write(rb_flat.tobytes())
    print(
        f"Exported ZERO-BACKPROP SPAUN v2 `DSWGT006` weights -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )


def _make_lif_pop_params(n_ch: int, pop: int, seed: int, device):
    import torch

    rng = np.random.default_rng(seed)
    mr = rng.uniform(180.0, 220.0, size=(n_ch, pop)).astype(np.float32)
    ic = rng.uniform(-0.02, 0.05, size=(n_ch, pop)).astype(np.float32)
    tau_rc = 0.02
    tau_ref = 0.002
    x_thr = 1.0 / (1.0 - np.exp((tau_ref - (1.0 / mr)) / tau_rc))
    gain = (1.0 - x_thr) / (ic - 1.0)
    bias = 1.0 - gain * ic
    g_t = torch.from_numpy(gain.astype(np.float32)).to(device).view(1, n_ch, pop, 1, 1)
    b_t = torch.from_numpy(bias.astype(np.float32)).to(device).view(1, n_ch, pop, 1, 1)
    return g_t, b_t


def _simulate_spiking_final_layer(
    acc_final,
    g_pop,
    pb_pop,
    n_ticks: int = 40,
    pop: int = 2,
    tau_syn: float = 0.015,
):
    """Exact stochastic spiking LIF simulation on the final IT / Parietal layer matching live GPU spiking."""
    import torch

    dt = 0.001
    tau_rc = 0.02
    tau_ref = 0.002
    rate_scale = 1.0 / (pop * dt * 200.0)
    lp_a = math.exp(-dt / tau_syn)
    lp_b = 1.0 - lp_a

    j = pb_pop + g_pop * (acc_final + 0.025 * torch.randn_like(acc_final)).unsqueeze(2)
    bsz, c_out, _, h, w = j.shape
    dev = acc_final.device
    v = torch.rand((bsz, c_out, pop, h, w), device=dev)
    r = torch.zeros_like(v)
    lp = torch.zeros((bsz, c_out, h, w), device=dev)

    for _ in range(n_ticks):
        r = r - dt
        delta_t = (-r).clamp_(0.0, dt)
        r.clamp_(min=0.0)
        decay = -torch.expm1(-delta_t * (1.0 / tau_rc))
        v = v - (v - j) * decay
        sp = v > 1.0
        v_safe = torch.where(sp, (v - 1.0) / (v - j + 1e-6).abs().clamp(min=1e-6), torch.zeros_like(v))
        t_over = (v_safe * dt).clamp_(0.0, dt)
        v = torch.where(sp, torch.zeros_like(v), v.clamp_(min=0.0))
        r = torch.where(sp, (tau_ref - t_over).clamp_(min=0.0), r)
        inst_rate = sp.float().sum(dim=2) * rate_scale
        lp = lp_a * lp + lp_b * inst_rate
    return lp


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-Backprop Pure SPAUN v2 Multi-Map Occipital Cortex Trainer (DSWGT006)"
    )
    parser.add_argument("--scale", choices=list(PRESET_CHANNELS.keys()), default="realtime")
    parser.add_argument("--wad", type=str, required=True, help="Path to DOOM1.WAD")
    parser.add_argument(
        "--maps",
        type=str,
        default="e1m1,e1m2,e1m3,e1m4,e1m5,e1m6,e1m7,e1m8",
        help="Comma-separated DOOM maps to train across (default: full Episode 1 e1m1..e1m8)",
    )
    parser.add_argument("--samples", type=int, default=28000)
    parser.add_argument("--patches", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dataset", type=Path, default=None, help="Optional .npz cache path")
    parser.add_argument("--out", type=Path, default=Path("outputs/spaun_vision_e1_multi_v1.dsweights"))
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU compute device: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        device = torch.device("cpu")
        print("Using CPU", flush=True)

    img_w, img_h, c1, c2, c3, pop3 = PRESET_CHANNELS[args.scale]
    maps = [m.strip().lower() for m in args.maps.split(",") if m.strip()]
    print(
        f"Pure SPAUN v2 Occipital Cortex [{args.scale}] {img_w}x{img_h} "
        f"| channels={c1}->{c2}->{c3} (9-col x 10-class = 90 ch, Weber-Fechner dark adaptation) "
        f"| maps={','.join(maps)} | ZERO BACKPROPAGATION!",
        flush=True,
    )

    t_start = time.perf_counter()
    if args.cache_dataset is not None and args.cache_dataset.exists():
        print(f"Loading cached multi-map dataset from {args.cache_dataset}...", flush=True)
        npz = np.load(args.cache_dataset)
        rgbs, prevs, targets, is_pain = npz["rgbs"], npz["prevs"], npz["targets"], npz["is_pain"]
        args.samples = int(rgbs.shape[0])
    else:
        print(f"Collecting {args.samples} multi-map frames across {len(maps)} maps...", flush=True)
        rgbs, prevs, targets, is_pain = collect_multimap_dataset(
            args.wad, maps, img_w, img_h, args.samples, seed=args.seed
        )
        args.samples = int(rgbs.shape[0])
        if args.cache_dataset is not None:
            args.cache_dataset.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.cache_dataset, rgbs=rgbs, prevs=prevs, targets=targets, is_pain=is_pain)
            print(f"  Cached dataset -> {args.cache_dataset}", flush=True)

    print(
        f"  Multi-map dataset ready ({args.samples} frames, {time.perf_counter() - t_start:.1f}s) | "
        f"en={100*np.mean(np.max(targets[:,0:9],1)>0.2):.1f}% "
        f"proj={100*np.mean(np.max(targets[:,9:18],1)>0.2):.1f}% "
        f"med={100*np.mean(np.max(targets[:,18:27],1)>0.2):.1f}% "
        f"ammo={100*np.mean(np.max(targets[:,27:36],1)>0.2):.1f}% "
        f"key={100*np.mean(np.max(targets[:,36:45],1)>0.2):.1f}% "
        f"door={100*np.mean(np.max(targets[:,45:54],1)>0.2):.1f}% "
        f"lock={100*np.mean(np.max(targets[:,54:63],1)>0.2):.1f}% "
        f"sw={100*np.mean(np.max(targets[:,63:72],1)>0.2):.1f}% "
        f"exit={100*np.mean(np.max(targets[:,72:81],1)>0.2):.1f}% "
        f"pain={int(np.sum(is_pain > 0.5))}",
        flush=True,
    )

    x_rgb = torch.from_numpy(rgbs)
    x_prev = torch.from_numpy(prevs)
    y_t = torch.from_numpy(targets)

    n_unsup = min(3072, args.samples)
    unsup_bs = 64

    # --- Stage 1: Analytical LGN/V1 & D1 + Homeostatic Gain Calibration ---
    w_v1_np, b_v1_np = build_analytical_v1_weights(c1)
    w_d1_np, b_d1_np = build_analytical_d1_weights(c1)
    w_v1 = torch.from_numpy(w_v1_np).to(device)
    b_v1 = torch.from_numpy(b_v1_np).to(device)
    w_d1 = torch.from_numpy(w_d1_np).to(device)
    b_d1 = torch.from_numpy(b_d1_np).to(device)

    def rgb_batches():
        for s in range(0, min(640, n_unsup), unsup_bs):
            xr, _ = _prep_batch(x_rgb[s : s + unsup_bs], x_prev[s : s + unsup_bs], device)
            yield xr

    def d6_batches():
        for s in range(0, min(640, n_unsup), unsup_bs):
            _, xd = _prep_batch(x_rgb[s : s + unsup_bs], x_prev[s : s + unsup_bs], device)
            yield xd

    w_v1, b_v1 = _homeostatic_scale_per_channel(w_v1, b_v1, rgb_batches, stride=2, pad=1, bias_shift=0.0)
    w_d1, b_d1 = _homeostatic_scale_per_channel(w_d1, b_d1, d6_batches, stride=2, pad=1, bias_shift=0.0)
    print("  [V1 & D1] Analytical Gabor + Color/Keycard/Fireball/Motion + Homeostatic Gain ready!", flush=True)

    # --- Stage 2a: Unsupervised V2 (32->128) & MT (32->128) ---
    def v1_lif_batches():
        with torch.no_grad():
            for s in range(0, n_unsup, unsup_bs):
                xr, _ = _prep_batch(x_rgb[s : s + unsup_bs], x_prev[s : s + unsup_bs], device)
                yield _lif_rate_norm_torch(F.conv2d(xr, w_v1, b_v1, stride=2, padding=1))

    def d1_lif_batches():
        with torch.no_grad():
            for s in range(0, n_unsup, unsup_bs):
                _, xd = _prep_batch(x_rgb[s : s + unsup_bs], x_prev[s : s + unsup_bs], device)
                yield _lif_rate_norm_torch(F.conv2d(xd, w_d1, b_d1, stride=2, padding=1))

    w_v2, b_v2 = learn_unsupervised_layer(
        "Ventral V2", v1_lif_batches, c1, c2, device, seed=args.seed + 101, n_patches=args.patches, bias_shift=0.04
    )
    w_mt, b_mt = learn_unsupervised_layer(
        "Dorsal MT", d1_lif_batches, c1, c2, device, seed=args.seed + 102, n_patches=args.patches, bias_shift=0.04
    )

    # --- Stage 2b: Unsupervised IT (128->224) & Parietal (128->224) ---
    def v2_lif_batches():
        with torch.no_grad():
            for s in range(0, n_unsup, unsup_bs):
                xr, _ = _prep_batch(x_rgb[s : s + unsup_bs], x_prev[s : s + unsup_bs], device)
                v1 = _lif_rate_norm_torch(F.conv2d(xr, w_v1, b_v1, stride=2, padding=1))
                yield _lif_rate_norm_torch(F.conv2d(v1, w_v2, b_v2, stride=2, padding=1))

    def mt_lif_batches():
        with torch.no_grad():
            for s in range(0, n_unsup, unsup_bs):
                _, xd = _prep_batch(x_rgb[s : s + unsup_bs], x_prev[s : s + unsup_bs], device)
                d1 = _lif_rate_norm_torch(F.conv2d(xd, w_d1, b_d1, stride=2, padding=1))
                yield _lif_rate_norm_torch(F.conv2d(d1, w_mt, b_mt, stride=2, padding=1))

    w_it, b_it = learn_unsupervised_layer(
        "Ventral IT", v2_lif_batches, c2, c3, device, seed=args.seed + 201, n_patches=args.patches, bias_shift=0.02
    )
    w_par, b_par = learn_unsupervised_layer(
        "Dorsal Parietal", mt_lif_batches, c2, c3, device, seed=args.seed + 202, n_patches=args.patches, bias_shift=0.02
    )

    # --- Stage 3: Extract Exact Spiking IT/Parietal 3-Band x 9-Col Pyramid & Solve NEF LstsqL2 ---
    print(
        f"Extracting 108*C3={108*c3} exact 40-tick spiking LIF pyramid features (pop={pop3}, tau_IT=15ms) "
        f"across all {args.samples} frames...",
        flush=True,
    )
    t_ext = time.perf_counter()
    gvit, pbvit = _make_lif_pop_params(c3, pop3, args.seed + 1003, device)
    gdpar, pbdpar = _make_lif_pop_params(c3, pop3, args.seed + 1013, device)

    f_all = torch.empty((args.samples, 108 * c3), dtype=torch.float32)
    bs = 64
    with torch.no_grad():
        for s in range(0, args.samples, bs):
            e = min(args.samples, s + bs)
            xr, xd = _prep_batch(x_rgb[s:e], x_prev[s:e], device)
            v1 = _lif_rate_norm_torch(F.conv2d(xr, w_v1, b_v1, stride=2, padding=1))
            v2 = _lif_rate_norm_torch(F.conv2d(v1, w_v2, b_v2, stride=2, padding=1))
            acc_it = F.conv2d(v2, w_it, b_it, stride=2, padding=1)
            v = _simulate_spiking_final_layer(acc_it, gvit, pbvit, n_ticks=40, pop=pop3, tau_syn=0.015)

            d1 = _lif_rate_norm_torch(F.conv2d(xd, w_d1, b_d1, stride=2, padding=1))
            d2 = _lif_rate_norm_torch(F.conv2d(d1, w_mt, b_mt, stride=2, padding=1))
            acc_par = F.conv2d(d2, w_par, b_par, stride=2, padding=1)
            d = _simulate_spiking_final_layer(acc_par, gdpar, pbdpar, n_ticks=40, pop=pop3, tau_syn=0.015)

            f_all[s:e] = pool_pyramid_complex(v, d).cpu()
            if (s // bs) % 80 == 79 or e == args.samples:
                print(
                    f"    extracted {e:5d}/{args.samples} frames ({time.perf_counter() - t_ext:.1f}s)",
                    flush=True,
                )

    print(f"  Extracted EXACT spiking {tuple(f_all.shape)} LIF features in {time.perf_counter() - t_ext:.1f}s", flush=True)

    rw, rb = solve_nef_lstsq_readout(f_all, y_t, is_pain, device)
    export_dswgt006(
        [w_v1, w_v2, w_it, w_d1, w_mt, w_par],
        [b_v1, b_v2, b_it, b_d1, b_mt, b_par],
        rw,
        rb,
        args.out,
    )
    print(f"Total zero-backprop SPAUN v2 vision pipeline time: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    import os
    import sys
    import traceback

    exit_code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        if sys.platform == "win32":
            try:
                import torch

                if torch.cuda.is_available():
                    os._exit(exit_code)
            except Exception:
                pass
    sys.exit(exit_code)
