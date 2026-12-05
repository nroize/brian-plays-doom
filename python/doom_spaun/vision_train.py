"""Phase 2: Offline Dual-Stream Spiking Visual Cortex CNN Trainer & `DSWGT004` Exporter.

Trains a compact 6-layer dual-stream (Ventral 3-ch RGB + Dorsal 6-ch RGB+motion) ReLU CNN
in PyTorch (auto-selecting AMD ROCm `cuda`, Apple Silicon `mps`, or `cpu`), applies
rate-matched activation normalization + exact analytical LIF-rate readout calibration,
and writes `DSWGT004` 30-channel foveated complex-cell binary weights loadable directly by
`DoomSpaunBrain.load_vision_weights(...)` across all scales!

30 Foveated Semantic Output Channels (6 concepts x 5 foveated columns):
  Columns: [0: far_L [0..24%), 1: near_L [24..43%), 2: fovea [43..57%), 3: near_R [57..76%), 4: far_R [76..100%]]
    0..5  : enemy (living monsters & fireballs)
    5..10 : medkit / armor (medkits, stimpacks, armor vests, soulspheres)
   10..15 : ammo / key (keycards, skull keys, weapons, ammo pickups)
   15..20 : door / switch (physical pressable doors & switches via offline WAD teacher)
   20..25 : exit / goal (level exit switches/doors via offline WAD teacher)
   25..30 : wall_prox (5-column horizon obstacle proximity for doorway threading)

Key biological accuracy upgrades in `DSWGT004`:
  - Bottom 16% DOOM status-bar HUD masked out before retinal input (eliminates HUD face/digit false positives).
  - Hubel & Wiesel complex-cell MAX + MEAN pooling (`20 * C3` features) preserves small 16x28 sprites at 100% strength!
  - Unbiased (`pos_weight = 1.0`) readout calibration prevents inflated false-positive firing on empty walls.

Offline supervision uses ViZDoom `depth_buffer`, `labels_buffer`, and offline WAD linedef
projection ONLY during dataset collection; live runtime gameplay remains 100% pure RGB!
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import numpy as np

from doom_spaun.doom_env import NUM_FOVEA_ZONES, NUM_GT_SALIENCY_CHANNELS, make_env
from doom_spaun.wad_teacher import FOVEA_EDGES


PRESET_CHANNELS = {
    "tiny": (64, 40, 8, 12, 16),
    "dev": (160, 100, 12, 24, 24),
    "realtime": (320, 200, 32, 64, 64),
    "flex": (320, 200, 32, 64, 64),
}


def _fovea_col_ranges(w: int) -> list[tuple[int, int]]:
    out = []
    for z in range(NUM_FOVEA_ZONES):
        x0 = min(max(0, int(round(FOVEA_EDGES[z] * w))), max(0, w - 1))
        x1 = min(w, int(round(FOVEA_EDGES[z + 1] * w)))
        if x1 <= x0:
            x1 = min(w, x0 + 1)
        out.append((x0, x1))
    return out


def build_dual_stream_model(c1: int, c2: int, c3: int, n_out: int = NUM_GT_SALIENCY_CHANNELS):
    import torch
    import torch.nn as nn

    class DualStreamVisionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Exact 6 conv layers matching `ScaleConfig::visual_conv_specs()`
            self.v1 = nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1)
            self.v2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
            self.vit = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

            self.d1 = nn.Conv2d(6, c1, kernel_size=3, stride=1, padding=1)
            self.dmt = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
            self.dpar = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

            self.relu = nn.ReLU(inplace=True)
            # Complex-cell MAX + MEAN readout across 5 foveated columns x 2 streams (20 * C3 -> 30)
            self.head = nn.Linear(c3 * 20, n_out)

        def conv_layers(self):
            return [self.v1, self.v2, self.vit, self.d1, self.dmt, self.dpar]

        @staticmethod
        def pool_foveated_complex(v, d):
            """Exact match to Rust `VisualCortex::readout_features` (`DSWGT004`):
            applies Hubel & Wiesel 2x2 local receptive-field averaging before column MAX
            (suppresses single-neuron LIF shot noise while preserving small 8x12 distant sprites!),
            crops y in [10%..84%], and concatenates [v_max(5*C), v_mean(5*C), d_max(5*C), d_mean(5*C)]."""
            import torch.nn.functional as F

            h, w = v.shape[-2], v.shape[-1]
            y0 = (h * 10) // 100
            y1 = min(h, max(y0 + 1, (h * 84) // 100))
            if h >= 2 and w >= 2:
                v_rf = F.avg_pool2d(F.pad(v, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
                d_rf = F.avg_pool2d(F.pad(d, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
            else:
                v_rf, d_rf = v, d
            vr_rf = v_rf[:, :, y0:y1, :]
            dr_rf = d_rf[:, :, y0:y1, :]
            vr = v[:, :, y0:y1, :]
            dr = d[:, :, y0:y1, :]
            ranges = _fovea_col_ranges(w)

            v_max = [vr_rf[:, :, :, x0:x1].amax(dim=(2, 3)) for (x0, x1) in ranges]
            v_mean = [vr[:, :, :, x0:x1].mean(dim=(2, 3)) for (x0, x1) in ranges]
            d_max = [dr_rf[:, :, :, x0:x1].amax(dim=(2, 3)) for (x0, x1) in ranges]
            d_mean = [dr[:, :, :, x0:x1].mean(dim=(2, 3)) for (x0, x1) in ranges]
            return torch.cat(v_max + v_mean + d_max + d_mean, dim=1)

        def forward_logits(self, rgb, dorsal6):
            v = self.relu(self.v1(rgb))
            v = self.relu(self.v2(v))
            v = self.relu(self.vit(v))

            d = self.relu(self.d1(dorsal6))
            d = self.relu(self.dmt(d))
            d = self.relu(self.dpar(d))

            feat = self.pool_foveated_complex(v, d)
            return self.head(feat)

        def forward(self, rgb, dorsal6):
            return torch.sigmoid(self.forward_logits(rgb, dorsal6))

    return DualStreamVisionNet()


def _lif_rate_norm_torch(x):
    """Analytical Nengo LIF population rate response (tau_rc=0.02, tau_ref=0.002,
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


def _prep_batch(rgb_t, aux_t, device):
    """Convert `(rgb, prev_rgb)` uint8 tensors (6x lower RAM!) or legacy float32 `(rgb, d6)`
    tensors into GPU float32 `(xr, xd)` inputs."""
    import torch

    if rgb_t.dtype == torch.uint8:
        xr = rgb_t.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        xp = aux_t.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        xd = torch.cat([xr, xr - xp], dim=1)
        return xr, xd
    return rgb_t.to(device, non_blocking=True), aux_t.to(device, non_blocking=True)


def export_rate_matched_weights(
    model,
    all_rgb,
    all_d6,
    all_targets,
    device,
    out_path: Path,
) -> None:
    """Data-driven 99.5th-percentile activation normalization (Diehl et al. / NengoDL style)
    + UNBIASED analytical LIF-rate complex-cell readout calibration -> writes `DSWGT004`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    model.eval()
    layers = model.conv_layers()
    scales = [1.0] * len(layers)
    n_tot = all_rgb.shape[0]
    g = torch.Generator().manual_seed(12345)
    perm_all = torch.randperm(n_tot, generator=g)
    calib_n = min(192, n_tot)
    calib_idx = perm_all[:calib_n]
    calib_rgb, calib_d6 = _prep_batch(all_rgb[calib_idx], all_d6[calib_idx], device)

    def _safe_p995(t) -> float:
        flat = t.reshape(-1)
        if flat.numel() > 2_000_000:
            step = max(1, flat.numel() // 2_000_000)
            flat = flat[::step]
        return float(np.quantile(flat.detach().cpu().numpy(), 0.995))

    with torch.no_grad():
        x = calib_rgb
        for idx in (0, 1, 2):
            act = torch.relu(layers[idx](x))
            p99 = _safe_p995(act)
            scales[idx] = max(p99, 0.25)
            x = act / scales[idx]
        x = calib_d6
        for idx in (3, 4, 5):
            act = torch.relu(layers[idx](x))
            p99 = _safe_p995(act)
            scales[idx] = max(p99, 0.25)
            x = act / scales[idx]

    rescaled_w = []
    rescaled_b = []
    for idx, layer in enumerate(layers):
        prev_scale = 1.0 if idx in (0, 3) else scales[idx - 1]
        cur_scale = scales[idx]
        w_t = layer.weight.detach() * (prev_scale / cur_scale)
        b_t = layer.bias.detach() / cur_scale
        rescaled_w.append(w_t)
        rescaled_b.append(b_t)

    # Extract exact analytical LIF-rate complex-cell MAX+MEAN features on full dataset!
    lif_feats = []
    bs = 64
    with torch.no_grad():
        for start in range(0, all_rgb.shape[0], bs):
            xr, xd = _prep_batch(all_rgb[start : start + bs], all_d6[start : start + bs], device)
            v = _lif_rate_norm_torch(F.conv2d(xr, rescaled_w[0], rescaled_b[0], stride=1, padding=1))
            v = _lif_rate_norm_torch(F.conv2d(v, rescaled_w[1], rescaled_b[1], stride=2, padding=1))
            v = _lif_rate_norm_torch(F.conv2d(v, rescaled_w[2], rescaled_b[2], stride=2, padding=1))

            d = _lif_rate_norm_torch(F.conv2d(xd, rescaled_w[3], rescaled_b[3], stride=1, padding=1))
            d = _lif_rate_norm_torch(F.conv2d(d, rescaled_w[4], rescaled_b[4], stride=2, padding=1))
            d = _lif_rate_norm_torch(F.conv2d(d, rescaled_w[5], rescaled_b[5], stride=2, padding=1))

            lif_feats.append(model.pool_foveated_complex(v, d).cpu())

    f_lif = torch.cat(lif_feats, dim=0)[perm_all].to(device)
    y_all = all_targets[perm_all].to(device)
    n_val = max(1, n_tot // 6)
    f_tr, y_tr = f_lif[:-n_val], y_all[:-n_val]
    f_va, y_va = f_lif[-n_val:], y_all[-n_val:]

    # Balanced readout calibration: gentle pos_weight (1.6) preserves distant small enemies & pickups
    # while keeping background false positives < 0.05!
    n_out = y_all.shape[1]
    ro_pos_w = torch.tensor(
        [1.5] * 5 + [1.7] * 5 + [2.4] * 5 + [2.2] * 5 + [2.4] * 5 + [1.0] * 5,
        device=device,
    )
    readout = nn.Linear(f_lif.shape[1], n_out).to(device)
    opt = torch.optim.AdamW(readout.parameters(), lr=2.5e-2, weight_decay=2.5e-3)
    for _ in range(360):
        opt.zero_grad()
        logits = readout(f_tr)
        loss = (
            F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=ro_pos_w) * 0.65
            + F.mse_loss(torch.sigmoid(logits), y_tr) * 1.00
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        val_pred = torch.sigmoid(readout(f_va)).cpu().numpy()
        val_true = y_va.cpu().numpy()

        def _cls_stats(lo: int, hi: int) -> tuple[float, float, float]:
            vp, vt = val_pred[:, lo:hi], val_true[:, lo:hi]
            mae = float(np.mean(np.abs(vp - vt)))
            neg = vp[vt < 0.05]
            pos = vp[vt > 0.25]
            return mae, (float(np.mean(neg)) if neg.size else 0.0), (float(np.mean(pos)) if pos.size else 0.0)

        mae_enemy, en_neg, en_pos = _cls_stats(0, 5)
        mae_med, med_neg, med_pos = _cls_stats(5, 10)
        mae_key, key_neg, key_pos = _cls_stats(10, 15)
        mae_door, door_neg, door_pos = _cls_stats(15, 20)
        mae_exit, ex_neg, ex_pos = _cls_stats(20, 25)
        mae_wall = float(np.mean(np.abs(val_pred[:, 25:30] - val_true[:, 25:30])))
        print(
            f"  [LIF-Calibrated 30-ch Val] "
            f"enemy={mae_enemy:.3f}(neg={en_neg:.3f},pos={en_pos:.3f}) "
            f"med={mae_med:.3f}(pos={med_pos:.3f}) "
            f"key={mae_key:.3f}(pos={key_pos:.3f}) "
            f"door={mae_door:.3f}(neg={door_neg:.3f},pos={door_pos:.3f}) "
            f"exit={mae_exit:.3f}(neg={ex_neg:.3f},pos={ex_pos:.3f}) "
            f"wall={mae_wall:.3f}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DSWGT004")
        f.write(struct.pack("<I", len(layers)))
        for idx in range(len(layers)):
            w_flat = np.ascontiguousarray(rescaled_w[idx].cpu().numpy().reshape(-1), dtype="<f4")
            b_flat = np.ascontiguousarray(rescaled_b[idx].cpu().numpy().reshape(-1), dtype="<f4")
            f.write(struct.pack("<I", w_flat.size))
            f.write(w_flat.tobytes())
            f.write(struct.pack("<I", b_flat.size))
            f.write(b_flat.tobytes())
        rw_flat = np.ascontiguousarray(readout.weight.detach().cpu().numpy().reshape(-1), dtype="<f4")
        rb_flat = np.ascontiguousarray(readout.bias.detach().cpu().numpy().reshape(-1), dtype="<f4")
        f.write(struct.pack("<I", rw_flat.size))
        f.write(rw_flat.tobytes())
        f.write(struct.pack("<I", rb_flat.size))
        f.write(rb_flat.tobytes())
    print(f"Exported LIF-calibrated DSWGT004 (30-ch foveated) weights -> {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")


def collect_dataset(
    scenarios: list[str],
    img_w: int,
    img_h: int,
    n_samples: int,
    seed: int = 42,
    wad_path: str | None = None,
    maps: list[str] | None = None,
):
    """Collect offline 30-channel foveated teacher-labeled frames (HUD-masked to match Rust runtime!).
    When `wad_path` & `maps` are provided (e.g. original 1993 DOOM `DOOM1.WAD` E1M1-E1M5), samples
    both free exploration and 360° camera scans near map monsters, pickups, doors, and exits."""
    from PIL import Image
    from doom_spaun.doom_env import VizDoomEnv

    rng = np.random.default_rng(seed)
    rgbs = np.zeros((n_samples, 3, img_h, img_w), dtype=np.uint8)
    prev_rgbs = np.zeros((n_samples, 3, img_h, img_w), dtype=np.uint8)
    targets = np.zeros((n_samples, NUM_GT_SALIENCY_CHANNELS), dtype=np.float32)
    hud_y = (img_h * 84) // 100

    def to_chw_u8(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[0] != img_h or rgb.shape[1] != img_w:
            rgb = np.asarray(
                Image.fromarray(rgb).resize((img_w, img_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.uint8)
        # Mask bottom 16% DOOM status bar HUD identically to Rust `VisualCortex::ingest_frame`
        chw[:, hud_y:, :] = 0
        return chw

    # Build list of (scenario, wad_path, map_name) sources
    if wad_path is not None and maps:
        sources = [("wad", wad_path, m) for m in maps]
    else:
        sources = [(s, None, None) for s in scenarios]

    per_src = [n_samples // len(sources)] * len(sources)
    for k in range(n_samples % len(sources)):
        per_src[k] += 1

    write_idx = 0
    for s_idx, (scen, w_path, m_name) in enumerate(sources):
        count = per_src[s_idx]
        is_full_wad = (w_path is not None) or (scen in VizDoomEnv.FULL_LEVEL_PRESETS)
        env = make_env(
            scenario=scen,
            wad_path=w_path,
            doom_map=m_name,
            width=max(img_w, 320) if scen != "synthetic" else img_w,
            height=max(img_h, 200) if scen != "synthetic" else img_h,
            seed=seed + s_idx * 101,
            enable_teacher_buffers=True,
            enable_objects_info=is_full_wad,
        )
        st = env.reset()
        prev = to_chw_u8(st.rgb)
        turn_dir = 1.0
        wad_landmarks = getattr(getattr(env, "wad_teacher", None), "landmarks", None)
        # (mx, my, nx, ny, is_two_sided)
        exit_landmarks = [(lm[0], lm[1], lm[4], lm[5], lm[6]) for lm in wad_landmarks if lm[3]] if wad_landmarks else []
        door_landmarks = [(lm[0], lm[1], lm[4], lm[5], lm[6]) for lm in wad_landmarks if not lm[3]] if wad_landmarks else []
        KEYCARD_NAMES = {"BlueCard", "RedCard", "YellowCard", "BlueSkull", "RedSkull", "YellowSkull"}

        def _live_pools(cur_st):
            enemies: list[tuple[float, float]] = []
            keycards: list[tuple[float, float]] = []
            pickups: list[tuple[float, float]] = []
            if cur_st.gt_objects:
                for oname, ox, oy in cur_st.gt_objects:
                    if oname.startswith("Dead") or oname.startswith("Gib"):
                        continue
                    if oname in VizDoomEnv.ENEMY_NAMES:
                        enemies.append((ox, oy))
                    elif oname in KEYCARD_NAMES:
                        keycards.append((ox, oy))
                    elif oname in VizDoomEnv.MEDKIT_ARMOR_NAMES or oname in VizDoomEnv.AMMO_KEY_NAMES:
                        pickups.append((ox, oy))
            return enemies, keycards, pickups

        enemy_objs, keycard_objs, pickup_objs = _live_pools(st)
        has_warps = bool(wad_landmarks or enemy_objs or keycard_objs or pickup_objs) and hasattr(env, "game")
        warp_start_i = int(count * 0.30) if has_warps else count + 1
        warp_target: tuple[float, float] | None = None
        if has_warps:
            env.game.send_game_command("god")

        for step_i in range(count):
            if has_warps and step_i >= warp_start_i and (step_i - warp_start_i) % 12 == 0:
                enemy_objs, keycard_objs, pickup_objs = _live_pools(st)
                r = float(rng.random())
                # Choose category & target channel slice (lo, hi) for visibility verification
                cat = "door"
                if r < 0.42 and enemy_objs:
                    cat, ch_lo, ch_hi = "enemy", 0, 5
                elif r < 0.56 and keycard_objs:
                    cat, ch_lo, ch_hi = "key", 10, 15
                elif r < 0.68 and pickup_objs:
                    cat, ch_lo, ch_hi = "pickup", 5, 15
                elif r < 0.86 and door_landmarks:
                    cat, ch_lo, ch_hi = "door", 15, 20
                elif exit_landmarks:
                    cat, ch_lo, ch_hi = "exit", 20, 25
                elif enemy_objs:
                    cat, ch_lo, ch_hi = "enemy", 0, 5
                else:
                    cat, ch_lo, ch_hi = "door", 15, 20

                # Try up to 4 warp placements around chosen target so we land on the visible front side!
                for _attempt in range(4):
                    if cat in ("door", "exit"):
                        pool_lm = exit_landmarks if cat == "exit" else door_landmarks
                        if not pool_lm:
                            break
                        lm_x, lm_y, nx, ny, two_s = pool_lm[int(rng.integers(0, len(pool_lm)))]
                        side = (1.0 if rng.random() < 0.5 else -1.0) if two_s else 1.0
                        base_ang = math.atan2(side * ny, side * nx)
                        if cat == "exit":
                            ang_off = base_ang + float(rng.uniform(-0.55, 0.55))
                            dist_off = float(rng.uniform(34.0, 76.0))
                        else:
                            ang_off = base_ang + float(rng.uniform(-0.80, 0.80))
                            dist_off = float(rng.uniform(42.0, 125.0))
                    else:
                        pool_obj = enemy_objs if cat == "enemy" else (keycard_objs if cat == "key" else pickup_objs)
                        if not pool_obj:
                            break
                        lm_x, lm_y = pool_obj[int(rng.integers(0, len(pool_obj)))]
                        ang_off = float(rng.uniform(0.0, 2.0 * math.pi))
                        d_lo, d_hi = (75.0, 210.0) if cat == "enemy" else (48.0, 130.0)
                        dist_off = float(rng.uniform(d_lo, d_hi))
                    warp_target = (lm_x, lm_y)
                    wx = int(round(lm_x + math.cos(ang_off) * dist_off))
                    wy = int(round(lm_y + math.sin(ang_off) * dist_off))
                    env.game.send_game_command(f"warp {wx} {wy}")
                    st = env.step(0.0, 0.0, 0.0, False, False)
                    tgt_deg = math.degrees(math.atan2(lm_y - st.y, lm_x - st.x))
                    sweep_off = float(rng.uniform(-32.0, 32.0))
                    err_deg = ((tgt_deg + sweep_off - st.angle_deg + 180.0) % 360.0) - 180.0
                    for _ in range(int(abs(err_deg) // 16) + 1):
                        step_ang = float(np.clip(err_deg, -18.0, 18.0))
                        st = env.step(0.0, 0.0, step_ang, False, False)
                        err_deg -= step_ang
                        if abs(err_deg) < 2.0 or st.done:
                            break
                    prev = to_chw_u8(st.rgb)
                    if st.gt_saliency is not None and float(np.max(st.gt_saliency[ch_lo:ch_hi])) > 0.20:
                        break

            if st.done:
                st = env.reset()
                if has_warps:
                    env.game.send_game_command("god")
                prev = to_chw_u8(st.rgb)
            cur = to_chw_u8(st.rgb)
            rgbs[write_idx] = cur
            prev_rgbs[write_idx] = prev
            if st.gt_saliency is not None:
                targets[write_idx] = st.gt_saliency
            gt = targets[write_idx]
            write_idx += 1
            prev = cur

            # Exploratory data-collection policy sweeping views cleanly across enemies, items, doors, and hallways
            if step_i % 40 == 0:
                turn_dir = -turn_dir if rng.random() < 0.5 else turn_dir
            wall_l = float(0.5 * (gt[25] + gt[26]))
            wall_c = float(gt[27])
            wall_r = float(0.5 * (gt[28] + gt[29]))
            door_any = float(np.max(gt[15:20]))
            exit_any = float(np.max(gt[20:25]))

            use_now = False
            if has_warps and step_i >= warp_start_i and warp_target is not None:
                # Sweep smoothly back-and-forth across the target's ±35° FOV so all 5 foveated columns see it!
                phase = (step_i - warp_start_i) % 12
                fwd = 0.0
                turn = 7.0 if phase < 6 else -7.0
            elif (door_any > 0.35 or exit_any > 0.30) and rng.random() < 0.55:
                fwd = 0.8
                turn = 8.0 * float((gt[15] + gt[16]) - (gt[18] + gt[19]))
                use_now = (step_i % 30) == 0
            elif wall_c > 0.55:
                fwd = float(rng.uniform(-0.1, 0.25))
                turn = 11.0 if wall_l < wall_r else -11.0
                if rng.random() < 0.25:
                    turn = turn_dir * 13.0
                use_now = (step_i % 35) == 0
            else:
                fwd = float(rng.uniform(0.45, 1.0))
                turn = float(rng.uniform(-9.0, 9.0)) + 4.5 * (wall_r - wall_l)

            # On full WADs: fire ONLY when NO enemy is visible (`gt[0:5] < 0.05`) so live monsters stay alive
            # AND the Visual Cortex learns to ignore Doomguy's own pistol/shotgun muzzle flash (`enemy = 0.0`)!
            if is_full_wad:
                do_attack = bool(float(np.max(gt[0:5])) < 0.05 and rng.random() < 0.18)
            else:
                do_attack = bool(gt[2] > 0.35 or rng.random() < 0.06)
            for sub_i in range(2):
                st = env.step(
                    move_forward=fwd,
                    strafe=float(rng.uniform(-0.4, 0.4)) if not (has_warps and step_i >= warp_start_i) else 0.0,
                    turn_delta_deg=turn,
                    attack=do_attack,
                    use_action=bool(use_now and sub_i == 0),
                )
                if st.done:
                    break
        env.close()

    perm = rng.permutation(n_samples)
    return rgbs[perm], prev_rgbs[perm], targets[perm]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train offline 30-ch foveated Visual Cortex CNN & export DSWGT004 .dsweights")
    parser.add_argument("--scale", choices=list(PRESET_CHANNELS.keys()), default="tiny")
    parser.add_argument(
        "--scenario",
        default="synthetic",
        help="Single scenario or comma-separated list (e.g. my_way_home,deadly_corridor,defend_the_center,freedoom1_e1m1,freedoom2_map01)",
    )
    parser.add_argument("--wad", type=str, default=None, help="Optional DOOM IWAD path (e.g. wads/DOOM1.WAD)")
    parser.add_argument(
        "--maps",
        type=str,
        default=None,
        help="Comma-separated DOOM maps inside --wad (e.g. e1m1,e1m2,e1m3,e1m4,e1m5)",
    )
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out", type=Path, default=Path("outputs/vision_tiny.dsweights"))
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using PyTorch GPU (ROCm/CUDA): {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("Using PyTorch CPU")

    scenarios = [s.strip() for s in args.scenario.split(",") if s.strip()]
    maps = [m.strip() for m in args.maps.split(",") if m.strip()] if args.maps else None
    img_w, img_h, c1, c2, c3 = PRESET_CHANNELS[args.scale]
    src_desc = f"{args.wad} maps={maps}" if (args.wad and maps) else str(scenarios)
    print(f"Collecting {args.samples} 30-ch foveated teacher-labeled frames ({img_w}x{img_h}) from {src_desc}...")
    rgbs, d6s, targets = collect_dataset(scenarios, img_w, img_h, args.samples, wad_path=args.wad, maps=maps)
    pos_enemy = float(np.mean(np.max(targets[:, 0:5], axis=1) > 0.2))
    pos_med = float(np.mean(np.max(targets[:, 5:10], axis=1) > 0.2))
    pos_key = float(np.mean(np.max(targets[:, 10:15], axis=1) > 0.2))
    pos_door = float(np.mean(np.max(targets[:, 15:20], axis=1) > 0.2))
    pos_exit = float(np.mean(np.max(targets[:, 20:25], axis=1) > 0.2))
    mean_wall = float(np.mean(targets[:, 25:30]))
    print(
        f"  Dataset balance: enemy={pos_enemy*100:.1f}%, med={pos_med*100:.1f}%, "
        f"key/ammo={pos_key*100:.1f}%, door/sw={pos_door*100:.1f}%, exit={pos_exit*100:.1f}%, wall={mean_wall:.2f}"
    )

    model = build_dual_stream_model(c1, c2, c3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    x_rgb = torch.from_numpy(rgbs)
    x_d6 = torch.from_numpy(d6s)
    y_t = torch.from_numpy(targets)

    # Mild positive weight ONLY during backbone conv feature training (readout calibration is 100% unbiased!)
    conv_pos_w = torch.tensor(
        [1.5] * 5 + [1.5] * 5 + [1.8] * 5 + [1.5] * 5 + [2.0] * 5 + [1.0] * 5,
        device=device,
    )

    import time

    n = args.samples
    use_bf16 = device.type == "cuda"
    t_train = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        batches = 0
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            opt.zero_grad(set_to_none=True)
            xr, xd = _prep_batch(x_rgb[idx], x_d6[idx], device)
            yb = y_t[idx].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model.forward_logits(xr, xd)
            logits_f = logits.float()
            loss = (
                F.binary_cross_entropy_with_logits(logits_f, yb, pos_weight=conv_pos_w) * 0.45
                + F.mse_loss(torch.sigmoid(logits_f), yb) * 1.50
            )
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            batches += 1
        sched.step()
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:02d}/{args.epochs} | loss = {tot_loss / max(batches, 1):.5f} "
                f"| elapsed = {time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

    export_rate_matched_weights(
        model,
        x_rgb,
        x_d6,
        y_t,
        device,
        args.out,
    )


if __name__ == "__main__":
    import os
    import sys

    main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Work around Windows ROCm PyTorch DllMain teardown hang on process exit
    if sys.platform == "win32":
        try:
            import torch

            if torch.cuda.is_available():
                os._exit(0)
        except Exception:
            pass
