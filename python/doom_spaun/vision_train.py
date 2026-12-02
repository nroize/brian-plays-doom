"""Phase 2: Offline Dual-Stream Spiking Visual Cortex CNN Trainer & `DSWGT003` Exporter.

Trains a compact 6-layer dual-stream (Ventral 3-ch RGB + Dorsal 6-ch RGB+motion) ReLU CNN
in PyTorch (auto-selecting AMD ROCm `cuda`, Apple Silicon `mps`, or `cpu`), applies
rate-matched activation normalization + exact analytical LIF-rate readout calibration,
and writes `DSWGT003` 18-channel binary weights loadable directly by
`DoomSpaunBrain.load_vision_weights(...)` across all scales!

18 Semantic Output Channels (6 concepts x 3 horizontal zones L/C/R):
  0..3  : enemy (living monsters / fireballs)
  3..6  : medkit / armor (medkits, stimpacks, armor vests, soulspheres)
  6..9  : ammo / key (keycards, skull keys, weapons, ammo pickups)
  9..12 : door / switch (doors, locked doors, lifts, switches via offline WAD teacher)
 12..15 : exit / goal (level exit switches/doors via offline WAD teacher)
 15..18 : wall_prox (obstacle proximity from depth buffer)

Offline supervision uses ViZDoom `depth_buffer`, `labels_buffer`, and offline WAD linedef
projection ONLY during dataset collection; live runtime gameplay remains 100% pure RGB!
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import numpy as np

from doom_spaun.doom_env import NUM_GT_SALIENCY_CHANNELS, make_env


PRESET_CHANNELS = {
    "tiny": (64, 40, 8, 12, 16),
    "dev": (160, 100, 12, 24, 24),
    "realtime": (320, 200, 32, 64, 64),
    "flex": (320, 200, 32, 64, 64),
}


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
            # Linear readout head from pooled L/C/R Ventral IT + Dorsal Parietal (exported in DSWGT003!)
            self.head = nn.Linear(c3 * 6, n_out)

        def conv_layers(self):
            return [self.v1, self.v2, self.vit, self.d1, self.dmt, self.dpar]

        @staticmethod
        def pool_zones(v, d):
            w = v.shape[-1]
            t1 = max(1, w // 3)
            t2 = min(w, max(t1, (2 * w) // 3))
            v_zones = [
                v[:, :, :, :t1].mean(dim=(2, 3)),
                v[:, :, :, t1:t2].mean(dim=(2, 3)),
                v[:, :, :, t2:].mean(dim=(2, 3)),
            ]
            d_zones = [
                d[:, :, :, :t1].mean(dim=(2, 3)),
                d[:, :, :, t1:t2].mean(dim=(2, 3)),
                d[:, :, :, t2:].mean(dim=(2, 3)),
            ]
            return torch.cat(v_zones + d_zones, dim=1)

        def forward_logits(self, rgb, dorsal6):
            v = self.relu(self.v1(rgb))
            v = self.relu(self.v2(v))
            v = self.relu(self.vit(v))

            d = self.relu(self.d1(dorsal6))
            d = self.relu(self.dmt(d))
            d = self.relu(self.dpar(d))

            feat = self.pool_zones(v, d)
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


def _channel_pos_weights(device):
    import torch

    # Upweight rarer high-value semantic concepts (keys, doors/switches, exits) so recall is sharp
    return torch.tensor(
        [
            2.0, 2.0, 2.0,  # enemy
            2.5, 2.5, 2.5,  # medkit/armor
            3.0, 3.0, 3.0,  # ammo/key
            2.5, 2.5, 2.5,  # door/switch
            3.5, 3.5, 3.5,  # exit/goal
            1.0, 1.0, 1.0,  # wall_prox
        ],
        device=device,
    )


def export_rate_matched_weights(
    model,
    all_rgb,
    all_d6,
    all_targets,
    device,
    out_path: Path,
) -> None:
    """Data-driven 99.5th-percentile activation normalization (Diehl et al. / NengoDL style)
    + analytical LIF-rate readout head calibration -> writes `DSWGT003` binary weights."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    model.eval()
    layers = model.conv_layers()
    scales = [1.0] * len(layers)
    calib_n = min(128, all_rgb.shape[0])
    calib_rgb = all_rgb[:calib_n].to(device)
    calib_d6 = all_d6[:calib_n].to(device)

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

    # Rescale conv weights & biases into [0, ~1.0] LIF operating range
    rescaled_w = []
    rescaled_b = []
    for idx, layer in enumerate(layers):
        prev_scale = 1.0 if idx in (0, 3) else scales[idx - 1]
        cur_scale = scales[idx]
        w_t = layer.weight.detach() * (prev_scale / cur_scale)
        b_t = layer.bias.detach() / cur_scale
        rescaled_w.append(w_t)
        rescaled_b.append(b_t)

    # Extract exact analytical LIF-rate pooled features on the full dataset to calibrate readout head!
    lif_feats = []
    bs = 64
    with torch.no_grad():
        for start in range(0, all_rgb.shape[0], bs):
            xr = all_rgb[start : start + bs].to(device)
            xd = all_d6[start : start + bs].to(device)
            v = _lif_rate_norm_torch(F.conv2d(xr, rescaled_w[0], rescaled_b[0], stride=1, padding=1))
            v = _lif_rate_norm_torch(F.conv2d(v, rescaled_w[1], rescaled_b[1], stride=2, padding=1))
            v = _lif_rate_norm_torch(F.conv2d(v, rescaled_w[2], rescaled_b[2], stride=2, padding=1))

            d = _lif_rate_norm_torch(F.conv2d(xd, rescaled_w[3], rescaled_b[3], stride=1, padding=1))
            d = _lif_rate_norm_torch(F.conv2d(d, rescaled_w[4], rescaled_b[4], stride=2, padding=1))
            d = _lif_rate_norm_torch(F.conv2d(d, rescaled_w[5], rescaled_b[5], stride=2, padding=1))

            lif_feats.append(model.pool_zones(v, d).cpu())

    f_lif = torch.cat(lif_feats, dim=0).to(device)
    y_all = all_targets.to(device)
    n_tot = f_lif.shape[0]
    n_val = max(1, n_tot // 6)
    f_tr, y_tr = f_lif[:-n_val], y_all[:-n_val]
    f_va, y_va = f_lif[-n_val:], y_all[-n_val:]

    # Fit calibrated linear readout head directly on LIF firing-rate features
    n_out = y_all.shape[1]
    readout = nn.Linear(f_lif.shape[1], n_out).to(device)
    opt = torch.optim.AdamW(readout.parameters(), lr=3e-2, weight_decay=2e-3)
    pos_w = _channel_pos_weights(device)
    for _ in range(260):
        opt.zero_grad()
        logits = readout(f_tr)
        loss = (
            F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pos_w) * 0.45
            + F.mse_loss(torch.sigmoid(logits), y_tr) * 1.5
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        val_pred = torch.sigmoid(readout(f_va)).cpu().numpy()
        val_true = y_va.cpu().numpy()
        mae_enemy = float(np.mean(np.abs(val_pred[:, 0:3] - val_true[:, 0:3])))
        mae_med = float(np.mean(np.abs(val_pred[:, 3:6] - val_true[:, 3:6])))
        mae_key = float(np.mean(np.abs(val_pred[:, 6:9] - val_true[:, 6:9])))
        mae_door = float(np.mean(np.abs(val_pred[:, 9:12] - val_true[:, 9:12])))
        mae_exit = float(np.mean(np.abs(val_pred[:, 12:15] - val_true[:, 12:15])))
        mae_wall = float(np.mean(np.abs(val_pred[:, 15:18] - val_true[:, 15:18])))
        print(
            f"  [LIF-Calibrated 18-ch Val MAE] enemy={mae_enemy:.3f}, med={mae_med:.3f}, "
            f"key={mae_key:.3f}, door={mae_door:.3f}, exit={mae_exit:.3f}, wall={mae_wall:.3f}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DSWGT003")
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
    print(f"Exported LIF-calibrated DSWGT003 (18-ch) weights -> {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")


def collect_dataset(scenarios: list[str], img_w: int, img_h: int, n_samples: int, seed: int = 42):
    """Collect offline 18-channel teacher-labeled frames from one or more scenarios / full levels.
    Uses ViZDoom depth/labels & offline WAD linedef teacher ONLY here; live evaluation is 100% RGB!"""
    from PIL import Image

    rng = np.random.default_rng(seed)
    rgbs = np.zeros((n_samples, 3, img_h, img_w), dtype=np.float32)
    d6s = np.zeros((n_samples, 6, img_h, img_w), dtype=np.float32)
    targets = np.zeros((n_samples, NUM_GT_SALIENCY_CHANNELS), dtype=np.float32)

    def to_chw(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[0] != img_h or rgb.shape[1] != img_w:
            rgb = np.asarray(
                Image.fromarray(rgb).resize((img_w, img_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0

    per_scen = [n_samples // len(scenarios)] * len(scenarios)
    for k in range(n_samples % len(scenarios)):
        per_scen[k] += 1

    write_idx = 0
    for s_idx, scen in enumerate(scenarios):
        count = per_scen[s_idx]
        env = make_env(
            scenario=scen,
            width=max(img_w, 320) if scen != "synthetic" else img_w,
            height=max(img_h, 200) if scen != "synthetic" else img_h,
            seed=seed + s_idx * 101,
            enable_teacher_buffers=True,
        )
        st = env.reset()
        prev = to_chw(st.rgb)
        turn_dir = 1.0
        # For full DOOM WAD levels during OFFLINE supervision ONLY, reserve 25% of frames to
        # sample viewpoints around real WAD doors, switches, and the exit switch (godmode + warp)
        # so the Visual Cortex sees diverse doors/exits that random walking from spawn rarely reaches.
        wad_landmarks = getattr(getattr(env, "wad_teacher", None), "landmarks", None)
        exit_landmarks = [lm for lm in wad_landmarks if lm[3]] if wad_landmarks else []
        door_landmarks = [lm for lm in wad_landmarks if not lm[3]] if wad_landmarks else []
        warp_start_i = int(count * 0.72) if wad_landmarks else count + 1
        if wad_landmarks and hasattr(env, "game"):
            env.game.send_game_command("iddqd")

        for step_i in range(count):
            if wad_landmarks and step_i >= warp_start_i and (step_i - warp_start_i) % 18 == 0:
                use_exit = bool(exit_landmarks) and (
                    (step_i - warp_start_i) % 36 == 0 or not door_landmarks
                )
                pool = exit_landmarks if use_exit else door_landmarks
                if pool:
                    lm_x, lm_y, _, _ = pool[int(rng.integers(0, len(pool)))]
                    ang_off = float(rng.uniform(0.0, 2.0 * math.pi))
                    dist_off = float(rng.uniform(56.0, 120.0))
                    wx = int(round(lm_x + math.cos(ang_off) * dist_off))
                    wy = int(round(lm_y + math.sin(ang_off) * dist_off))
                    env.game.send_game_command(f"warp {wx} {wy}")
                    st = env.step(0.0, 0.0, 0.0, False, False)
                    prev = to_chw(st.rgb)

            if st.done:
                st = env.reset()
                if wad_landmarks and hasattr(env, "game"):
                    env.game.send_game_command("iddqd")
                prev = to_chw(st.rgb)
            cur = to_chw(st.rgb)
            rgbs[write_idx] = cur
            d6s[write_idx, :3] = cur
            d6s[write_idx, 3:] = cur - prev
            if st.gt_saliency is not None:
                targets[write_idx] = st.gt_saliency
            else:
                r, g, b = cur[0], cur[1], cur[2]
                for z in range(3):
                    c0, c1 = (z * img_w) // 3, ((z + 1) * img_w) // 3
                    rz, gz, bz = r[:, c0:c1], g[:, c0:c1], b[:, c0:c1]
                    targets[write_idx, z] = np.clip(np.mean(np.maximum(rz - 0.5 * (gz + bz) - 0.18, 0.0)) * 8.0, 0.0, 1.0)
                    targets[write_idx, 3 + z] = np.clip(np.mean(np.maximum(gz - 0.5 * (rz + bz) - 0.12, 0.0)) * 8.0, 0.0, 1.0)
                    luma = 0.299 * rz + 0.587 * gz + 0.114 * bz
                    targets[write_idx, 15 + z] = np.clip(np.mean(luma < 0.30) * 1.5, 0.0, 1.0)

            gt = targets[write_idx]
            write_idx += 1
            prev = cur

            # Exploratory data-collection policy: seeks doors/switches & pulses USE to open inner rooms!
            if step_i % 45 == 0:
                turn_dir = -turn_dir if rng.random() < 0.5 else turn_dir
            wall_l, wall_c, wall_r = float(gt[15]), float(gt[16]), float(gt[17])
            door_l, door_c, door_r = float(gt[9]), float(gt[10]), float(gt[11])
            exit_any = float(max(gt[12], gt[13], gt[14]))
            door_any = max(door_l, door_c, door_r)

            use_now = False
            if (door_any > 0.35 or exit_any > 0.30) and rng.random() < 0.65:
                fwd = 0.8
                turn = 8.0 * (door_l - door_r)
                use_now = (step_i % 2) == 0  # edge-triggered BT_USE pulse!
            elif wall_c > 0.55:
                fwd = float(rng.uniform(-0.1, 0.3))
                turn = 10.0 if wall_l < wall_r else -10.0
                if rng.random() < 0.25:
                    turn = turn_dir * 12.0
                use_now = (step_i % 3) == 0
            else:
                fwd = float(rng.uniform(0.45, 1.0))
                turn = float(rng.uniform(-8.0, 8.0)) + 4.0 * (wall_r - wall_l)

            for sub_i in range(2):
                st = env.step(
                    move_forward=fwd,
                    strafe=float(rng.uniform(-0.4, 0.4)),
                    turn_delta_deg=turn,
                    attack=bool(gt[1] > 0.35 or rng.random() < 0.08),
                    use_action=bool(use_now and sub_i == 0),
                )
                if st.done:
                    break
        env.close()

    perm = rng.permutation(n_samples)
    return rgbs[perm], d6s[perm], targets[perm]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train offline 18-ch dual-stream Visual Cortex CNN & export DSWGT003 .dsweights")
    parser.add_argument("--scale", choices=list(PRESET_CHANNELS.keys()), default="tiny")
    parser.add_argument(
        "--scenario",
        default="synthetic",
        help="Single scenario or comma-separated list (e.g. my_way_home,deadly_corridor,defend_the_center,freedoom1_e1m1,freedoom2_map01)",
    )
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=20)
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
    img_w, img_h, c1, c2, c3 = PRESET_CHANNELS[args.scale]
    print(f"Collecting {args.samples} 18-ch teacher-labeled frames ({img_w}x{img_h}) from {scenarios}...")
    rgbs, d6s, targets = collect_dataset(scenarios, img_w, img_h, args.samples)
    pos_enemy = float(np.mean(np.max(targets[:, 0:3], axis=1) > 0.2))
    pos_med = float(np.mean(np.max(targets[:, 3:6], axis=1) > 0.2))
    pos_key = float(np.mean(np.max(targets[:, 6:9], axis=1) > 0.2))
    pos_door = float(np.mean(np.max(targets[:, 9:12], axis=1) > 0.2))
    pos_exit = float(np.mean(np.max(targets[:, 12:15], axis=1) > 0.2))
    mean_wall = float(np.mean(targets[:, 15:18]))
    print(
        f"  Dataset balance: enemy={pos_enemy*100:.1f}%, med={pos_med*100:.1f}%, "
        f"key/ammo={pos_key*100:.1f}%, door/sw={pos_door*100:.1f}%, exit={pos_exit*100:.1f}%, wall={mean_wall:.2f}"
    )

    model = build_dual_stream_model(c1, c2, c3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    pos_w = _channel_pos_weights(device)

    x_rgb = torch.from_numpy(rgbs)
    x_d6 = torch.from_numpy(d6s)
    y_t = torch.from_numpy(targets)

    n = args.samples
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        batches = 0
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            opt.zero_grad()
            logits = model.forward_logits(x_rgb[idx].to(device), x_d6[idx].to(device))
            yb = y_t[idx].to(device)
            loss = (
                F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w) * 0.45
                + F.mse_loss(torch.sigmoid(logits), yb) * 1.5
            )
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            batches += 1
        sched.step()
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:02d}/{args.epochs} | loss = {tot_loss / max(batches, 1):.5f}")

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
