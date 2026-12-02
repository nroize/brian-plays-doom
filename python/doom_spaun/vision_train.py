"""Phase 2: Offline Dual-Stream Spiking Visual Cortex CNN Trainer & `.dsweights` Exporter.

Trains a compact 6-layer dual-stream (Ventral 3-ch RGB + Dorsal 6-ch RGB+motion) ReLU CNN
in PyTorch (auto-selecting AMD ROCm `cuda`, Apple Silicon `mps`, or `cpu`), applies
rate-matched activation normalization for LIF conversion, and writes `DSWGT001` binary
weights loadable directly by `DoomSpaunBrain.load_vision_weights(...)` across all scales!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import numpy as np

from doom_spaun.doom_env import make_env


PRESET_CHANNELS = {
    "tiny": (64, 40, 8, 12, 16),
    "dev": (160, 100, 12, 24, 24),
    "realtime": (320, 200, 32, 64, 64),
    "flex": (320, 200, 32, 64, 64),
}


def build_dual_stream_model(c1: int, c2: int, c3: int):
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
            # Lightweight training readout head (discarded on export to spiking brain)
            self.head = nn.Linear(c3 * 6, 9)

        def conv_layers(self):
            return [self.v1, self.v2, self.vit, self.d1, self.dmt, self.dpar]

        def forward(self, rgb, dorsal6):
            v = self.relu(self.v1(rgb))
            v = self.relu(self.v2(v))
            v = self.relu(self.vit(v))

            d = self.relu(self.d1(dorsal6))
            d = self.relu(self.dmt(d))
            d = self.relu(self.dpar(d))

            # Pool into Left / Center / Right horizontal thirds matching VisualCortex::readout_features
            w = v.shape[-1]
            t1, t2 = max(1, w // 3), max(2, (2 * w) // 3)
            v_zones = [v[:, :, :, :t1].mean(dim=(2, 3)), v[:, :, :, t1:t2].mean(dim=(2, 3)), v[:, :, :, t2:].mean(dim=(2, 3))]
            d_zones = [d[:, :, :, :t1].mean(dim=(2, 3)), d[:, :, :, t1:t2].mean(dim=(2, 3)), d[:, :, :, t2:].mean(dim=(2, 3))]
            feat = torch.cat(v_zones + d_zones, dim=1)
            return torch.sigmoid(self.head(feat))

    return DualStreamVisionNet()


def export_rate_matched_weights(model, calib_rgb, calib_d6, out_path: Path) -> None:
    """Data-driven 99.5th-percentile activation normalization (Diehl et al. / NengoDL style)
    so ReLU activations map smoothly into LIF firing rates without saturation."""
    import torch

    model.eval()
    layers = model.conv_layers()
    scales = [1.0] * len(layers)

    with torch.no_grad():
        # Ventral stream normalization
        x = calib_rgb
        for idx in (0, 1, 2):
            act = torch.relu(layers[idx](x))
            p99 = float(torch.quantile(act.reshape(-1), 0.995).item())
            scales[idx] = max(p99, 0.25)
            x = act / scales[idx]
        # Dorsal stream normalization
        x = calib_d6
        for idx in (3, 4, 5):
            act = torch.relu(layers[idx](x))
            p99 = float(torch.quantile(act.reshape(-1), 0.995).item())
            scales[idx] = max(p99, 0.25)
            x = act / scales[idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DSWGT001")
        f.write(struct.pack("<I", len(layers)))
        for idx, layer in enumerate(layers):
            prev_scale = 1.0 if idx in (0, 3) else scales[idx - 1]
            cur_scale = scales[idx]
            # Rescale weights & bias so layer outputs sit in [0, ~1.0]
            w = (layer.weight.detach().cpu().numpy().astype(np.float32) * (prev_scale / cur_scale))
            b = (layer.bias.detach().cpu().numpy().astype(np.float32) / cur_scale)
            w_flat = np.ascontiguousarray(w.reshape(-1), dtype="<f4")
            b_flat = np.ascontiguousarray(b.reshape(-1), dtype="<f4")
            f.write(struct.pack("<I", w_flat.size))
            f.write(w_flat.tobytes())
            f.write(struct.pack("<I", b_flat.size))
            f.write(b_flat.tobytes())
    print(f"Exported rate-matched spiking Visual Cortex weights -> {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")


def collect_dataset(scenario: str, img_w: int, img_h: int, n_samples: int, seed: int = 42):
    from PIL import Image

    env = make_env(scenario=scenario, width=img_w, height=img_h, seed=seed)
    rng = np.random.default_rng(seed)
    rgbs = np.zeros((n_samples, 3, img_h, img_w), dtype=np.float32)
    d6s = np.zeros((n_samples, 6, img_h, img_w), dtype=np.float32)
    targets = np.zeros((n_samples, 9), dtype=np.float32)

    def to_chw(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[0] != img_h or rgb.shape[1] != img_w:
            rgb = np.asarray(
                Image.fromarray(rgb).resize((img_w, img_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0

    st = env.reset()
    prev = to_chw(st.rgb)

    for i in range(n_samples):
        if st.done:
            st = env.reset()
            prev = to_chw(st.rgb)
        cur = to_chw(st.rgb)
        rgbs[i] = cur
        d6s[i, :3] = cur
        d6s[i, 3:] = cur - prev
        if st.gt_saliency is not None:
            targets[i] = st.gt_saliency
        else:
            # Self-supervised retinal color/luma target when training on raw ViZDoom WADs
            r, g, b = cur[0], cur[1], cur[2]
            for z in range(3):
                c0, c1 = (z * img_w) // 3, ((z + 1) * img_w) // 3
                rz, gz, bz = r[:, c0:c1], g[:, c0:c1], b[:, c0:c1]
                targets[i, z] = np.clip(np.mean(np.maximum(rz - 0.5 * (gz + bz) - 0.18, 0.0)) * 8.0, 0.0, 1.0)
                targets[i, 3 + z] = np.clip(np.mean(np.maximum(gz - 0.5 * (rz + bz) - 0.12, 0.0)) * 8.0, 0.0, 1.0)
                luma = 0.299 * rz + 0.587 * gz + 0.114 * bz
                targets[i, 6 + z] = np.clip(np.mean(luma < 0.30) * 1.5, 0.0, 1.0)
        prev = cur
        st = env.step(
            move_forward=float(rng.uniform(-0.2, 1.0)),
            strafe=float(rng.uniform(-0.6, 0.6)),
            turn_delta_deg=float(rng.uniform(-14.0, 14.0)),
            attack=bool(rng.random() < 0.15),
            use_action=False,
        )
    env.close()
    return rgbs, d6s, targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Train offline dual-stream Visual Cortex CNN & export .dsweights")
    parser.add_argument("--scale", choices=list(PRESET_CHANNELS.keys()), default="tiny")
    parser.add_argument("--scenario", default="synthetic")
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out", type=Path, default=Path("outputs/vision_tiny.dsweights"))
    args = parser.parse_args()

    import torch
    import torch.nn as nn

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using PyTorch GPU (ROCm/CUDA): {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("Using PyTorch CPU")

    img_w, img_h, c1, c2, c3 = PRESET_CHANNELS[args.scale]
    print(f"Collecting {args.samples} labeled frames ({img_w}x{img_h}) from '{args.scenario}'...")
    rgbs, d6s, targets = collect_dataset(args.scenario, img_w, img_h, args.samples)

    model = build_dual_stream_model(c1, c2, c3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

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
            pred = model(x_rgb[idx].to(device), x_d6[idx].to(device))
            loss = loss_fn(pred, y_t[idx].to(device))
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            batches += 1
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:02d}/{args.epochs} | MSE loss = {tot_loss / max(batches, 1):.5f}")

    calib_n = min(64, n)
    export_rate_matched_weights(
        model,
        x_rgb[:calib_n].to(device),
        x_d6[:calib_n].to(device),
        args.out,
    )


if __name__ == "__main__":
    main()
