"""Phase 4: 4-Panel 35 FPS HD Dashboard Video Renderer (1280x720 MP4 via FFmpeg).

Panels:
  1. Top-Left     : DOOM Viewport + crosshair + PFC goal & motor command HUD
  2. Top-Right    : Live Decoded Hippocampal 2D SSP Cognitive Map (walls, visited, medkits, enemies)
  3. Bottom-Left  : Basal Ganglia 10-Action Utilities & Thalamus WTA + Live VTA Dopamine TD / PES Sparkline
  4. Bottom-Right : Hardware, Striatal TD(lambda) Critic V(s) & Spiking Telemetry
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import shutil
import subprocess
from typing import Optional
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ACTION_SHORT = [
    "EXPLORE",
    "NAVGOAL",
    "ENGAGE",
    "EVADE",
    "DOOR",
    "EXIT",
    "PICKUP",
    "UNHOOK",
]


def _resolve_ffmpeg() -> Optional[str]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        return ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


class DashboardRecorder:
    """Streaming 1280x720 35 FPS 4-panel dashboard renderer piping raw RGB into FFmpeg."""

    def __init__(self, out_mp4: Path, fps: int = 35, width: int = 1280, height: int = 720):
        self.out_mp4 = Path(out_mp4)
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.width = width
        self.height = height
        self.font_lg = _load_font(20)
        self.font_md = _load_font(15)
        self.font_sm = _load_font(12)
        self.font_xs = _load_font(11)
        self.td_history: deque[float] = deque(maxlen=120)
        self.spike_history: deque[float] = deque(maxlen=120)
        self.proc: Optional[subprocess.Popen] = None
        self.frames_written = 0

        ffmpeg = _resolve_ffmpeg()
        if ffmpeg is None:
            print("WARNING: `ffmpeg` not on PATH (and `imageio-ffmpeg` not installed) — saving keyframe PNGs instead of MP4.")
        else:
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "19",
                str(self.out_mp4),
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def render_frame(
        self,
        doom_rgb: np.ndarray,
        hipp_map: tuple,
        telemetry: dict,
        motor_cmd: tuple,
        env_meta: dict,
    ) -> Image.Image:
        w, h = self.width, self.height
        canvas = Image.new("RGB", (w, h), (13, 16, 23))
        draw = ImageDraw.Draw(canvas)

        pw, ph = w // 2, h // 2
        pad = 14

        # Panel dividers
        draw.line([(pw, 0), (pw, h)], fill=(45, 55, 72), width=2)
        draw.line([(0, ph), (w, ph)], fill=(45, 55, 72), width=2)

        # ------------------------------------------------------------------
        # Panel 1 (Top-Left): DOOM Viewport + HUD
        # ------------------------------------------------------------------
        map_label = env_meta.get("map_label")
        p1_title = (
            f"1. {map_label} — v3 DSWGT007 2-D VISION (ZERO BACKPROP)"
            if map_label
            else "1. DOOM VIEWPORT & v3 DSWGT007 2-D VISUAL CORTEX (5x9 GRID)"
        )
        draw.text((pad, 8), p1_title, fill=(230, 236, 245), font=self.font_md)
        vp_w, vp_h = pw - 2 * pad, ph - 52
        vp_img = Image.fromarray(doom_rgb).resize((vp_w, vp_h), Image.Resampling.NEAREST)
        canvas.paste(vp_img, (pad, 34))

        # Crosshair & motor overlay
        cx, cy = pad + vp_w // 2, 34 + vp_h // 2
        draw.line([(cx - 8, cy), (cx + 8, cy)], fill=(120, 255, 160), width=1)
        draw.line([(cx, cy - 8), (cx, cy + 8)], fill=(120, 255, 160), width=1)
        if env_meta.get("level_cleared"):
            by0 = 34 + vp_h // 2 - 26
            draw.rectangle([pad + 24, by0, pad + vp_w - 24, by0 + 52], fill=(16, 48, 28), outline=(95, 255, 155), width=2)
            banner = f"{map_label or 'LEVEL'} CLEARED AUTONOMOUSLY!"
            draw.text((pad + 42, by0 + 15), banner, fill=(140, 255, 180), font=self.font_lg)
        fwd, strf, turn, atk, use_a, act_idx = motor_cmd
        tags = ""
        if telemetry.get("key_mask", 0):
            tags += " [KEY]"
        if atk:
            tags += " [FIRE]"
        if use_a:
            tags += " [USE]"
        hud = (
            f"HP:{env_meta.get('health', 0):.0f} AM:{env_meta.get('ammo', 0):.0f} "
            f"K:{env_meta.get('kills', 0)} | "
            f"{telemetry.get('selected_action_name', '?')} F:{fwd:+.2f} S:{strf:+.2f} T:{turn:+.1f}°{tags}"
        )
        draw.rectangle([pad, 34 + vp_h - 22, pad + vp_w, 34 + vp_h], fill=(10, 12, 18))
        draw.text((pad + 6, 34 + vp_h - 19), hud, fill=(145, 245, 185), font=self.font_xs)

        # ------------------------------------------------------------------
        # Panel 2 (Top-Right): Live Decoded Hippocampal Zero-GPS HexSSP-SLAM Map
        # ------------------------------------------------------------------
        x0 = pw + pad
        draw.text(
            (x0, 8),
            "2. ZERO-GPS HEXSSP-SLAM COGNITIVE MAP (FROM SPIKES)",
            fill=(110, 230, 255),
            font=self.font_md,
        )
        walls, items, enemies, visited, bounds, pose = hipp_map
        res = int(round(math.sqrt(len(visited))))
        w_arr = np.asarray(walls, dtype=np.float32).reshape(res, res)
        i_arr = np.asarray(items, dtype=np.float32).reshape(res, res)
        e_arr = np.asarray(enemies, dtype=np.float32).reshape(res, res)
        v_arr = np.asarray(visited, dtype=np.float32).reshape(res, res)

        def norm01(arr: np.ndarray, floor: float = 0.28, min_signal: float = 0.12) -> np.ndarray:
            arr = np.maximum(arr, 0.0)
            mx = float(np.max(arr))
            if mx <= min_signal:
                return np.zeros_like(arr)
            scaled = arr / mx
            return np.clip((scaled - floor) / max(1.0 - floor, 1e-4), 0.0, 1.0)

        wn, inorm, en, vn = norm01(w_arr), norm01(i_arr), norm01(e_arr), norm01(v_arr)
        wn, inorm, en, vn = wn[::-1], inorm[::-1], en[::-1], vn[::-1]
        hm_rgb = np.zeros((res, res, 3), dtype=np.uint8)
        hm_rgb[:, :, 0] = np.clip((en * 245 + wn * 55 + vn * 20), 0, 255).astype(np.uint8)
        hm_rgb[:, :, 1] = np.clip((inorm * 240 + wn * 145 + vn * 70), 0, 255).astype(np.uint8)
        hm_rgb[:, :, 2] = np.clip((vn * 215 + wn * 195 + inorm * 60), 0, 255).astype(np.uint8)

        map_sz = min(pw - 2 * pad - 140, ph - 52)
        hm_img = Image.fromarray(hm_rgb).resize((map_sz, map_sz), Image.Resampling.BILINEAR)
        canvas.paste(hm_img, (x0, 34))
        draw.rectangle([x0, 34, x0 + map_sz, 34 + map_sz], outline=(70, 95, 130), width=1)

        bx0, bx1, by0, by1 = bounds
        ax, ay, ang_rad = pose
        ux = float(np.clip((ax - bx0) / max(bx1 - bx0, 1.0), 0.0, 1.0))
        uy = float(np.clip(1.0 - (ay - by0) / max(by1 - by0, 1.0), 0.0, 1.0))
        px = x0 + int(ux * map_sz)
        py = 34 + int(uy * map_sz)
        tx = px + int(math.cos(ang_rad) * 14)
        ty = py - int(math.sin(ang_rad) * 14)
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 240, 80))
        draw.line([(px, py), (tx, ty)], fill=(255, 240, 80), width=2)

        lx = x0 + map_sz + 14
        legend = [
            ((70, 175, 210), "Walls/Doors"),
            ((50, 235, 90), "Items/Exit"),
            ((245, 55, 55), "Enemies"),
            ((55, 110, 230), "Visited"),
            ((255, 240, 80), "Agent Pose"),
        ]
        for idx, (col, label) in enumerate(legend):
            ly = 44 + idx * 28
            draw.rectangle([lx, ly, lx + 14, ly + 14], fill=col)
            draw.text((lx + 20, ly), label, fill=(210, 220, 235), font=self.font_sm)

        # ------------------------------------------------------------------
        # Panel 3 (Bottom-Left): 6-Ch e-prop Motor Effectors + 5x9 Visual Strip + VTA TD
        # ------------------------------------------------------------------
        y0 = ph + 8
        eprop_hz = float(telemetry.get("eprop_rate_hz", 0.0))
        draw.text(
            (pad, y0),
            f"3. ZERO-BACKPROP e-prop ALIF POLICY ({eprop_hz:4.1f} Hz) & 6-CH MOTOR",
            fill=(255, 195, 95),
            font=self.font_md,
        )
        mcmd = list(telemetry.get("motor_cmd", [0.0] * 6))
        while len(mcmd) < 6:
            mcmd.append(0.0)
        dprobs = list(telemetry.get("eprop_disc_probs", [0.0, 0.0, 0.0]))
        while len(dprobs) < 3:
            dprobs.append(0.0)

        motor_rows = [
            ("FWD", float(np.clip(mcmd[0], -1.0, 1.0)), True, f"{mcmd[0]:+.2f}"),
            ("STRAFE", float(np.clip(mcmd[1], -1.0, 1.0)), True, f"{mcmd[1]:+.2f}"),
            ("TURN", float(np.clip(mcmd[2] / 9.5, -1.0, 1.0)), True, f"{mcmd[2]:+.1f} deg"),
            ("ATTACK", float(np.clip(dprobs[0], 0.0, 1.0)), False, f"p={dprobs[0]:.2f}" + (" [FIRE]" if mcmd[3] > 0.5 else "")),
            ("USE", float(np.clip(dprobs[1], 0.0, 1.0)), False, f"p={dprobs[1]:.2f}" + (" [PULSE]" if mcmd[4] > 0.5 else "")),
            ("WEAPON", float(np.clip(dprobs[2], 0.0, 1.0)), False, f"p={dprobs[2]:.2f}" + (" [SWAP]" if mcmd[5] > 0.5 else "")),
        ]
        bar_x = pad + 64
        bar_max_w = pw - pad * 2 - 200
        for i, (lbl, val, signed, txt) in enumerate(motor_rows):
            by = ph + 34 + i * 24
            draw.text((pad, by + 2), lbl, fill=(215, 225, 240), font=self.font_xs)
            draw.rectangle([bar_x, by + 2, bar_x + bar_max_w, by + 16], fill=(26, 32, 44))
            if signed:
                mid = bar_x + bar_max_w // 2
                draw.line([(mid, by + 2), (mid, by + 16)], fill=(90, 105, 130), width=1)
                bw = int(abs(val) * (bar_max_w // 2))
                col = (80, 220, 155) if val >= 0 else (245, 135, 85)
                if val >= 0:
                    draw.rectangle([mid, by + 2, mid + bw, by + 16], fill=col)
                else:
                    draw.rectangle([mid - bw, by + 2, mid, by + 16], fill=col)
            else:
                bw = int(val * bar_max_w)
                col = (255, 185, 55) if val > 0.45 else (75, 145, 220)
                draw.rectangle([bar_x, by + 2, bar_x + bw, by + 16], fill=col)
            draw.text((bar_x + bar_max_w + 8, by + 2), txt, fill=(205, 220, 238), font=self.font_xs)

        # Compact 9-col crosshair visual/flow energy strip from vis_features[0..27]
        vf = list(telemetry.get("vis_features", [0.0] * 30))
        while len(vf) < 30:
            vf.append(0.0)
        strip_y = ph + 184
        draw.text((pad, strip_y), "5x9 VIS/FLOW", fill=(140, 200, 240), font=self.font_xs)
        cell_w = max(12, bar_max_w // 9)
        for row_i, (off_i, base_col) in enumerate(((0, (90, 220, 160)), (9, (90, 180, 255)), (18, (255, 140, 90)))):
            ry = strip_y + row_i * 14
            for ai in range(9):
                intensity = float(np.clip(vf[off_i + ai], 0.0, 1.0))
                rgb_c = tuple(int(20 + intensity * (c - 20)) for c in base_col)
                cx0 = bar_x + ai * cell_w
                draw.rectangle([cx0, ry, cx0 + cell_w - 2, ry + 11], fill=rgb_c)

        # VTA Dopamine TD error sparkline at bottom of Panel 3
        vta_td = float(telemetry.get("vta_dopamine_td", 0.0))
        v_est = float(telemetry.get("critic_value", 0.0))
        self.td_history.append(vta_td)
        sy0 = ph + 238
        sy1 = h - 18
        draw.rectangle([pad, sy0, pw - pad, sy1], fill=(20, 26, 36), outline=(55, 68, 90))
        mid_y = (sy0 + 22 + sy1 - 6) // 2
        draw.line([(pad + 4, mid_y), (pw - pad - 4, mid_y)], fill=(45, 58, 78), width=1)
        draw.text(
            (pad + 6, sy0 + 4),
            f"VTA TD={vta_td:+.3f} | PopArt V(s)={v_est:+.3f} | ALIF={eprop_hz:.1f}Hz",
            fill=(165, 225, 255),
            font=self.font_xs,
        )
        if len(self.td_history) > 1:
            mx_td = max(max(abs(v) for v in self.td_history) * 1.15, 0.25)
            half_span = max(8, (sy1 - sy0 - 30) // 2)
            pts = []
            for idx, val in enumerate(self.td_history):
                px_s = pad + 6 + int(idx * (pw - 2 * pad - 12) / max(len(self.td_history) - 1, 1))
                py_s = mid_y - int((val / mx_td) * half_span)
                pts.append((px_s, py_s))
            draw.line(pts, fill=(95, 240, 175), width=2)

        # ------------------------------------------------------------------
        # Panel 4 (Bottom-Right): Hardware, SPAUN PFC Goals & Spiking Telemetry
        # ------------------------------------------------------------------
        draw.text(
            (x0, y0),
            "4. HARDWARE, SPAUN PFC SUBGOALS & SPIKING TELEMETRY",
            fill=(155, 245, 165),
            font=self.font_md,
        )
        total_n = int(telemetry.get("total_neurons", 0))
        n_label = f"{total_n / 1e9:.2f}B" if total_n >= 1e9 else f"{total_n / 1e6:.2f}M" if total_n >= 1e6 else f"{total_n / 1e3:.1f}k"
        sp_sec = float(telemetry.get("spikes_per_sim_sec", 0.0))
        self.spike_history.append(sp_sec)
        sp_label = f"{sp_sec / 1e9:.2f}B/s" if sp_sec >= 1e9 else f"{sp_sec / 1e6:.2f}M/s"
        vram = telemetry.get("vram_info", {})
        est_vram_gb = float(telemetry.get("estimated_vram_bytes", 0)) / 1e9
        used_vram_gib = float(vram.get("used_bytes", 0)) / (1024**3)
        backend_raw = str(telemetry.get("backend_name", telemetry.get("device_name", "GPU")))
        backend_low = backend_raw.lower()
        if "rocm" in backend_low or "hip" in backend_low:
            backend_str = "GPU (ROCm / HIP)"
        elif "metal" in backend_low:
            backend_str = "GPU (Apple Metal)"
        elif "cpu" in backend_low:
            backend_str = "CPU (Rayon SIMD)"
        else:
            backend_str = "Spiking Compute Backend"
        vram_str = (
            f"Est. {est_vram_gb:.2f} GB pure-f32 ({used_vram_gib:.1f} GiB active)"
            if used_vram_gib > 0.05
            else f"Est. {est_vram_gb:.2f} GB pure-f32"
        )

        pfc = list(telemetry.get("pfc_goals", [0.0] * 8))
        while len(pfc) < 8:
            pfc.append(0.0)
        lmu = list(telemetry.get("lmu_state", [0, 0, 0, 0, 0, 0]))
        while len(lmu) < 6:
            lmu.append(0.0)
        key_str = "KEY:YES" if telemetry.get("key_mask", 0) else "KEY:NO"
        lines = [
            f"Scale        : {telemetry.get('scale_preset', '?').upper()} ({n_label} LIF Neurons)",
            f"Backend      : {backend_str} (Zero-Backprop e-prop v3)",
            f"Memory       : {vram_str}",
            f"Spike Rate   : {sp_label}  (frame spikes: {telemetry.get('last_frame_spikes', 0):,})",
            f"Step Latency : {telemetry.get('ms_per_brain_tick', 0.0):.2f} ms / 1ms tick  ({telemetry.get('last_frame_wall_ms', 0.0):.1f} ms/frame)",
            f"Sim Clock    : Frame #{telemetry.get('total_frames', 0)} | Brain Tick #{telemetry.get('total_ticks', 0):,} | {key_str}",
            f"PFC Goals    : EXP={pfc[0]:.2f} ENG={pfc[2]:.2f} USE={pfc[4]:.2f} EX={pfc[5]:.2f} KEY={pfc[6]:.2f} UNL={pfc[7]:.2f}",
            f"Spiking LMU  : DR={lmu[0]:.2f} RF={lmu[1]:.2f} ST={max(lmu[2], lmu[3]):.2f} TC={lmu[4]:+.2f} PN={lmu[5]:.2f}",
        ]
        for idx, text in enumerate(lines):
            draw.text((x0, ph + 34 + idx * 24), text, fill=(220, 232, 245), font=self.font_xs)

        draw.rectangle([x0, sy0, w - pad, sy1], fill=(20, 26, 36), outline=(55, 68, 90))
        draw.text((x0 + 6, sy0 + 4), "Population Firing Throughput (spikes / sim-sec)", fill=(165, 225, 255), font=self.font_xs)
        if len(self.spike_history) > 1:
            mx_s = max(max(self.spike_history), 1.0)
            pts = []
            for idx, val in enumerate(self.spike_history):
                px_s = x0 + 6 + int(idx * (pw - 2 * pad - 12) / max(len(self.spike_history) - 1, 1))
                py_s = sy1 - 6 - int((val / mx_s) * (sy1 - sy0 - 30))
                pts.append((px_s, py_s))
            draw.line(pts, fill=(115, 200, 255), width=2)

        return canvas

    def write(self, doom_rgb: np.ndarray, hipp_map: tuple, telemetry: dict, motor_cmd: tuple, env_meta: dict) -> None:
        img = self.render_frame(doom_rgb, hipp_map, telemetry, motor_cmd, env_meta)
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(img.tobytes())
        elif self.frames_written % 10 == 0:
            png_path = self.out_mp4.with_name(f"{self.out_mp4.stem}_f{self.frames_written:05d}.png")
            img.save(png_path)
        self.frames_written += 1

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.wait()
            self.proc = None
            print(f"Saved 4-panel dashboard video ({self.frames_written} frames @ {self.fps} FPS) -> {self.out_mp4}")
