"""Offline DOOM WAD geometry teacher for Visual Cortex supervision (`DSWGT004`).

Parses standard DOOM `IWAD`/`PWAD` `VERTEXES` and `LINEDEFS` lumps for a given map
(`E1M1`, `MAP01`, etc.) to identify 2-D segments corresponding to **physically pressable**
interactive doors, locked doors, switches (`door_switch[5]`), and level exits (`exit_goal[5]`).
Excludes invisible walk-over floor trigger linedefs so the Visual Cortex only learns real
visible doors, switches, and exit buttons!

STRICT BIOLOGICAL PURITY BOUNDARY:
  Used ONLY offline during supervised Visual Cortex dataset collection (`vision_train.py`).
  NEVER loaded or called during live gameplay or evaluation (100% pure RGB at runtime).
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Optional
import numpy as np


# ONLY physically visible, player-pressable doors (`D1`/`DR`) and wall switches (`S1`/`SR`)!
# Excludes invisible walk-over triggers (`W1`/`WR`: 2, 19, 88, 90, 97, 120, etc.)
DOOR_AND_SWITCH_SPECIALS: frozenset[int] = frozenset(
    {
        # Direct doors (DR / D1 / locked / blazing)
        1, 26, 27, 28, 31, 32, 33, 34, 99, 117, 118, 133, 135, 137,
        # Wall switches (S1 / SR)
        7, 14, 15, 18, 20, 21, 23, 29, 41, 42, 49, 50, 61, 62, 63, 64, 65, 66,
        67, 68, 69, 70, 71, 101, 102, 103, 111, 112, 113, 114, 115, 116, 122,
        123, 127, 131, 132, 138, 139, 140,
    }
)

# Level exit switches & exit walkovers
EXIT_SPECIALS: frozenset[int] = frozenset({11, 51, 52, 124})

# Foveated 5-column horizontal boundaries in normalized screen x in [0, 1]:
#   0: far_L   [0.00, 0.24)  (-45°..-24°)
#   1: near_L  [0.24, 0.43)  (-24°.. -6°)
#   2: fovea   [0.43, 0.57)  ( -6°.. +6° — crosshair lock!)
#   3: near_R  [0.57, 0.76)  ( +6°..+24°)
#   4: far_R   [0.76, 1.00]  (+24°..+45°)
FOVEA_EDGES: tuple[float, ...] = (0.0, 0.24, 0.43, 0.57, 0.76, 1.0)


def foveated_zone_from_u(u: float) -> int:
    """Map normalized screen x `u in [0, 1]` to foveated column index `0..4`."""
    if u < 0.24:
        return 0
    if u < 0.43:
        return 1
    if u < 0.57:
        return 2
    if u < 0.76:
        return 3
    return 4


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> bool:
    """Strict 2-D proper segment intersection test (excludes endpoint touching)."""
    def cross(ox: float, oy: float, px: float, py: float, qx: float, qy: float) -> float:
        return (px - ox) * (qy - oy) - (py - oy) * (qx - ox)

    d1 = cross(ax, ay, bx, by, cx, cy)
    d2 = cross(ax, ay, bx, by, dx, dy)
    if (d1 > 0.0 and d2 > 0.0) or (d1 < 0.0 and d2 < 0.0):
        return False
    d3 = cross(cx, cy, dx, dy, ax, ay)
    d4 = cross(cx, cy, dx, dy, bx, by)
    if (d3 > 0.0 and d4 > 0.0) or (d3 < 0.0 and d4 < 0.0):
        return False
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


class WadGeometryTeacher:
    """Offline projector from physical WAD door/switch/exit linedefs into 5-col foveated saliency."""

    def __init__(self, wad_path: Path | str, map_name: str):
        self.wad_path = Path(wad_path)
        self.map_name = map_name.upper()
        self.solid_walls: list[tuple[float, float, float, float]] = []
        # (mx, my, half_len, is_exit)
        self.landmarks: list[tuple[float, float, float, bool]] = []
        self._parse()

    def _parse(self) -> None:
        if not self.wad_path.exists():
            return
        data = self.wad_path.read_bytes()
        if len(data) < 12:
            return
        ident, num_lumps, dir_ofs = struct.unpack_from("<4sii", data, 0)
        if ident not in (b"IWAD", b"PWAD") or dir_ofs + num_lumps * 16 > len(data):
            return

        lumps: list[tuple[str, int, int]] = []
        for i in range(num_lumps):
            fpos, fsize, raw_name = struct.unpack_from("<ii8s", data, dir_ofs + i * 16)
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").upper()
            lumps.append((name, fpos, fsize))

        map_idx: Optional[int] = None
        for i, (nm, _, _) in enumerate(lumps):
            if nm == self.map_name:
                map_idx = i
                break
        if map_idx is None:
            return

        verts: list[tuple[float, float]] = []
        linedefs: list[tuple[int, int, int, int]] = []
        for nm, fpos, fsize in lumps[map_idx + 1 : min(len(lumps), map_idx + 14)]:
            if nm == "VERTEXES":
                for k in range(0, fsize - 3, 4):
                    vx, vy = struct.unpack_from("<hh", data, fpos + k)
                    verts.append((float(vx), float(vy)))
            elif nm == "LINEDEFS":
                for k in range(0, fsize - 13, 14):
                    v1, v2, _flags, special, _tag, _s1, s2 = struct.unpack_from("<HHHHHHH", data, fpos + k)
                    linedefs.append((v1, v2, special, s2))
            elif nm in ("E1M2", "MAP02") or (len(verts) > 0 and len(linedefs) > 0 and nm == "BLOCKMAP"):
                break

        for v1, v2, special, s2 in linedefs:
            if v1 >= len(verts) or v2 >= len(verts):
                continue
            ax, ay = verts[v1]
            bx, by = verts[v2]
            if s2 == 0xFFFF:
                self.solid_walls.append((ax, ay, bx, by))
            if special in EXIT_SPECIALS or special in DOOR_AND_SWITCH_SPECIALS:
                mx = 0.5 * (ax + bx)
                my = 0.5 * (ay + by)
                half_len = 0.5 * math.hypot(bx - ax, by - ay)
                self.landmarks.append((mx, my, half_len, special in EXIT_SPECIALS))

    def _has_line_of_sight(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return True
        shrink = max(0.0, (dist - 10.0) / dist)
        tx = x0 + dx * shrink
        ty = y0 + dy * shrink
        min_x = min(x0, tx)
        max_x = max(x0, tx)
        min_y = min(y0, ty)
        max_y = max(y0, ty)
        for ax, ay, bx, by in self.solid_walls:
            if max(ax, bx) < min_x or min(ax, bx) > max_x or max(ay, by) < min_y or min(ay, by) > max_y:
                continue
            if _segments_intersect(x0, y0, tx, ty, ax, ay, bx, by):
                return False
        return True

    def project_saliency(
        self,
        x: float,
        y: float,
        angle_deg: float,
        depth_buffer: Optional[np.ndarray] = None,
        max_dist: float = 250.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project nearby visible physical doors/switches and exits into 5-col foveated saliency `[0, 1]`."""
        door_s = np.zeros(5, dtype=np.float32)
        exit_s = np.zeros(5, dtype=np.float32)
        if not self.landmarks:
            return door_s, exit_s

        rad = math.radians(angle_deg)
        fov_half = math.radians(45.0)
        has_depth = depth_buffer is not None and depth_buffer.ndim == 2
        if has_depth:
            dh, dw = depth_buffer.shape
            y0, y1 = int(dh * 0.25), int(dh * 0.65)

        for mx, my, half_len, is_exit in self.landmarks:
            dx = mx - x
            dy = my - y
            dist = math.hypot(dx, dy)
            limit = 340.0 if is_exit else max_dist
            if dist < 10.0 or dist > limit:
                continue
            bearing = math.atan2(dy, dx) - rad
            rel = (bearing + math.pi) % (2.0 * math.pi) - math.pi
            if abs(rel) > fov_half:
                continue
            if not self._has_line_of_sight(x, y, mx, my):
                continue

            u = 0.5 - (math.tan(rel) / math.tan(fov_half)) * 0.5
            if u < 0.0 or u > 1.0:
                continue

            if has_depth:
                col = min(dw - 1, max(0, int(u * dw)))
                c_lo = max(0, col - 4)
                c_hi = min(dw, col + 5)
                col_depth = float(np.percentile(depth_buffer[y0:y1, c_lo:c_hi], 60))
                if col_depth * 7.5 + 48.0 < dist:
                    continue

            zone = foveated_zone_from_u(u)
            prox = math.exp(-dist / 160.0)
            width_boost = min(0.20, half_len / 128.0)
            strength = float(np.clip(0.25 + 0.80 * prox + width_boost, 0.25, 1.0))
            if is_exit:
                exit_s[zone] = max(exit_s[zone], strength)
            else:
                door_s[zone] = max(door_s[zone], strength)

        return door_s, exit_s
