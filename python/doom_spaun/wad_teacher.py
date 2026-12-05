"""Offline DOOM WAD geometry teacher for 9-column x 10-class Visual Cortex supervision (`DSWGT006`).

Parses standard DOOM `IWAD`/`PWAD` `VERTEXES` and `LINEDEFS` lumps for any map (`E1M1`..`E1M8`,
`MAP01`..`MAP32`) to identify 2-D segments corresponding to **physically pressable** interactive
features across 4 distinct semantic classes:
  - `door`        : unlocked sliding doors (`DR`/`D1`: specials 1, 31, 117, 118)
  - `locked_door` : keycard/skull-locked doors (specials 26, 27, 28, 32, 33, 34, 99, 133, 135, 137)
  - `switch`      : wall switches & pressable lifts (`S1`/`SR`)
  - `exit`        : level exit switches & walkovers (specials 11, 51, 52, 124)

Excludes invisible walk-over floor triggers (`W1`/`WR`) so Visual Cortex only learns real visible
interactive geometry!

STRICT BIOLOGICAL PURITY BOUNDARY:
  Used ONLY offline during dataset collection (`spaun_vision_train.py`).
  NEVER loaded or called during live gameplay or evaluation (100% pure RGB at runtime).
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import struct
from typing import Optional
import numpy as np


# 4 distinct physically visible interactive linedef categories
UNLOCKED_DOOR_SPECIALS: frozenset[int] = frozenset({1, 31, 117, 118})
LOCKED_DOOR_SPECIALS: frozenset[int] = frozenset({26, 27, 28, 32, 33, 34, 99, 133, 135, 137})
SWITCH_SPECIALS: frozenset[int] = frozenset(
    {
        7, 14, 15, 18, 20, 21, 23, 29, 41, 42, 49, 50, 61, 62, 63, 64, 65, 66,
        67, 68, 69, 70, 71, 101, 102, 103, 111, 112, 113, 114, 115, 116, 122,
        123, 127, 131, 132, 138, 139, 140,
    }
)
EXIT_SPECIALS: frozenset[int] = frozenset({11, 51, 52, 124})
DOOR_AND_SWITCH_SPECIALS: frozenset[int] = (
    UNLOCKED_DOOR_SPECIALS | LOCKED_DOOR_SPECIALS | SWITCH_SPECIALS
)

# 9 foveated horizontal boundaries in normalized screen x in [0, 1] matching Rust `FOVEA_EDGES_9`:
#   0: [0.000, 0.140)   1: [0.140, 0.270)   2: [0.270, 0.380)   3: [0.380, 0.455)
#   4: [0.455, 0.545)  (±4° crosshair fovea!)
#   5: [0.545, 0.620)   6: [0.620, 0.730)   7: [0.730, 0.860)   8: [0.860, 1.000]
NUM_FOVEA_ZONES: int = 9
FOVEA_CENTER: int = 4
FOVEA_EDGES: tuple[float, ...] = (
    0.00, 0.14, 0.27, 0.38, 0.455, 0.545, 0.62, 0.73, 0.86, 1.00,
)

_MAP_MARKER_RE = re.compile(r"^(E\dM\d|MAP\d\d)$")


def foveated_zone_from_u(u: float) -> int:
    """Map normalized screen x `u in [0, 1]` to 9-column foveated index `0..8`."""
    for z in range(NUM_FOVEA_ZONES - 1):
        if u < FOVEA_EDGES[z + 1]:
            return z
    return NUM_FOVEA_ZONES - 1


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
    """Offline projector from physical WAD doors, locked doors, switches & exits into 9-col saliency."""

    def __init__(self, wad_path: Path | str, map_name: str):
        self.wad_path = Path(wad_path)
        self.map_name = map_name.upper()
        self.solid_walls: list[tuple[float, float, float, float]] = []
        # (ax, ay, bx, by, mx, my, half_len, kind, nx, ny, is_two_sided)
        # where kind in {"door", "locked_door", "switch", "exit"}
        self.landmarks: list[
            tuple[float, float, float, float, float, float, float, str, float, float, bool]
        ] = []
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
            if _MAP_MARKER_RE.match(nm):
                break
            if nm == "VERTEXES":
                for k in range(0, fsize - 3, 4):
                    vx, vy = struct.unpack_from("<hh", data, fpos + k)
                    verts.append((float(vx), float(vy)))
            elif nm == "LINEDEFS":
                for k in range(0, fsize - 13, 14):
                    v1, v2, _flags, special, _tag, _s1, s2 = struct.unpack_from("<HHHHHHH", data, fpos + k)
                    linedefs.append((v1, v2, special, s2))
            elif len(verts) > 0 and len(linedefs) > 0 and nm == "BLOCKMAP":
                break

        for v1, v2, special, s2 in linedefs:
            if v1 >= len(verts) or v2 >= len(verts):
                continue
            ax, ay = verts[v1]
            bx, by = verts[v2]
            if s2 == 0xFFFF:
                self.solid_walls.append((ax, ay, bx, by))

            if special in EXIT_SPECIALS:
                kind = "exit"
            elif special in LOCKED_DOOR_SPECIALS:
                kind = "locked_door"
            elif special in UNLOCKED_DOOR_SPECIALS:
                kind = "door"
            elif special in SWITCH_SPECIALS:
                kind = "switch"
            else:
                continue

            mx = 0.5 * (ax + bx)
            my = 0.5 * (ay + by)
            seg_len = math.hypot(bx - ax, by - ay)
            half_len = 0.5 * seg_len
            if seg_len > 1e-4:
                # DOOM front side is always the right-hand normal of v1 -> v2
                nx = (by - ay) / seg_len
                ny = -(bx - ax) / seg_len
            else:
                nx, ny = 1.0, 0.0
            is_two_sided = s2 != 0xFFFF
            self.landmarks.append((ax, ay, bx, by, mx, my, half_len, kind, nx, ny, is_two_sided))

    def landmarks_by_kind(self, kind: str) -> list[tuple[float, float, float, float, bool]]:
        """Return `(mx, my, nx, ny, is_two_sided)` tuples for a given semantic landmark kind."""
        return [
            (lm[4], lm[5], lm[8], lm[9], lm[10])
            for lm in self.landmarks
            if lm[7] == kind
        ]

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
        max_dist: float = 280.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project visible doors, locked doors, switches & exits into 4 x 9-col saliency arrays."""
        door_s = np.zeros(NUM_FOVEA_ZONES, dtype=np.float32)
        locked_s = np.zeros(NUM_FOVEA_ZONES, dtype=np.float32)
        switch_s = np.zeros(NUM_FOVEA_ZONES, dtype=np.float32)
        exit_s = np.zeros(NUM_FOVEA_ZONES, dtype=np.float32)
        if not self.landmarks:
            return door_s, locked_s, switch_s, exit_s

        rad = math.radians(angle_deg)
        fov_half = math.radians(45.0)
        has_depth = depth_buffer is not None and depth_buffer.ndim == 2
        if has_depth:
            dh, dw = depth_buffer.shape
            y0, y1 = int(dh * 0.25), int(dh * 0.65)
            ym0, ym1 = int(dh * 0.35), int(dh * 0.60)

        for ax, ay, bx, by, mx, my, half_len, kind, nx, ny, is_two_sided in self.landmarks:
            dx_m = mx - x
            dy_m = my - y
            dist_m = math.hypot(dx_m, dy_m)
            limit = 400.0 if kind == "exit" else (320.0 if kind == "locked_door" else max_dist)
            if dist_m < 8.0 or dist_m > limit + half_len:
                continue
            # For 1-sided switches/exits, only visible from front normal side
            if not is_two_sided and ((-dx_m) * nx + (-dy_m) * ny <= 0.0):
                continue

            # Sample 3 points along wide doors (`t = 0.25, 0.50, 0.75`) so wide doors span
            # all occupied foveated columns cleanly!
            ts = (0.25, 0.50, 0.75) if half_len >= 28.0 else (0.50,)
            for t in ts:
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                dx = px - x
                dy = py - y
                dist = math.hypot(dx, dy)
                if dist < 8.0 or dist > limit:
                    continue
                bearing = math.atan2(dy, dx) - rad
                rel = (bearing + math.pi) % (2.0 * math.pi) - math.pi
                if abs(rel) > fov_half:
                    continue
                if not self._has_line_of_sight(x, y, px, py):
                    continue

                u = 0.5 - (math.tan(rel) / math.tan(fov_half)) * 0.5
                if u < 0.0 or u > 1.0:
                    continue

                if has_depth:
                    col = min(dw - 1, max(0, int(u * dw)))
                    c_lo = max(0, col - 3)
                    c_hi = min(dw, col + 4)
                    col_depth = float(np.percentile(depth_buffer[y0:y1, c_lo:c_hi], 60))
                    if col_depth * 8.5 + 48.0 < dist:
                        continue
                    # For 2-sided sliding doors (unlocked or locked): if center band sees straight
                    # through into a far room behind the linedef, the door is ALREADY OPEN!
                    if is_two_sided and kind in ("door", "locked_door"):
                        mid_depth = float(np.percentile(depth_buffer[ym0:ym1, c_lo:c_hi], 50))
                        if mid_depth * 7.5 > dist + 95.0:
                            continue

                zone = foveated_zone_from_u(u)
                prox = math.exp(-dist / 165.0)
                width_boost = min(0.18, half_len / 128.0)
                strength = float(np.clip(0.32 + 0.76 * prox + width_boost, 0.32, 1.0))
                if kind == "exit":
                    exit_s[zone] = max(exit_s[zone], strength)
                elif kind == "locked_door":
                    locked_s[zone] = max(locked_s[zone], strength)
                elif kind == "switch":
                    switch_s[zone] = max(switch_s[zone], strength)
                else:
                    door_s[zone] = max(door_s[zone], strength)

        return door_s, locked_s, switch_s, exit_s
