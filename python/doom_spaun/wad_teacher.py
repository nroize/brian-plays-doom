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


# DOOM thing types for keycards & skull keys (excluded from nearby mid-level spawns!)
KEYCARD_THING_TYPES: frozenset[int] = frozenset({5, 6, 13, 38, 39, 40})
# Safe walkable floor thing types (starts, pickups, ammo, weapons, standard monsters)
WALKABLE_THING_TYPES: frozenset[int] = frozenset(
    {
        1, 2, 3, 4, 11,  # player / coop / DM starts
        9, 3001, 3002, 3004, 58,  # troopers, shotgunners, imps, demons
        2001, 2002, 2003, 2004, 2005, 2006,  # weapons
        2007, 2008, 2010, 2011, 2012, 2013, 2014, 2015, 2018, 2019,  # pickups/armor/meds
        2046, 2047, 2048, 2049, 8,  # ammo boxes & backpack
    }
)


def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-6:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class WadSpawnSampler:
    """BSP-verified safe mid-level floor spawn & `door_switch_micro` anchor extractor.

    Strictly offline/training-only (used by `vec_env.py` for mid-map curriculum resets and
    `door_switch_micro` arenas; never exposed to the brain/policy!).
    """

    def __init__(self, wad_path: Path | str, map_name: str):
        self.wad_path = Path(wad_path)
        self.map_name = map_name.upper()
        self.solid_walls: list[tuple[float, float, float, float]] = []
        self.safe_spawns: list[tuple[float, float, float]] = []  # (x, y, angle_deg)
        # (spawn_x, spawn_y, face_deg, door_mx, door_my, into_nx, into_ny)
        self.door_anchors: list[tuple[float, float, float, float, float, float, float]] = []
        # Offline visual-collector vantage points facing keycards (NEVER used in RL spawns!)
        self.key_vantages: list[tuple[float, float, float]] = []
        self._nodes: list[tuple[float, float, float, float, int, int]] = []
        self._ssectors: list[tuple[int, int]] = []
        self._segs: list[tuple[int, int]] = []  # (linedef_idx, side)
        self._linedefs_sides: list[tuple[int, int]] = []  # (s1, s2)
        self._sidedefs_sector: list[int] = []
        self._sector_specials: list[int] = []
        self._sector_floors: list[int] = []
        self._sector_ceils: list[int] = []
        self._parse()

    def _sector_at(self, px: float, py: float) -> int:
        if not self._nodes or not self._ssectors or not self._segs:
            return -1
        node_idx = len(self._nodes) - 1
        for _ in range(512):
            if node_idx & 0x8000:
                ss_idx = node_idx & 0x7FFF
                if ss_idx >= len(self._ssectors):
                    return -1
                _cnt, first_seg = self._ssectors[ss_idx]
                if first_seg >= len(self._segs):
                    return -1
                ld_idx, side = self._segs[first_seg]
                if ld_idx >= len(self._linedefs_sides):
                    return -1
                s1, s2 = self._linedefs_sides[ld_idx]
                sd = s2 if (side != 0 and s2 != 0xFFFF) else s1
                if sd >= len(self._sidedefs_sector):
                    return -1
                return self._sidedefs_sector[sd]
            if node_idx >= len(self._nodes):
                return -1
            nx, ny, dx, dy, child_r, child_l = self._nodes[node_idx]
            # DOOM R_PointOnSide: cross = (px - nx) * dy - (py - ny) * dx
            # <= 0 is front (right child), > 0 is back (left child)
            cross = (px - nx) * dy - (py - ny) * dx
            node_idx = child_r if cross <= 0.0 else child_l
        return -1

    def _is_safe_floor(self, x: float, y: float, min_wall_dist: float = 34.0) -> bool:
        sec = self._sector_at(x, y)
        if sec < 0 or sec >= len(self._sector_specials):
            return False
        if self._sector_specials[sec] != 0:
            return False
        if (self._sector_ceils[sec] - self._sector_floors[sec]) < 60:
            return False
        for ax, ay, bx, by in self.solid_walls:
            if max(ax, bx) < x - min_wall_dist or min(ax, bx) > x + min_wall_dist:
                continue
            if max(ay, by) < y - min_wall_dist or min(ay, by) > y + min_wall_dist:
                continue
            if _point_to_seg_dist(x, y, ax, ay, bx, by) < min_wall_dist:
                return False
        return True

    def _has_los(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return True
        shrink = max(0.0, (dist - 10.0) / dist)
        tx, ty = x0 + dx * shrink, y0 + dy * shrink
        min_x, max_x = min(x0, tx), max(x0, tx)
        min_y, max_y = min(y0, ty), max(y0, ty)
        for ax, ay, bx, by in self.solid_walls:
            if max(ax, bx) < min_x or min(ax, bx) > max_x or max(ay, by) < min_y or min(ay, by) > max_y:
                continue
            if _segments_intersect(x0, y0, tx, ty, ax, ay, bx, by):
                return False
        return True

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
        linedefs: list[tuple[int, int, int, int, int]] = []
        things: list[tuple[float, float, float, int]] = []

        for nm, fpos, fsize in lumps[map_idx + 1 : min(len(lumps), map_idx + 14)]:
            if _MAP_MARKER_RE.match(nm):
                break
            if nm == "THINGS":
                for k in range(0, fsize - 9, 10):
                    tx, ty, tang, ttype, _tflags = struct.unpack_from("<hhhhh", data, fpos + k)
                    things.append((float(tx), float(ty), float(tang % 360), int(ttype)))
            elif nm == "VERTEXES":
                for k in range(0, fsize - 3, 4):
                    vx, vy = struct.unpack_from("<hh", data, fpos + k)
                    verts.append((float(vx), float(vy)))
            elif nm == "LINEDEFS":
                for k in range(0, fsize - 13, 14):
                    v1, v2, _flags, special, _tag, s1, s2 = struct.unpack_from("<HHHHHHH", data, fpos + k)
                    linedefs.append((v1, v2, special, s1, s2))
                    self._linedefs_sides.append((s1, s2))
            elif nm == "SIDEDEFS":
                for k in range(0, fsize - 29, 30):
                    (sec_idx,) = struct.unpack_from("<H", data, fpos + k + 28)
                    self._sidedefs_sector.append(int(sec_idx))
            elif nm == "SECTORS":
                for k in range(0, fsize - 25, 26):
                    fh, ch, _ft, _ct, _lt, spec, _tag = struct.unpack_from("<hh8s8shhh", data, fpos + k)
                    self._sector_floors.append(int(fh))
                    self._sector_ceils.append(int(ch))
                    self._sector_specials.append(int(spec))
            elif nm == "SEGS":
                for k in range(0, fsize - 11, 12):
                    _v1, _v2, _ang, ld, side, _ofs = struct.unpack_from("<HHHHHH", data, fpos + k)
                    self._segs.append((int(ld), int(side)))
            elif nm == "SSECTORS":
                for k in range(0, fsize - 3, 4):
                    cnt, first_seg = struct.unpack_from("<HH", data, fpos + k)
                    self._ssectors.append((int(cnt), int(first_seg)))
            elif nm == "NODES":
                for k in range(0, fsize - 27, 28):
                    nx, ny, dx, dy = struct.unpack_from("<hhhh", data, fpos + k)
                    child_r, child_l = struct.unpack_from("<HH", data, fpos + k + 24)
                    self._nodes.append((float(nx), float(ny), float(dx), float(dy), int(child_r), int(child_l)))

        exit_pts: list[tuple[float, float]] = []
        unlocked_doors: list[tuple[float, float, float, float, float, float]] = []
        for v1, v2, special, _s1, s2 in linedefs:
            if v1 >= len(verts) or v2 >= len(verts):
                continue
            ax, ay = verts[v1]
            bx, by = verts[v2]
            if s2 == 0xFFFF:
                self.solid_walls.append((ax, ay, bx, by))
            mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
            if special in EXIT_SPECIALS:
                exit_pts.append((mx, my))
            elif special in UNLOCKED_DOOR_SPECIALS and s2 != 0xFFFF:
                seg_len = math.hypot(bx - ax, by - ay)
                if seg_len >= 56.0:
                    nx = (by - ay) / seg_len
                    ny = -(bx - ax) / seg_len
                    unlocked_doors.append((mx, my, nx, ny, seg_len, float(special)))

        key_pts = [(tx, ty) for tx, ty, _ta, tt in things if tt in KEYCARD_THING_TYPES]
        for kx, ky in key_pts:
            for ang_deg in range(0, 360, 30):
                rad = math.radians(ang_deg)
                for dist in (130.0, 96.0, 170.0):
                    sx = kx - math.cos(rad) * dist
                    sy = ky - math.sin(rad) * dist
                    if self._is_safe_floor(sx, sy, min_wall_dist=32.0) and self._has_los(sx, sy, kx, ky):
                        self.key_vantages.append((sx, sy, float(ang_deg)))
                        break

        # 1. Safe mid-level floor spawn anchors (non-damaging, >96u from keys, >500u from exits)
        for tx, ty, tang, tt in things:
            if tt not in WALKABLE_THING_TYPES:
                continue
            if any(math.hypot(tx - kx, ty - ky) < 96.0 for kx, ky in key_pts):
                continue
            if any(math.hypot(tx - ex, ty - ey) < 500.0 for ex, ey in exit_pts):
                continue
            if not self._is_safe_floor(tx, ty, min_wall_dist=36.0):
                continue
            # Deduplicate dense clusters (< 96u apart)
            if any(math.hypot(tx - sx, ty - sy) < 96.0 for sx, sy, _ in self.safe_spawns):
                continue
            self.safe_spawns.append((tx, ty, tang))

        # 2. `door_switch_micro` anchors: 128-160u in front of real unlocked doors with clear LOS
        for mx, my, nx, ny, _slen, _spec in unlocked_doors:
            if any(math.hypot(mx - ex, my - ey) < 160.0 for ex, ey in exit_pts):
                continue
            for sign in (1.0, -1.0):
                found = False
                for dist in (136.0, 112.0, 160.0):
                    sx = mx + sign * nx * dist
                    sy = my + sign * ny * dist
                    if not self._is_safe_floor(sx, sy, min_wall_dist=34.0):
                        continue
                    if not self._has_los(sx, sy, mx, my):
                        continue
                    # Also check the destination side 72u beyond door is safe walkable floor!
                    bx_dst = mx - sign * nx * 72.0
                    by_dst = my - sign * ny * 72.0
                    if not self._is_safe_floor(bx_dst, by_dst, min_wall_dist=28.0):
                        continue
                    # Face toward the door: vector (-sign*nx, -sign*ny)
                    into_nx = -sign * nx
                    into_ny = -sign * ny
                    face_deg = math.degrees(math.atan2(into_ny, into_nx)) % 360.0
                    self.door_anchors.append((sx, sy, face_deg, mx, my, into_nx, into_ny))
                    found = True
                    break
                if found:
                    break

