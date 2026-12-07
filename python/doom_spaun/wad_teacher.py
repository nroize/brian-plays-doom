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

import heapq
import math
from pathlib import Path
import re
import struct
from typing import Optional
import numpy as np


# Exact 16:10 Hor+ horizontal half-FOV of ViZDoom `RES_320X200`: `atan(1.2) = 50.1944 deg` (`100.39 deg` HFOV)
VIZDOOM_FOV_HALF_RAD: float = math.atan(1.2)

# 4 distinct physically visible interactive linedef categories
UNLOCKED_DOOR_SPECIALS: frozenset[int] = frozenset({1, 31, 117, 118})
LOCKED_DOOR_SPECIALS: frozenset[int] = frozenset({26, 27, 28, 32, 33, 34, 99, 133, 134, 135, 136, 137})
BLUE_KEY_SPECIALS: frozenset[int] = frozenset({26, 32, 99, 133})
YELLOW_KEY_SPECIALS: frozenset[int] = frozenset({27, 34, 136, 137})
RED_KEY_SPECIALS: frozenset[int] = frozenset({28, 33, 134, 135})
SWITCH_SPECIALS: frozenset[int] = frozenset(
    {
        7, 14, 15, 18, 20, 21, 23, 29, 41, 42, 49, 50, 61, 62, 63, 64, 65, 66,
        67, 68, 69, 70, 71, 101, 102, 103, 111, 112, 113, 114, 115, 116, 122,
        123, 127, 131, 132, 138, 139, 140,
    }
)
EXIT_SPECIALS: frozenset[int] = frozenset({11, 51, 52, 124})
PRIMARY_EXIT_SPECIALS: frozenset[int] = frozenset({11, 52})
WALK_TRIGGER_SPECIALS: frozenset[int] = frozenset(
    {
        2, 4, 5, 8, 10, 19, 22, 30, 36, 37, 38, 39, 52, 53, 56, 58, 59, 82, 83,
        84, 86, 88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 100, 105, 106, 108, 109,
        119, 120, 121, 124, 125, 126, 128, 129, 130,
    }
)
TEMP_REPEAT_TAG_SPECIALS: frozenset[int] = frozenset({62, 63, 88, 90, 105, 114, 120, 123})
SHOOT_TRIGGER_SPECIALS: frozenset[int] = frozenset({24, 46, 47})
LIFT_SPECIALS: frozenset[int] = frozenset({10, 21, 62, 88, 120, 121, 122, 123})
STAIR_SPECIALS: frozenset[int] = frozenset({7, 8, 100, 127})
FLOOR_RAISE_SPECIALS: frozenset[int] = frozenset(
    {5, 14, 15, 18, 20, 22, 24, 30, 56, 58, 59, 64, 65, 66, 67, 68, 69, 91, 92, 93, 94, 95, 96, 101, 119, 128, 129, 130, 131, 132, 140}
)
TELEPORT_SPECIALS: frozenset[int] = frozenset({39, 97, 125, 126})
REMOTE_UNLOCK_SPECIALS: frozenset[int] = (
    LIFT_SPECIALS
    | SWITCH_SPECIALS
    | WALK_TRIGGER_SPECIALS
    | SHOOT_TRIGGER_SPECIALS
    | frozenset({2, 4, 29, 46, 61, 63, 86, 90, 99, 103, 105, 108, 111, 114, 115, 116, 133, 134, 135, 136, 137})
) - TELEPORT_SPECIALS - EXIT_SPECIALS
DAMAGING_SECTOR_SPECIALS: frozenset[int] = frozenset({4, 5, 7, 11, 16})
DOOR_AND_SWITCH_SPECIALS: frozenset[int] = (
    UNLOCKED_DOOR_SPECIALS | LOCKED_DOOR_SPECIALS | SWITCH_SPECIALS
)

# Single-player DOOM keycard/skull thing types -> bitmask (Blue=1, Yellow=2, Red=4)
KEY_THING_TO_BIT: dict[int, int] = {5: 1, 40: 1, 6: 2, 39: 2, 13: 4, 38: 4}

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
        self._nav_graph: Optional["WadNavGraph"] = None
        self._parse()

    def get_nav_graph(self) -> "WadNavGraph":
        if self._nav_graph is None:
            self._nav_graph = WadNavGraph(self.wad_path, self.map_name)
        return self._nav_graph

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
        fov_half = VIZDOOM_FOV_HALF_RAD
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
        self._seg_verts: list[tuple[int, int]] = []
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
            # DOOM R_PointOnSide: front (right) side is `dx * node.dy - dy * node.dx >= 0`!
            cross = (px - nx) * dy - (py - ny) * dx
            node_idx = child_r if cross >= 0.0 else child_l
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
                    sv1, sv2, _ang, ld, side, _ofs = struct.unpack_from("<HHHHHH", data, fpos + k)
                    self._segs.append((int(ld), int(side)))
                    self._seg_verts.append((int(sv1), int(sv2)))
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

        # 3. Build polynomial `8V` WAD portal navigation graph (`R3-1`) & geodesic reverse-curriculum spawns
        self.nav_graph: Optional[WadNavGraph] = None
        self.start_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.geodesic_spawns: list[tuple[float, float, float, float, float]] = []  # (x, y, ang, d_goal, d_start)
        self.min_d_goal: float = 0.0
        for tx, ty, tang, tt in things:
            if tt == 1:
                self.start_pos = (tx, ty, tang)
                break
        try:
            self.nav_graph = WadNavGraph(self.wad_path, self.map_name)
            sx0, sy0, _ = self.start_pos
            cand_pts: list[tuple[float, float, float]] = list(self.safe_spawns)
            # Also include safe floor things closer to exit (safe_spawns excludes <500u from exit!)
            for tx, ty, tang, tt in things:
                if tt not in WALKABLE_THING_TYPES:
                    continue
                if any(math.hypot(tx - kx, ty - ky) < 96.0 for kx, ky in key_pts):
                    continue
                if any(math.hypot(tx - ex, ty - ey) < 96.0 for ex, ey in exit_pts):
                    continue
                if not self._is_safe_floor(tx, ty, min_wall_dist=34.0):
                    continue
                if any(math.hypot(tx - cx, ty - cy) < 88.0 for cx, cy, _ in cand_pts):
                    continue
                cand_pts.append((tx, ty, tang))
            # Include portal approach points near exit if exit room has no THINGS
            for nd in self.nav_graph.nodes:
                if nd.kind in ("portal", "waypoint") and self._is_safe_floor(nd.x, nd.y, min_wall_dist=32.0):
                    if any(math.hypot(nd.x - kx, nd.y - ky) < 96.0 for kx, ky in key_pts):
                        continue
                    if any(math.hypot(nd.x - ex, nd.y - ey) < 96.0 for ex, ey in exit_pts):
                        continue
                    if any(math.hypot(nd.x - cx, nd.y - cy) < 110.0 for cx, cy, _ in cand_pts):
                        continue
                    cand_pts.append((nd.x, nd.y, 0.0))

            for cx, cy, cang in cand_pts:
                dg = self.nav_graph.geodesic_dist_to_exit(cx, cy, key_mask=0)
                if math.isfinite(dg) and dg > 48.0:
                    ds = math.hypot(cx - sx0, cy - sy0)
                    # Orient spawn cleanly toward the first path waypoint!
                    wp = self.nav_graph.next_waypoint(cx, cy, key_mask=0)
                    if wp is not None:
                        face = math.degrees(math.atan2(wp[1] - cy, wp[0] - cx)) % 360.0
                    else:
                        face = cang
                    self.geodesic_spawns.append((cx, cy, face, float(dg), float(ds)))
            if self.geodesic_spawns:
                self.geodesic_spawns.sort(key=lambda t: t[3])
                self.min_d_goal = self.geodesic_spawns[0][3]
        except Exception:
            self.nav_graph = None

    def sample_curriculum_spawn(
        self, stage: int, rng: np.random.Generator
    ) -> Optional[tuple[float, float, float, float, float]]:
        """Sample a legally clearable (`key_mask = 0`) geodesic reverse-curriculum spawn for `stage`,
        mixing natural-spawn replays into every stage to prevent catastrophic forgetting of start rooms:
          - Stage 0: `70%` near-exit (`d_goal <= min_d + 350u`), `30%` natural map spawn
          - Stage 1: `60%` final 2-3 rooms (`d_goal <= min_d + 800u`), `40%` natural map spawn
          - Stage 2: `50%` mid-map (`d_goal <= min_d + 1500u`), `50%` natural map spawn
          - Stage 3: `15%` Stages 0-2 replay, `85%` natural map spawn
        Returns `(x, y, face_deg, d_goal, dist_from_start)` or `None` for natural spawn.
        """
        if not self.geodesic_spawns:
            return None
        if stage >= 3:
            if float(rng.random()) >= 0.15:
                return None
            stage = int(rng.integers(0, 3))
        else:
            nat_prob = 0.30 if stage == 0 else (0.40 if stage == 1 else 0.50)
            if float(rng.random()) < nat_prob:
                return None
        band_cap = self.min_d_goal + (350.0 if stage == 0 else (800.0 if stage == 1 else 1500.0))
        cands = [s for s in self.geodesic_spawns if s[3] <= band_cap]
        if not cands:
            cands = self.geodesic_spawns[: max(1, min(6, len(self.geodesic_spawns)))]
        idx = int(rng.integers(0, len(cands)))
        return cands[idx]


# ---------------------------------------------------------------------------
# Offline WAD Sector/Portal Navigation Graph (`R3-1`: Polynomial 8V Dijkstra
# + Monotone Iterative Reachability Relaxation — `< 15 ms` even on 47-tag E1M7!)
# ---------------------------------------------------------------------------

def _special_key_bit(special: int) -> int:
    if special in BLUE_KEY_SPECIALS:
        return 1
    if special in YELLOW_KEY_SPECIALS:
        return 2
    if special in RED_KEY_SPECIALS:
        return 4
    return 0


class NavNode:
    __slots__ = (
        "idx", "x", "y", "sectors", "kind", "interact", "key_bit",
        "trigger_tag", "req_key", "nx", "ny", "is_temp_trigger",
    )

    def __init__(
        self,
        idx: int,
        x: float,
        y: float,
        sectors: tuple[int, ...],
        kind: str = "portal",
        interact: str = "walk",  # "walk" | "use" | "shoot"
        key_bit: int = 0,
        trigger_tag: int = 0,
        req_key: int = 0,
        nx: float = 0.0,
        ny: float = 0.0,
        is_temp_trigger: bool = False,
    ) -> None:
        self.idx = idx
        self.x = x
        self.y = y
        self.sectors = sectors
        self.kind = kind
        self.interact = interact
        self.key_bit = key_bit
        self.trigger_tag = trigger_tag
        self.req_key = req_key
        self.nx = nx
        self.ny = ny
        self.is_temp_trigger = is_temp_trigger


class WadNavGraph:
    """Strictly offline WAD portal-midpoint navigation graph with polynomial `8V` Dijkstra
    and monotone iterative reachability relaxation (`R3-1`).

    Never indexes Dijkstra state by `unlocked_tag_mask` (`2^47` blowup on `E1M7`!):
    instead searches `(node_id, key_mask in 0..7)` (`8V` states, `< 1 ms`) and monotonically
    unlocks progression tags discovered along reachable trigger linedefs (`O(K * V log V)`).
    """

    def __init__(self, wad_path: Path | str, map_name: str):
        self.wad_path = Path(wad_path)
        self.map_name = map_name.upper()
        self.nodes: list[NavNode] = []
        # adj[u] = list of (v, cost, req_key, req_tag, edge_kind)
        self.adj: list[list[tuple[int, float, int, int, str]]] = []
        self.solid_walls: list[tuple[float, float, float, float]] = []
        self.impassable_lines: list[tuple[float, float, float, float]] = []
        self.step_barrier_lines: list[tuple[float, float, float, float]] = []
        self._line_grid: dict[tuple[int, int], list[int]] = {}
        self._barrier_grid: dict[tuple[int, int], list[int]] = {}
        self._grid_cell: float = 256.0
        self._nodes_bsp: list[tuple[float, float, float, float, int, int]] = []
        self._ssectors: list[tuple[int, int]] = []
        self._segs: list[tuple[int, int]] = []
        self._seg_verts: list[tuple[int, int]] = []
        self._linedefs_sides: list[tuple[int, int]] = []
        self._sidedefs_sector: list[int] = []
        self._sector_floors: list[int] = []
        self._sector_ceils: list[int] = []
        self._sector_specials: list[int] = []
        self._sector_tags: list[int] = []
        self._sector_ftex: list[bytes] = []
        self.start_node: int = -1
        self.exit_nodes: list[int] = []
        self.key_nodes: list[int] = []
        self.trigger_nodes_by_tag: dict[int, list[int]] = {}
        self.required_unlock_order: list[tuple[int, int]] = []  # [(tag, trigger_node_idx), ...]
        self.solution_unlocked_tags: set[int] = set()
        self.rev_dist_to_exit: dict[tuple[int, int], float] = {}
        self._sec_to_nodes: dict[int, list[int]] = {}
        self._build()

    def sector_at(self, px: float, py: float) -> int:
        if not self._nodes_bsp or not self._ssectors or not self._segs:
            return -1
        node_idx = len(self._nodes_bsp) - 1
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
            if node_idx >= len(self._nodes_bsp):
                return -1
            nx, ny, dx, dy, child_r, child_l = self._nodes_bsp[node_idx]
            cross = (px - nx) * dy - (py - ny) * dx
            node_idx = child_r if cross >= 0.0 else child_l
        return -1

    def _index_impassable_grid(self) -> None:
        self._line_grid.clear()
        self._barrier_grid.clear()
        inv_c = 1.0 / self._grid_cell
        for idx, (ax, ay, bx, by) in enumerate(self.impassable_lines):
            gx0 = int(math.floor(min(ax, bx) * inv_c))
            gx1 = int(math.floor(max(ax, bx) * inv_c))
            gy0 = int(math.floor(min(ay, by) * inv_c))
            gy1 = int(math.floor(max(ay, by) * inv_c))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self._line_grid.setdefault((gx, gy), []).append(idx)
        for idx, (ax, ay, bx, by) in enumerate(self.step_barrier_lines):
            gx0 = int(math.floor(min(ax, bx) * inv_c))
            gx1 = int(math.floor(max(ax, bx) * inv_c))
            gy0 = int(math.floor(min(ay, by) * inv_c))
            gy1 = int(math.floor(max(ay, by) * inv_c))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self._barrier_grid.setdefault((gx, gy), []).append(idx)

    def has_direct_walk_los(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Strict walking LOS for path lookahead: rejects impassable walls AND >24u cliffs/pits!"""
        if not self.has_walkable_los(x0, y0, x1, y1):
            return False
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return True
        pad = min(14.0, dist * 0.25)
        t0, t1 = pad / dist, 1.0 - pad / dist
        sx0, sy0 = x0 + dx * t0, y0 + dy * t0
        sx1, sy1 = x0 + dx * t1, y0 + dy * t1
        min_x, max_x = min(sx0, sx1), max(sx0, sx1)
        min_y, max_y = min(sy0, sy1), max(sy0, sy1)
        inv_c = 1.0 / self._grid_cell
        gx0, gx1 = int(math.floor(min_x * inv_c)), int(math.floor(max_x * inv_c))
        gy0, gy1 = int(math.floor(min_y * inv_c)), int(math.floor(max_y * inv_c))
        checked: set[int] = set()
        lines = self.step_barrier_lines
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bucket = self._barrier_grid.get((gx, gy))
                if not bucket:
                    continue
                for idx in bucket:
                    if idx in checked:
                        continue
                    checked.add(idx)
                    ax, ay, bx, by = lines[idx]
                    if max(ax, bx) < min_x or min(ax, bx) > max_x or max(ay, by) < min_y or min(ay, by) > max_y:
                        continue
                    if _segments_intersect(sx0, sy0, sx1, sy1, ax, ay, bx, by):
                        return False
        return True

    def has_walkable_los(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return True
        pad = min(14.0, dist * 0.25)
        t0 = pad / dist
        t1 = 1.0 - t0
        sx0, sy0 = x0 + dx * t0, y0 + dy * t0
        sx1, sy1 = x0 + dx * t1, y0 + dy * t1
        min_x, max_x = min(sx0, sx1), max(sx0, sx1)
        min_y, max_y = min(sy0, sy1), max(sy0, sy1)
        inv_c = 1.0 / self._grid_cell
        gx0 = int(math.floor(min_x * inv_c))
        gx1 = int(math.floor(max_x * inv_c))
        gy0 = int(math.floor(min_y * inv_c))
        gy1 = int(math.floor(max_y * inv_c))
        checked: set[int] = set()
        lines = self.impassable_lines
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bucket = self._line_grid.get((gx, gy))
                if not bucket:
                    continue
                for idx in bucket:
                    if idx in checked:
                        continue
                    checked.add(idx)
                    ax, ay, bx, by = lines[idx]
                    if max(ax, bx) < min_x or min(ax, bx) > max_x or max(ay, by) < min_y or min(ay, by) > max_y:
                        continue
                    if _segments_intersect(sx0, sy0, sx1, sy1, ax, ay, bx, by):
                        return False
        return True

    def _add_node(self, node: NavNode) -> int:
        node.idx = len(self.nodes)
        self.nodes.append(node)
        self.adj.append([])
        for s in node.sectors:
            if s >= 0:
                self._sec_to_nodes.setdefault(s, []).append(node.idx)
        return node.idx

    def _add_edge(self, u: int, v: int, cost: float, req_key: int = 0, req_tag: int = 0, kind: str = "walk") -> None:
        if u == v or u < 0 or v < 0:
            return
        self.adj[u].append((v, max(1.0, float(cost)), int(req_key), int(req_tag), kind))

    def _build(self) -> None:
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
        linedefs: list[tuple[int, int, int, int, int, int, int]] = []
        things: list[tuple[float, float, float, int, int]] = []

        for nm, fpos, fsize in lumps[map_idx + 1 : min(len(lumps), map_idx + 14)]:
            if _MAP_MARKER_RE.match(nm):
                break
            if nm == "THINGS":
                for k in range(0, fsize - 9, 10):
                    tx, ty, tang, ttype, tflags = struct.unpack_from("<hhhhh", data, fpos + k)
                    things.append((float(tx), float(ty), float(tang % 360), int(ttype), int(tflags)))
            elif nm == "VERTEXES":
                for k in range(0, fsize - 3, 4):
                    vx, vy = struct.unpack_from("<hh", data, fpos + k)
                    verts.append((float(vx), float(vy)))
            elif nm == "LINEDEFS":
                for k in range(0, fsize - 13, 14):
                    v1, v2, flags, special, tag, s1, s2 = struct.unpack_from("<HHHHHHH", data, fpos + k)
                    linedefs.append((v1, v2, flags, special, tag, s1, s2))
                    self._linedefs_sides.append((s1, s2))
            elif nm == "SIDEDEFS":
                for k in range(0, fsize - 29, 30):
                    (sec_idx,) = struct.unpack_from("<H", data, fpos + k + 28)
                    self._sidedefs_sector.append(int(sec_idx))
            elif nm == "SECTORS":
                for k in range(0, fsize - 25, 26):
                    fh, ch, ftex, _ct, _lt, spec, stag = struct.unpack_from("<hh8s8shhh", data, fpos + k)
                    self._sector_floors.append(int(fh))
                    self._sector_ceils.append(int(ch))
                    self._sector_specials.append(int(spec))
                    self._sector_tags.append(int(stag))
                    self._sector_ftex.append(ftex)
            elif nm == "SEGS":
                for k in range(0, fsize - 11, 12):
                    sv1, sv2, _ang, ld, side, _ofs = struct.unpack_from("<HHHHHH", data, fpos + k)
                    self._segs.append((int(ld), int(side)))
                    self._seg_verts.append((int(sv1), int(sv2)))
            elif nm == "SSECTORS":
                for k in range(0, fsize - 3, 4):
                    cnt, first_seg = struct.unpack_from("<HH", data, fpos + k)
                    self._ssectors.append((int(cnt), int(first_seg)))
            elif nm == "NODES":
                for k in range(0, fsize - 27, 28):
                    nx, ny, dx, dy = struct.unpack_from("<hhhh", data, fpos + k)
                    child_r, child_l = struct.unpack_from("<HH", data, fpos + k + 24)
                    self._nodes_bsp.append((float(nx), float(ny), float(dx), float(dy), int(child_r), int(child_l)))

        n_secs = len(self._sector_floors)
        if n_secs == 0 or not verts:
            return

        # Pre-index: which sectors are manual doors, which tags have triggers, stair tags, and teleport destinations
        sec_manual_door_key: dict[int, int] = {}  # door_sector -> req_key (0=unlocked, 1/2/4=key)
        tag_has_trigger: set[int] = set()
        stair_tags: set[int] = set()
        floor_raise_tags: set[int] = set()
        tag_trigger_is_local_lift: dict[int, list[tuple[float, float]]] = {}
        teleport_dest_by_tag: dict[int, tuple[float, float, int]] = {}
        sec_neighbors_all: dict[int, set[int]] = {}

        for tx, ty, _tang, ttype, tflags in things:
            if tflags & 16:  # Multiplayer-only
                continue
            if ttype == 14:  # Teleport destination
                sec = self.sector_at(tx, ty)
                if 0 <= sec < n_secs and self._sector_tags[sec] > 0:
                    teleport_dest_by_tag[self._sector_tags[sec]] = (tx, ty, sec)

        for v1, v2, flags, special, tag, s1, s2 in linedefs:
            if v1 >= len(verts) or v2 >= len(verts):
                continue
            ax, ay = verts[v1]
            bx, by = verts[v2]
            if s2 == 0xFFFF or (flags & 0x0001):
                self.impassable_lines.append((ax, ay, bx, by))
            if s2 == 0xFFFF:
                self.solid_walls.append((ax, ay, bx, by))
            if tag > 0 and special in REMOTE_UNLOCK_SPECIALS:
                tag_has_trigger.add(tag)
                if special in STAIR_SPECIALS:
                    stair_tags.add(tag)
                if special in FLOOR_RAISE_SPECIALS:
                    floor_raise_tags.add(tag)
                if special in LIFT_SPECIALS:
                    mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
                    tag_trigger_is_local_lift.setdefault(tag, []).append((mx, my))
            if s2 != 0xFFFF and s1 < len(self._sidedefs_sector) and s2 < len(self._sidedefs_sector):
                sa_n, sb_n = self._sidedefs_sector[s1], self._sidedefs_sector[s2]
                if sa_n != sb_n:
                    sec_neighbors_all.setdefault(sa_n, set()).add(sb_n)
                    sec_neighbors_all.setdefault(sb_n, set()).add(sa_n)
            # Manual door linedef marks whichever adjacent sector is closed (`ceil - floor < 56`) as a door sector!
            if (special in UNLOCKED_DOOR_SPECIALS or special in LOCKED_DOOR_SPECIALS) and s2 != 0xFFFF:
                if s1 < len(self._sidedefs_sector) and s2 < len(self._sidedefs_sector):
                    sa_d, sb_d = self._sidedefs_sector[s1], self._sidedefs_sector[s2]
                    rk = _special_key_bit(special)
                    if sb_d < n_secs and (self._sector_ceils[sb_d] - self._sector_floors[sb_d] < 56):
                        sec_manual_door_key[sb_d] = max(sec_manual_door_key.get(sb_d, 0), rk)
                    elif sa_d < n_secs and (self._sector_ceils[sa_d] - self._sector_floors[sa_d] < 56):
                        sec_manual_door_key[sa_d] = max(sec_manual_door_key.get(sa_d, 0), rk)
                    else:
                        sec_manual_door_key[sb_d] = max(sec_manual_door_key.get(sb_d, 0), rk)

        # Track sectors whose tag is actually triggered by a remote linedef (plus DOOM stair-builder chains!)
        tagged_dynamic_secs: dict[int, int] = {}  # sec_idx -> effective unlock tag
        for s_idx in range(n_secs):
            st = self._sector_tags[s_idx]
            if st > 0 and st in tag_has_trigger:
                tagged_dynamic_secs[s_idx] = st
                if st in stair_tags:
                    # Propagate DOOM stair builder along adjacent sectors sharing `floor_tex`!
                    ftex = self._sector_ftex[s_idx]
                    q_st = [s_idx]
                    seen_st = {s_idx}
                    while q_st:
                        cur_s = q_st.pop()
                        for nb_s in sec_neighbors_all.get(cur_s, ()):
                            if nb_s not in seen_st and self._sector_ftex[nb_s] == ftex:
                                seen_st.add(nb_s)
                                tagged_dynamic_secs.setdefault(nb_s, st)
                                q_st.append(nb_s)

        # Compute raised target floor for floor-raise bridge sectors (`sp in FLOOR_RAISE_SPECIALS`, e.g. E1M4 sec 52!)
        raised_bridge_target_h: dict[int, int] = {}
        for s_idx, eff_tag in tagged_dynamic_secs.items():
            if eff_tag in floor_raise_tags and eff_tag not in stair_tags:
                f0 = self._sector_floors[s_idx]
                higher_nbrs = [self._sector_floors[nb] for nb in sec_neighbors_all.get(s_idx, ()) if nb < n_secs and self._sector_floors[nb] > f0 + 24]
                if higher_nbrs:
                    raised_bridge_target_h[s_idx] = min(higher_nbrs)

        # Populate static step_barrier_lines ONLY for permanent >24u cliffs/pits (excluding doors & dynamic lifts/bridges!)
        for v1, v2, flags, special, _tag, s1, s2 in linedefs:
            if s2 == 0xFFFF or (flags & 0x0001) or special != 0:
                continue
            if v1 >= len(verts) or v2 >= len(verts) or s1 >= len(self._sidedefs_sector) or s2 >= len(self._sidedefs_sector):
                continue
            sa_n, sb_n = self._sidedefs_sector[s1], self._sidedefs_sector[s2]
            if sa_n == sb_n or sa_n >= n_secs or sb_n >= n_secs:
                continue
            if (sa_n in tagged_dynamic_secs) or (sb_n in tagged_dynamic_secs) or (sa_n in sec_manual_door_key) or (sb_n in sec_manual_door_key):
                continue
            fa_n, ca_n = self._sector_floors[sa_n], self._sector_ceils[sa_n]
            fb_n, cb_n = self._sector_floors[sb_n], self._sector_ceils[sb_n]
            if abs(fa_n - fb_n) > 24 or (min(ca_n, cb_n) - max(fa_n, fb_n) < 56):
                self.step_barrier_lines.append((verts[v1][0], verts[v1][1], verts[v2][0], verts[v2][1]))
        self._index_impassable_grid()

        # 1. Create Portal Nodes along traversable 2-sided linedefs (deduplicated per sector pair!)
        portal_links: list[tuple[int, int, int, int, int, str]] = []
        teleport_sources: list[tuple[int, int]] = []  # (node_idx, dest_tag)
        seen_open_portals: dict[tuple[int, int], list[tuple[float, float]]] = {}

        for v1, v2, flags, special, tag, s1, s2 in linedefs:
            if v1 >= len(verts) or v2 >= len(verts):
                continue
            if s1 >= len(self._sidedefs_sector):
                continue
            sec_a = self._sidedefs_sector[s1]
            ax, ay = verts[v1]
            bx, by = verts[v2]
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 1e-3:
                continue
            # DOOM front normal (right-hand normal of v1 -> v2) points INTO front sector `sec_a`!
            nx = (by - ay) / seg_len
            ny = -(bx - ax) / seg_len
            mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)

            # Primary exit linedef (1-sided switch or 2-sided walkover)
            if special in PRIMARY_EXIT_SPECIALS:
                ex_x = mx + nx * 24.0
                ex_y = my + ny * 24.0
                esec = self.sector_at(ex_x, ex_y)
                if esec < 0:
                    esec = sec_a
                interact = "walk" if special in WALK_TRIGGER_SPECIALS else "use"
                nid = self._add_node(
                    NavNode(-1, ex_x, ex_y, (esec,), kind="exit", interact=interact, nx=-nx, ny=-ny)
                )
                self.exit_nodes.append(nid)
                if s2 == 0xFFFF:
                    continue

            # Remote trigger linedef (switch, walkover, or shoot-switch with tag > 0)
            if tag > 0 and special in REMOTE_UNLOCK_SPECIALS:
                if special in WALK_TRIGGER_SPECIALS:
                    interact = "walk"
                    tx_p, ty_p = mx, my  # Walk-over triggers sit right on the linedef so crossing them activates!
                elif special in SHOOT_TRIGGER_SPECIALS:
                    interact = "shoot"
                    tx_p, ty_p = mx + nx * 24.0, my + ny * 24.0
                else:
                    interact = "use"
                    tx_p, ty_p = mx + nx * 24.0, my + ny * 24.0
                tsec = self.sector_at(tx_p, ty_p)
                if tsec < 0:
                    tsec = sec_a
                rk = _special_key_bit(special)
                t_secs = (sec_a, self._sidedefs_sector[s2]) if (interact == "walk" and s2 != 0xFFFF and s2 < len(self._sidedefs_sector)) else (tsec,)
                tid = self._add_node(
                    NavNode(
                        -1, tx_p, ty_p, t_secs, kind="trigger", interact=interact,
                        trigger_tag=tag, req_key=rk, nx=-nx, ny=-ny,
                        is_temp_trigger=(special in TEMP_REPEAT_TAG_SPECIALS),
                    )
                )
                self.trigger_nodes_by_tag.setdefault(tag, []).append(tid)

            # Skip 1-sided, impassable, or hairline (<12u) trims (allow curved multi-segment doorways!)
            if s2 == 0xFFFF or s2 >= len(self._sidedefs_sector) or (flags & 0x0001) or seg_len < 12.0:
                continue
            sec_b = self._sidedefs_sector[s2]
            if sec_a == sec_b or sec_a >= n_secs or sec_b >= n_secs:
                continue

            fa, ca = self._sector_floors[sec_a], self._sector_ceils[sec_a]
            fb, cb = self._sector_floors[sec_b], self._sector_ceils[sec_b]
            ta = tagged_dynamic_secs.get(sec_a, self._sector_tags[sec_a])
            tb = tagged_dynamic_secs.get(sec_b, self._sector_tags[sec_b])

            is_door_a = sec_a in sec_manual_door_key
            is_door_b = sec_b in sec_manual_door_key
            is_dyn_a = sec_a in tagged_dynamic_secs
            is_dyn_b = sec_b in tagged_dynamic_secs

            # Determine traversability in A -> B and B -> A
            # If a sector is a raising bridge (`raised_bridge_target_h`), do NOT connect it via a static
            # free edge to a lower pit below its raised height (once raised, that edge becomes a +64u wall!)
            headroom = min(ca, cb) - max(fa, fb)
            low_pit_to_bridge_ab = (sec_b in raised_bridge_target_h) and (fa < raised_bridge_target_h[sec_b] - 24)
            low_pit_to_bridge_ba = (sec_a in raised_bridge_target_h) and (fb < raised_bridge_target_h[sec_a] - 24)
            # Never treat a sheer >48u drop into a damaging slime pit (e.g. E1M3 sec 47 -> sec 48) as a free walk edge!
            drop_slime_ab = (
                (fa - fb > 48)
                and (self._sector_specials[sec_b] in DAMAGING_SECTOR_SPECIALS)
                and (self._sector_specials[sec_a] not in DAMAGING_SECTOR_SPECIALS)
            )
            drop_slime_ba = (
                (fb - fa > 48)
                and (self._sector_specials[sec_a] in DAMAGING_SECTOR_SPECIALS)
                and (self._sector_specials[sec_b] not in DAMAGING_SECTOR_SPECIALS)
            )
            normal_ab = (fb - fa <= 24) and (headroom >= 56) and (not low_pit_to_bridge_ab) and (not drop_slime_ab)
            normal_ba = (fa - fb <= 24) and (headroom >= 56) and (not low_pit_to_bridge_ba) and (not drop_slime_ba)

            req_key_ab, req_tag_ab, kind_ab = 0, 0, ""
            req_key_ba, req_tag_ba, kind_ba = 0, 0, ""

            if normal_ab:
                kind_ab = "walk"
            elif is_door_b:
                req_key_ab = sec_manual_door_key[sec_b]
                kind_ab = "locked_door" if req_key_ab else "door"
            elif is_door_a and (fb - fa <= 24):
                kind_ab = "walk"
            elif is_dyn_b and not low_pit_to_bridge_ab:
                local_lifts = tag_trigger_is_local_lift.get(tb, [])
                if any(math.hypot(mx - lx, my - ly) < 192.0 for lx, ly in local_lifts):
                    kind_ab = "lift"
                else:
                    req_tag_ab = tb
                    kind_ab = "tagged_portal"
            elif is_dyn_a and not low_pit_to_bridge_ab:
                local_lifts = tag_trigger_is_local_lift.get(ta, [])
                if any(math.hypot(mx - lx, my - ly) < 192.0 for lx, ly in local_lifts):
                    kind_ab = "lift"
                else:
                    req_tag_ab = ta
                    kind_ab = "tagged_portal"

            if normal_ba:
                kind_ba = "walk"
            elif is_door_a:
                req_key_ba = sec_manual_door_key[sec_a]
                kind_ba = "locked_door" if req_key_ba else "door"
            elif is_door_b and (fa - fb <= 24):
                kind_ba = "walk"
            elif is_dyn_a and not low_pit_to_bridge_ba:
                local_lifts = tag_trigger_is_local_lift.get(ta, [])
                if any(math.hypot(mx - lx, my - ly) < 192.0 for lx, ly in local_lifts):
                    kind_ba = "lift"
                else:
                    req_tag_ba = ta
                    kind_ba = "tagged_portal"
            elif is_dyn_b and not low_pit_to_bridge_ba:
                local_lifts = tag_trigger_is_local_lift.get(tb, [])
                if any(math.hypot(mx - lx, my - ly) < 192.0 for lx, ly in local_lifts):
                    kind_ba = "lift"
                else:
                    req_tag_ba = tb
                    kind_ba = "tagged_portal"

            if not kind_ab and not kind_ba and special not in TELEPORT_SPECIALS:
                continue

            # Sample 1 midpoint (or up to 3 points for very wide open portals > 220u)
            ts = (0.25, 0.50, 0.75) if (seg_len > 220.0 and kind_ab == "walk" and kind_ba == "walk") else (0.50,)
            for t in ts:
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                is_door_edge = kind_ab in ("door", "locked_door") or kind_ba in ("door", "locked_door")
                is_lift_edge = kind_ab == "lift" or kind_ba == "lift"
                nd_kind = "door" if is_door_edge else ("lift" if is_lift_edge else "portal")
                nd_inter = "use" if (is_door_edge or is_lift_edge) else "walk"
                # Create two directed side nodes (`+14u` in sec_a, `-14u` in sec_b) ONLY when portal is
                # asymmetric / gated; for symmetric open portals a single shared midpoint node is ideal!
                if (
                    kind_ab == "walk"
                    and kind_ba == "walk"
                    and req_key_ab == 0
                    and req_tag_ab == 0
                    and req_key_ba == 0
                    and req_tag_ba == 0
                ):
                    spair = (sec_a, sec_b) if sec_a < sec_b else (sec_b, sec_a)
                    prev_pts = seen_open_portals.get(spair, [])
                    if special not in TELEPORT_SPECIALS and any(math.hypot(px - ox, py - oy) < 128.0 for ox, oy in prev_pts):
                        continue
                    seen_open_portals.setdefault(spair, []).append((px, py))
                    nid = self._add_node(NavNode(-1, px, py, (sec_a, sec_b), kind="portal", interact="walk"))
                    if special in TELEPORT_SPECIALS and tag in teleport_dest_by_tag:
                        teleport_sources.append((nid, tag))
                else:
                    na = self._add_node(
                        NavNode(-1, px + nx * 8.0, py + ny * 8.0, (sec_a,), kind=nd_kind, interact=nd_inter, nx=-nx, ny=-ny)
                    )
                    nb = self._add_node(
                        NavNode(-1, px - nx * 8.0, py - ny * 8.0, (sec_b,), kind=nd_kind, interact=nd_inter, nx=nx, ny=ny)
                    )
                    if kind_ab:
                        portal_links.append((na, nb, 0, req_key_ab, req_tag_ab, kind_ab))
                    if kind_ba:
                        portal_links.append((nb, na, 0, req_key_ba, req_tag_ba, kind_ba))
                    if special in TELEPORT_SPECIALS and tag in teleport_dest_by_tag:
                        teleport_sources.append((na, tag))

        # 2. Add Start, Keycard, Teleport Destination, and Safe Interior Waypoint Nodes from THINGS
        tp_dest_nodes: dict[int, int] = {}
        for t_tag, (dx, dy, dsec) in teleport_dest_by_tag.items():
            tp_dest_nodes[t_tag] = self._add_node(NavNode(-1, dx, dy, (dsec,), kind="teleport_dst", interact="walk"))

        for tx, ty, _tang, ttype, tflags in things:
            if tflags & 16:  # Multiplayer-only
                continue
            sec = self.sector_at(tx, ty)
            if sec < 0 or sec >= n_secs:
                continue
            if ttype == 1 and self.start_node < 0:
                self.start_node = self._add_node(NavNode(-1, tx, ty, (sec,), kind="start", interact="walk"))
            elif ttype in KEY_THING_TO_BIT:
                kbit = KEY_THING_TO_BIT[ttype]
                kid = self._add_node(NavNode(-1, tx, ty, (sec,), kind="key", interact="walk", key_bit=kbit))
                self.key_nodes.append(kid)
            elif ttype in WALKABLE_THING_TYPES:
                # Sparse interior waypoints for large / L-shaped rooms (deduplicated within 110u in same sector)
                existing = self._sec_to_nodes.get(sec, [])
                if not any(math.hypot(tx - self.nodes[i].x, ty - self.nodes[i].y) < 110.0 for i in existing):
                    self._add_node(NavNode(-1, tx, ty, (sec,), kind="waypoint", interact="walk"))

        # 2b. Add convex BSP subsector centroids as corner waypoints so non-convex L/U-shaped sectors
        #     always have clean LOS-chained paths around hallway corners & pillars!
        for cnt, first_seg in self._ssectors:
            if cnt <= 0 or first_seg + cnt > len(self._segs):
                continue
            ld0, side0 = self._segs[first_seg]
            if ld0 >= len(self._linedefs_sides):
                continue
            s1_0, s2_0 = self._linedefs_sides[ld0]
            sd0 = s2_0 if (side0 != 0 and s2_0 != 0xFFFF) else s1_0
            if sd0 >= len(self._sidedefs_sector):
                continue
            sec = self._sidedefs_sector[sd0]
            if sec < 0 or sec >= n_secs:
                continue
            if (self._sector_ceils[sec] - self._sector_floors[sec]) < 56 and sec not in tagged_dynamic_secs:
                continue
            if sec not in self._sec_to_nodes:
                continue
            pts_x, pts_y = 0.0, 0.0
            n_v = 0
            for si in range(first_seg, first_seg + cnt):
                sv1, sv2 = self._seg_verts[si]
                if sv1 < len(verts):
                    pts_x += verts[sv1][0]
                    pts_y += verts[sv1][1]
                    n_v += 1
                if sv2 < len(verts):
                    pts_x += verts[sv2][0]
                    pts_y += verts[sv2][1]
                    n_v += 1
            if n_v == 0:
                continue
            cx, cy = pts_x / n_v, pts_y / n_v
            if self.sector_at(cx, cy) != sec:
                continue
            existing = self._sec_to_nodes.get(sec, [])
            # Deduplicate subsector centroids only against other interior waypoints (never let cliff-rim portals
            # suppress safe mid-walkway centroids around pits like E1M3 sec 47!)
            if not any(
                math.hypot(cx - self.nodes[i].x, cy - self.nodes[i].y)
                < (92.0 if self.nodes[i].kind == "waypoint" else 48.0)
                for i in existing
            ):
                self._add_node(NavNode(-1, cx, cy, (sec,), kind="waypoint", interact="walk"))

        # 3. Connect directed portal links & teleporters (strongly penalize entering damaging slime!)
        for u, v, _, rk, rt, ekind in portal_links:
            base_c = 42.0 if ekind in ("door", "locked_door", "lift") else 28.0
            v_slime = any(0 <= s < n_secs and self._sector_specials[s] in DAMAGING_SECTOR_SPECIALS for s in self.nodes[v].sectors)
            u_slime = any(0 <= s < n_secs and self._sector_specials[s] in DAMAGING_SECTOR_SPECIALS for s in self.nodes[u].sectors)
            if v_slime and not u_slime:
                base_c += 600.0
            self._add_edge(u, v, base_c, req_key=rk, req_tag=rt, kind=ekind)
        for src_n, t_tag in teleport_sources:
            dst_n = tp_dest_nodes.get(t_tag)
            if dst_n is not None:
                self._add_edge(src_n, dst_n, 40.0, kind="teleport")

        # 4. Connect intra-sector nodes cleanly (every node links to its closest LOS-visible peers in the sector!)
        for sec, nids in self._sec_to_nodes.items():
            if len(nids) < 2:
                continue
            is_slime = self._sector_specials[sec] in DAMAGING_SECTOR_SPECIALS
            slime_mult = 12.0 if is_slime else 1.0
            is_dyn_or_door = (sec in sec_manual_door_key) or (sec in tagged_dynamic_secs)
            added_pairs: set[tuple[int, int]] = set()
            for u in nids:
                nu = self.nodes[u]
                sec_fl = self._sector_floors[sec]
                dists = [(math.hypot(nu.x - self.nodes[v].x, nu.y - self.nodes[v].y), v) for v in nids if v != u]
                dists.sort(key=lambda t: t[0])
                added = 0
                for d, v in dists:
                    nv = self.nodes[v]
                    if not (is_dyn_or_door or d < 36.0 or self.has_direct_walk_los(nu.x, nu.y, nv.x, nv.y)):
                        continue
                    # Never shortcut across a deep >48u chasm/pit or >24u tall wall (e.g. E1M3 sec 48),
                    # checking every ~28u along the centerline (without widening past narrow 32u catwalks like E1M4 sec 48!).
                    if (not is_dyn_or_door) and d >= 44.0:
                        pit_crossed = False
                        n_chk = max(3, int(d // 28.0))
                        for ci in range(1, n_chk):
                            frac = ci / float(n_chk)
                            mx_s = nu.x + frac * (nv.x - nu.x)
                            my_s = nu.y + frac * (nv.y - nu.y)
                            sm = self.sector_at(mx_s, my_s)
                            if 0 <= sm < n_secs and sm != sec:
                                fl_m = self._sector_floors[sm]
                                if (sec_fl - fl_m > 48) or (fl_m - sec_fl > 24):
                                    pit_crossed = True
                                    break
                        if pit_crossed:
                            continue
                    pair = (u, v) if u < v else (v, u)
                    if pair not in added_pairs:
                        added_pairs.add(pair)
                        cost = max(12.0, d) * slime_mult
                        self._add_edge(u, v, cost, kind="walk")
                        self._add_edge(v, u, cost, kind="walk")
                    added += 1
                    if added >= 14:
                        break

        # 4b. DOOM keycard pickup radius (`16u` player + `20u` key = `36u`): allow grabbing a keycard
        #     sitting on an elevated <=48u console/pedestal (e.g. DOOM1 E1M7 Blue Key on 32u sector 76)
        #     from an adjacent walkable floor node without climbing the pedestal!
        for kid in self.key_nodes:
            kn = self.nodes[kid]
            if not kn.sectors:
                continue
            k_fl = self._sector_floors[kn.sectors[0]]
            for u, nu in enumerate(self.nodes):
                if u == kid or not nu.sectors:
                    continue
                if kn.sectors[0] in nu.sectors:
                    continue
                d_hk = math.hypot(nu.x - kn.x, nu.y - kn.y)
                if d_hk > 36.0:
                    continue
                u_fl = self._sector_floors[nu.sectors[0]]
                if 0 < (k_fl - u_fl) <= 48 and self.has_walkable_los(nu.x, nu.y, kn.x, kn.y):
                    cost_k = max(16.0, d_hk)
                    self._add_edge(u, kid, cost_k, kind="walk")
                    self._add_edge(kid, u, cost_k, kind="walk")

        # 5. Run polynomial `8V` Dijkstra + Monotone Iterative Reachability Relaxation (`R3-1`!)
        self._solve_monotone_reachability()

    def _dijkstra_8v_forward(
        self, start_node: int, start_key_mask: int, unlocked_tags: set[int]
    ) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], tuple[int, int]]]:
        """Fast `8V` Dijkstra over `(node_id, key_mask in 0..7)` — strictly O(8V log(8V)), < 1 ms!"""
        init_km = start_key_mask | self.nodes[start_node].key_bit
        dist: dict[tuple[int, int], float] = {(start_node, init_km): 0.0}
        prev: dict[tuple[int, int], tuple[int, int]] = {}
        pq: list[tuple[float, int, int]] = [(0.0, start_node, init_km)]

        while pq:
            d, u, km = heapq.heappop(pq)
            if d > dist.get((u, km), float("inf")):
                continue
            for v, cost, rk, rt, _ek in self.adj[u]:
                if rk and (km & rk) != rk:
                    continue
                if rt and (rt not in unlocked_tags):
                    continue
                nkm = km | self.nodes[v].key_bit
                nd = d + cost
                st = (v, nkm)
                if nd < dist.get(st, float("inf")):
                    dist[st] = nd
                    prev[st] = (u, km)
                    heapq.heappush(pq, (nd, v, nkm))
        return dist, prev

    def _dijkstra_8v_reverse_to_targets(
        self, target_nodes: list[int], unlocked_tags: set[int]
    ) -> dict[tuple[int, int], float]:
        """Reverse `8V` Dijkstra from `target_nodes` across all `key_mask in 0..7`."""
        n_v = len(self.nodes)
        rev_adj: list[list[tuple[int, float, int, int]]] = [[] for _ in range(n_v)]
        for u in range(n_v):
            for v, cost, rk, rt, _ek in self.adj[u]:
                if rt and (rt not in unlocked_tags):
                    continue
                rev_adj[v].append((u, cost, rk, rt))

        dist: dict[tuple[int, int], float] = {}
        pq: list[tuple[float, int, int]] = []
        for t in target_nodes:
            for km in range(8):
                dist[(t, km)] = 0.0
                heapq.heappush(pq, (0.0, t, km))

        while pq:
            d, v, km_after = heapq.heappop(pq)
            if d > dist.get((v, km_after), float("inf")):
                continue
            v_kbit = self.nodes[v].key_bit
            # Predecessor states `(u, km_before)` that transition into `(v, km_after)`
            km_candidates = [km_after]
            if v_kbit and (km_after & v_kbit):
                km_candidates.append(km_after & ~v_kbit)
            for u, cost, rk, _rt in rev_adj[v]:
                for km_b in km_candidates:
                    if rk and (km_b & rk) != rk:
                        continue
                    if (km_b | v_kbit) != km_after:
                        continue
                    nd = d + cost
                    st = (u, km_b)
                    if nd < dist.get(st, float("inf")):
                        dist[st] = nd
                        heapq.heappush(pq, (nd, u, km_b))
        return dist

    def _solve_monotone_reachability(self) -> None:
        """Polynomial `O(K * V log V)` monotone reachability relaxation (`R3-1`).
        Never enumerates `2^K` tag subsets (`E1M7` has 47 tags!).
        """
        if self.start_node < 0 or not self.exit_nodes:
            return

        # Identify which tags actually gate at least one edge in the graph
        gated_tags: set[int] = set()
        for edges in self.adj:
            for _v, _c, _rk, rt, _ek in edges:
                if rt > 0:
                    gated_tags.add(rt)

        unlocked: set[int] = set()
        order: list[tuple[int, int]] = []
        max_passes = len(gated_tags) + 2

        for _ in range(max_passes):
            dist, _prev = self._dijkstra_8v_forward(self.start_node, 0, unlocked)
            # Check if any primary exit is now reachable!
            exit_reached = any((ex, km) in dist for ex in self.exit_nodes for km in range(8))
            if exit_reached:
                break
            # Find nearest newly reachable trigger node whose tag gates a still-locked portal
            best_trig: Optional[tuple[float, int, int]] = None  # (d, tag, trig_node_idx)
            for t_tag in gated_tags:
                if t_tag in unlocked:
                    continue
                for tn in self.trigger_nodes_by_tag.get(t_tag, []):
                    req_k = self.nodes[tn].req_key
                    for km in range(8):
                        if req_k and (km & req_k) != req_k:
                            continue
                        d = dist.get((tn, km))
                        if d is not None and (best_trig is None or d < best_trig[0]):
                            best_trig = (d, t_tag, tn)
            if best_trig is None:
                break
            _, new_tag, trig_idx = best_trig
            unlocked.add(new_tag)
            order.append((new_tag, trig_idx))

        # Prune `order` down to ONLY tags actually traversed on the shortest path to the exit
        # (recursively including tags needed to reach those triggers — eliminates 90% of optional secret detours!).
        dist_final, prev_final = self._dijkstra_8v_forward(self.start_node, 0, unlocked)
        best_ex: Optional[tuple[float, int, int]] = None
        for ex in self.exit_nodes:
            for km in range(8):
                d = dist_final.get((ex, km))
                if d is not None and (best_ex is None or d < best_ex[0]):
                    best_ex = (d, ex, km)

        if best_ex is not None and order:
            # Map (u, v) -> minimal req_tag on edge u->v
            edge_tag: dict[tuple[int, int], int] = {}
            for u_i, edges in enumerate(self.adj):
                for v_i, _c, _rk, rt, _ek in edges:
                    prev_rt = edge_tag.get((u_i, v_i))
                    if prev_rt is None or (prev_rt > 0 and rt == 0):
                        edge_tag[(u_i, v_i)] = rt

            needed_tags: set[int] = set()
            tag_to_trig = {t: tn for t, tn in order}
            frontier_goals: list[tuple[int, int]] = [(best_ex[1], best_ex[2])]
            visited_goals: set[tuple[int, int]] = set()
            while frontier_goals:
                cur_st = frontier_goals.pop()
                if cur_st in visited_goals:
                    continue
                visited_goals.add(cur_st)
                seen_p: set[tuple[int, int]] = set()
                while cur_st not in seen_p:
                    seen_p.add(cur_st)
                    p_st = prev_final.get(cur_st)
                    if p_st is None:
                        break
                    rt = edge_tag.get((p_st[0], cur_st[0]), 0)
                    if rt > 0 and rt not in needed_tags:
                        needed_tags.add(rt)
                        tn = tag_to_trig.get(rt)
                        if tn is not None:
                            best_tn = None
                            for km in range(8):
                                d_t = dist_final.get((tn, km))
                                if d_t is not None and (best_tn is None or d_t < best_tn[0]):
                                    best_tn = (d_t, tn, km)
                            if best_tn is not None:
                                frontier_goals.append((best_tn[1], best_tn[2]))
                    cur_st = p_st
            order = [(t, tn) for t, tn in order if t in needed_tags]
            unlocked = {t for t, _ in order}

        self.solution_unlocked_tags = unlocked
        self.required_unlock_order = order
        self.rev_dist_to_exit = self._dijkstra_8v_reverse_to_targets(self.exit_nodes, unlocked)

    def is_damaging_pos(self, x: float, y: float) -> bool:
        sec = self.sector_at(x, y)
        return 0 <= sec < len(self._sector_specials) and (self._sector_specials[sec] in DAMAGING_SECTOR_SPECIALS)

    def is_lethal_slime_drop(self, x: float, y: float, tx: float, ty: float) -> bool:
        """True if `(tx, ty)` drops >48u below `(x, y)` into a damaging nukage/slime pit (e.g. E1M3 inescapable pit!)."""
        s0 = self.sector_at(x, y)
        s1 = self.sector_at(tx, ty)
        if s0 < 0 or s1 < 0 or s0 >= len(self._sector_floors) or s1 >= len(self._sector_floors):
            return False
        if self._sector_specials[s1] not in DAMAGING_SECTOR_SPECIALS:
            return False
        return (self._sector_floors[s0] - self._sector_floors[s1]) > 48

    def near_lethal_drop(self, x: float, y: float) -> bool:
        """True if a lethal >48u damaging slime drop lies within 56u in any of 8 compass directions."""
        if self.is_damaging_pos(x, y):
            return False
        for r in (28.0, 56.0):
            for dx, dy in (
                (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r),
                (r * 0.707, r * 0.707), (-r * 0.707, r * 0.707),
                (r * 0.707, -r * 0.707), (-r * 0.707, -r * 0.707),
            ):
                if self.is_lethal_slime_drop(x, y, x + dx, y + dy):
                    return True
        return False

    def floor_at_node(self, nd: NavNode) -> int:
        if not nd.sectors:
            return 0
        s = nd.sectors[0]
        return self._sector_floors[s] if 0 <= s < len(self._sector_floors) else 0

    def is_tagged_node(self, nd: NavNode) -> bool:
        return any(0 <= s < len(self._sector_tags) and self._sector_tags[s] > 0 for s in nd.sectors)

    def nearest_node(self, x: float, y: float, require_exit_path: bool = False) -> int:
        if not self.nodes:
            return -1
        sec = self.sector_at(x, y)

        def _is_valid(nid: int) -> bool:
            if not require_exit_path:
                return True
            if not self.adj[nid]:
                return False
            if self.rev_dist_to_exit:
                return any((nid, km) in self.rev_dist_to_exit for km in range(8))
            return True

        best = -1
        best_d = float("inf")
        # 1. Prefer valid node in same sector with direct walkable LOS
        for nid in self._sec_to_nodes.get(sec, []):
            if not _is_valid(nid):
                continue
            nd = self.nodes[nid]
            d = math.hypot(nd.x - x, nd.y - y)
            if d < best_d and (d < 48.0 or self.has_walkable_los(x, y, nd.x, nd.y)):
                best_d = d
                best = nid
        if best >= 0:
            return best
        # 2. Fallback: nearest valid node with direct walkable LOS globally
        for nd in self.nodes:
            if not _is_valid(nd.idx):
                continue
            d = math.hypot(nd.x - x, nd.y - y)
            if d < best_d and (d < 64.0 or self.has_direct_walk_los(x, y, nd.x, nd.y)):
                best_d = d
                best = nd.idx
        if best >= 0:
            return best
        # 3. Relax cliff check
        for nd in self.nodes:
            if not _is_valid(nd.idx):
                continue
            d = math.hypot(nd.x - x, nd.y - y)
            if d < best_d and self.has_walkable_los(x, y, nd.x, nd.y):
                best_d = d
                best = nd.idx
        if best >= 0:
            return best
        # 4. Last resort: nearest valid node by Euclidean distance
        valid_ids = [nd.idx for nd in self.nodes if _is_valid(nd.idx)] or list(range(len(self.nodes)))
        return min(valid_ids, key=lambda i: math.hypot(self.nodes[i].x - x, self.nodes[i].y - y))

    def geodesic_dist_to_exit(self, x: float, y: float, key_mask: int = 0) -> float:
        nid = self.nearest_node(x, y, require_exit_path=False)
        if nid < 0:
            return float("inf")
        nd = self.nodes[nid]
        d_edge = math.hypot(nd.x - x, nd.y - y)
        d_rem = self.rev_dist_to_exit.get((nid, key_mask | nd.key_bit), float("inf"))
        return d_edge + d_rem

    def plan_path(
        self, x: float, y: float, key_mask: int = 0, activated_tags: Optional[set[int]] = None
    ) -> list[NavNode]:
        """Compute shortest-path sequence of `NavNode`s from `(x, y, key_mask)` to next progression goal
        (either an unactivated required remote trigger or the primary level exit)."""
        if not self.nodes or not self.exit_nodes:
            return []
        src = self.nearest_node(x, y, require_exit_path=True)
        if src < 0:
            return []
        active = set(activated_tags) if activated_tags is not None else set()

        # Check if exit is directly reachable with currently activated tags
        dist, prev = self._dijkstra_8v_forward(src, key_mask, active)
        best_goal: Optional[tuple[float, int, int]] = None
        for ex in self.exit_nodes:
            for km in range(8):
                d = dist.get((ex, km))
                if d is not None and (best_goal is None or d < best_goal[0]):
                    best_goal = (d, ex, km)

        # Otherwise route to the first reachable unactivated required progression trigger
        # (preferring the safe monotone-reachability `trig_idx`, falling back to any reachable trigger for `req_tag`!)
        if best_goal is None:
            for req_tag, trig_idx in self.required_unlock_order:
                if req_tag in active:
                    continue
                req_k = self.nodes[trig_idx].req_key
                for km in range(8):
                    if req_k and (km & req_k) != req_k:
                        continue
                    d = dist.get((trig_idx, km))
                    if d is not None and (best_goal is None or d < best_goal[0]):
                        best_goal = (d, trig_idx, km)
                if best_goal is None:
                    for tid in self.trigger_nodes_by_tag.get(req_tag, ()):
                        rk2 = self.nodes[tid].req_key
                        for km in range(8):
                            if rk2 and (km & rk2) != rk2:
                                continue
                            d = dist.get((tid, km))
                            if d is not None and (best_goal is None or d < best_goal[0]):
                                best_goal = (d, tid, km)
                if best_goal is not None:
                    break

        # Final fallback: route with full `solution_unlocked_tags` so teacher keeps moving
        if best_goal is None and self.solution_unlocked_tags:
            dist, prev = self._dijkstra_8v_forward(src, key_mask, self.solution_unlocked_tags)
            for ex in self.exit_nodes:
                for km in range(8):
                    d = dist.get((ex, km))
                    if d is not None and (best_goal is None or d < best_goal[0]):
                        best_goal = (d, ex, km)

        if best_goal is None:
            return []

        # Reconstruct node path `[src, ..., goal]`
        cur = (best_goal[1], best_goal[2])
        rev_path: list[NavNode] = []
        seen: set[tuple[int, int]] = set()
        while cur not in seen:
            seen.add(cur)
            rev_path.append(self.nodes[cur[0]])
            p = prev.get(cur)
            if p is None:
                break
            cur = p
        rev_path.reverse()
        return rev_path

    def next_waypoint(self, x: float, y: float, key_mask: int = 0) -> Optional[tuple[float, float]]:
        path = self.plan_path(x, y, key_mask=key_mask, activated_tags=self.solution_unlocked_tags)
        if not path:
            return None
        for nd in path:
            if math.hypot(nd.x - x, nd.y - y) > 40.0:
                return (nd.x, nd.y)
        return (path[-1].x, path[-1].y)

