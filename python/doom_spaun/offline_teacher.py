"""Offline privileged multi-map DOOM demonstrator (`offline_teacher.py`).

STRICT BIOLOGICAL PURITY BOUNDARY:
  Used ONLY during offline forward-in-time Supervised `e-prop` warm-start (`warmstart_eprop.py`,
  Gate 2.3 Track B). NEVER imported, loaded, or executed during RL training (`train_eprop.py`),
  live gameplay (`runner.py`), or zero-shot evaluation (`eval_suite.py`, `--mode eval`).

Produces clean 6-channel DOOM actions `[fwd, strafe, turn_4tic_deg, attack, use, weapon_switch]`
compatible with `vec_env.py` across arbitrary `DOOM1.WAD` and `freedoom1.wad` maps using:
  - Visible sprites (`st.labels`) with corpse aspect-ratio filtering (`h >= 0.60 * w`)
  - Offline WAD geometry (`WadGeometryTeacher`: doors, locked doors, switches, exits, solid walls)
  - Depth-buffer open-corridor steering + 64u visited-cell frontier exploration + unstuck recovery
  - Clean weapon selection (switches off Fist/Pistol when Shotgun/Chaingun + ammo are carried)
  - Clean rising-edge `BT_USE` pulsing with ~0.9s door-rise patience (never slams DOOM doors shut!)
"""

from __future__ import annotations

import math
from typing import Optional
import numpy as np

from doom_spaun.wad_teacher import WadGeometryTeacher


ENEMY_NAMES: frozenset[str] = frozenset(
    {
        "Zombieman",
        "ShotgunGuy",
        "ChaingunGuy",
        "DoomImp",
        "Demon",
        "Spectre",
        "Cacodemon",
        "BaronOfHell",
        "HellKnight",
        "Revenant",
        "Archvile",
        "Cyberdemon",
        "SpiderMastermind",
        "LostSoul",
        "PainElemental",
        "Arachnotron",
        "Fatso",
        "WolfensteinSS",
    }
)

PROJECTILE_NAMES: frozenset[str] = frozenset(
    {
        "DoomImpBall",
        "BaronBall",
        "CacodemonBall",
        "ArachnotronPlasma",
        "FatShot",
        "RevenantTracer",
        "Rocket",
        "PlasmaBall",
        "BFGBall",
    }
)

KEYCARD_NAMES: frozenset[str] = frozenset(
    {"BlueCard", "RedCard", "YellowCard", "BlueSkull", "RedSkull", "YellowSkull"}
)

WEAPON_PICKUP_NAMES: frozenset[str] = frozenset(
    {"Shotgun", "SuperShotgun", "Chaingun", "RocketLauncher", "PlasmaRifle", "BFG9000", "Chainsaw"}
)

MEDKIT_NAMES: frozenset[str] = frozenset(
    {"Medikit", "Stimpack", "SoulSphere", "Soulsphere", "MegaSphere", "GreenArmor", "BlueArmor", "Berserk"}
)

AMMO_PICKUP_NAMES: frozenset[str] = frozenset(
    {"Clip", "ClipBox", "Shell", "ShellBox", "RocketAmmo", "RocketBox", "Cell", "CellPack", "Backpack"}
)

MAX_TURN_4TIC_DEG: float = 34.0


class OfflineMultiMapTeacher:
    """Fast pure-NumPy offline demonstrator for a single ViZDoom worker slot."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.teacher: Optional[WadGeometryTeacher] = None
        self.visited: dict[tuple[int, int], int] = {}
        self.door_cooldown: dict[int, int] = {}
        self.step_i: int = 0
        self.use_wait_steps: int = 0
        self.wpn_cooldown: int = 0
        self.strafe_sign: float = 1.0
        self.strafe_timer: int = 0
        self.unstuck_steps: int = 0
        self.unstuck_turn_sign: float = 1.0
        self.prev_x: float = 0.0
        self.prev_y: float = 0.0
        self.stall_count: int = 0

    def reset(self, wad_teacher: Optional[WadGeometryTeacher], x: float, y: float) -> None:
        self.teacher = wad_teacher
        self.visited.clear()
        self.door_cooldown.clear()
        self.step_i = 0
        self.use_wait_steps = 0
        self.wpn_cooldown = 0
        self.strafe_sign = 1.0 if float(self.rng.random()) < 0.5 else -1.0
        self.strafe_timer = int(self.rng.integers(6, 16))
        self.unstuck_steps = 0
        self.unstuck_turn_sign = 1.0 if float(self.rng.random()) < 0.5 else -1.0
        self.prev_x = x
        self.prev_y = y
        self.stall_count = 0

    def compute_action(
        self,
        st,
        x: float,
        y: float,
        ang_deg: float,
        hp: float,
        sel_wpn: int,
        ammo_pools: np.ndarray,
        owned_wpns: np.ndarray,
        acquired_key_mask: int,
    ) -> np.ndarray:
        """Compute `[fwd, strafe, turn_4tic_deg, attack, use, weapon_switch]` for current state."""
        act = np.zeros(6, dtype=np.float32)
        if st is None:
            return act

        self.step_i += 1
        cell = (int(math.floor(x / 64.0)), int(math.floor(y / 64.0)))
        self.visited[cell] = self.visited.get(cell, 0) + 1

        moved = math.hypot(x - self.prev_x, y - self.prev_y)
        self.prev_x, self.prev_y = x, y
        if moved < 5.0 and self.use_wait_steps <= 0:
            self.stall_count += 1
        else:
            self.stall_count = max(0, self.stall_count - 1)

        if self.wpn_cooldown > 0:
            self.wpn_cooldown -= 1

        self.strafe_timer -= 1
        if self.strafe_timer <= 0:
            self.strafe_sign = -self.strafe_sign
            self.strafe_timer = int(self.rng.integers(7, 16))

        # 1. Weapon upgrade check: prefer Shotgun (W3+shells) or Chaingun (W4+bullets) over Fist (W1) / Pistol (W2)
        has_shells = float(ammo_pools[1]) > 0.5
        has_bullets = float(ammo_pools[0]) > 0.5
        has_shotgun = len(owned_wpns) >= 3 and owned_wpns[2] > 0.5 and has_shells
        has_chaingun = len(owned_wpns) >= 4 and owned_wpns[3] > 0.5 and has_bullets
        has_pistol = len(owned_wpns) >= 2 and owned_wpns[1] > 0.5 and has_bullets
        want_wpn_switch = False
        if self.wpn_cooldown == 0:
            if sel_wpn <= 1 and (has_shotgun or has_chaingun or has_pistol):
                want_wpn_switch = True
            elif sel_wpn == 2 and (has_shotgun or has_chaingun):
                want_wpn_switch = True
        if want_wpn_switch:
            act[5] = 1.0
            self.wpn_cooldown = 7

        # 2. Parse visible sprites (`st.labels`)
        best_enemy = None  # (score, u_err, dist_est, is_melee)
        best_proj = None   # (u_err,)
        best_key = None    # (score, u_err)
        best_pickup = None # (score, u_err)

        labels = getattr(st, "labels", None)
        if labels:
            for lb in labels:
                name = lb.object_name
                if name.startswith("Dead") or name.startswith("Gib") or name == "DoomPlayer":
                    continue
                w = float(lb.width)
                h = float(lb.height)
                if w < 3.0 or h < 4.0:
                    continue
                u_c = (float(lb.x) + 0.5 * w) / 320.0
                # Motor convention in vec_env.py & Rust: +act[2] turns LEFT (CCW, increasing angle_deg)!
                # Target to the LEFT has u_c < 0.5 -> aim_left = 0.5 - u_c > 0 -> +turn (LEFT)!
                aim_left = 0.5 - u_c

                if name in ENEMY_NAMES:
                    # Reject flat dead corpses (`h / w < 0.58` or tiny floor gibs)
                    if h < 11.0 or (h / max(w, 1.0)) < 0.58:
                        continue
                    score = h * (1.35 - min(abs(aim_left), 0.5))
                    is_melee = name in ("Demon", "Spectre", "LostSoul")
                    if best_enemy is None or score > best_enemy[0]:
                        best_enemy = (score, aim_left, h, is_melee)
                elif name in PROJECTILE_NAMES:
                    if abs(aim_left) < 0.25 and h >= 5.0:
                        best_proj = aim_left
                elif name in KEYCARD_NAMES:
                    score = h * 2.5 + 30.0
                    if best_key is None or score > best_key[0]:
                        best_key = (score, aim_left)
                elif name in WEAPON_PICKUP_NAMES:
                    score = h * 1.6 + 15.0
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left)
                elif name in MEDKIT_NAMES and hp < 85.0:
                    score = h * 1.4 + (85.0 - hp) * 0.25
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left)
                elif name in AMMO_PICKUP_NAMES and (float(ammo_pools[0]) < 80.0 or float(ammo_pools[1]) < 24.0):
                    score = h * 1.0 + 6.0
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left)

        # 3. Extract coarse depth clearance across 5 horizontal sectors
        depth = getattr(st, "depth_buffer", None)
        if depth is not None and depth.ndim == 2:
            band = depth[58:124:4, ::4].astype(np.float32)  # [17, 80] super fast!
            d_fl = float(np.percentile(band[:, 0:16], 35))
            d_l = float(np.percentile(band[:, 16:32], 35))
            d_c = float(np.percentile(band[:, 32:48], 35))
            d_r = float(np.percentile(band[:, 48:64], 35))
            d_fr = float(np.percentile(band[:, 64:80], 35))
        else:
            d_fl = d_l = d_c = d_r = d_fr = 40.0

        # 4. Priority 1: Visible living enemy -> aim, fire, strafe-dodge!
        if best_enemy is not None:
            _sc, aim_left, h_px, is_melee = best_enemy
            turn_cmd = float(np.clip(aim_left * 78.0, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            # Dodge incoming fireball laterally (`+strafe` = RIGHT, `-strafe` = LEFT!)
            if best_proj is not None:
                # Projectile on left (`best_proj > 0`) -> strafe right (`+0.85`), else left (`-0.85`)
                strafe = 0.85 if best_proj >= 0.0 else -0.85
            else:
                strafe = 0.55 * self.strafe_sign
                if strafe > 0.0 and d_r < 10.0:
                    strafe = -0.55
                elif strafe < 0.0 and d_l < 10.0:
                    strafe = 0.55

            if is_melee and h_px > 42.0:
                fwd = -0.75
            elif h_px > 62.0:
                fwd = -0.25
            elif h_px < 26.0 and d_c > 14.0:
                fwd = 0.70
            else:
                fwd = 0.15

            act[0] = fwd
            act[1] = strafe
            act[2] = turn_cmd
            if abs(aim_left) < 0.135:
                act[3] = 1.0
            self.use_wait_steps = 0
            return act

        # 5. Priority 2: Currently waiting for a freshly-pressed door to rise (~0.9s patience!)
        if self.use_wait_steps > 0:
            self.use_wait_steps -= 1
            act[0] = 0.55 if d_c > 8.0 else 0.20
            act[1] = 0.0
            act[2] = 0.0
            return act

        # 6. Priority 3: Visible keycard!
        if best_key is not None:
            _sc, aim_left = best_key
            act[0] = 0.90 if d_c > 9.0 else 0.35
            act[1] = 0.0
            act[2] = float(np.clip(aim_left * 65.0, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            return act

        # 7. Priority 4: Nearby interactive WAD landmark (exit, switch, closed door, or unlocked-by-key locked door)
        rad = math.radians(ang_deg)
        if self.teacher is not None and self.teacher.landmarks:
            best_lm = None  # (priority, dist, rel_ccw_rad, lm_idx, kind)
            for idx, (ax, ay, bx, by, mx, my, half_len, kind, nx, ny, is_two_sided) in enumerate(
                self.teacher.landmarks
            ):
                if self.door_cooldown.get(idx, 0) > self.step_i:
                    continue
                if kind == "locked_door" and acquired_key_mask == 0:
                    continue
                dx = mx - x
                dy = my - y
                dist = math.hypot(dx, dy)
                limit = 340.0 if kind == "exit" else 240.0
                if dist < 12.0 or dist > limit:
                    continue
                if not is_two_sided and ((-dx) * nx + (-dy) * ny <= 0.0):
                    continue
                if not self.teacher._has_line_of_sight(x, y, mx, my):
                    continue

                # Check if 2-sided door is already open via depth buffer (`+rel_ccw` = LEFT!)
                bearing = math.atan2(dy, dx) - rad
                rel_ccw = (bearing + math.pi) % (2.0 * math.pi) - math.pi

                if depth is not None and is_two_sided and kind in ("door", "locked_door") and abs(rel_ccw) < 0.72:
                    u = 0.5 - (math.tan(rel_ccw) / math.tan(math.radians(45.0))) * 0.5
                    if 0.05 <= u <= 0.95:
                        col = min(319, max(0, int(u * 320)))
                        mid_d = float(np.percentile(depth[70:120, max(0, col - 4) : min(320, col + 5)], 50))
                        if mid_d * 7.5 > dist + 90.0:
                            # Already open! Walk through if close and never re-press
                            self.door_cooldown[idx] = self.step_i + 45
                            continue

                prio = (420.0 if kind == "exit" else (260.0 if kind == "switch" else 220.0)) - dist
                if best_lm is None or prio > best_lm[0]:
                    best_lm = (prio, dist, rel_ccw, idx, kind)

            if best_lm is not None:
                _prio, dist, rel_ccw, lm_idx, kind = best_lm
                turn_deg = float(np.clip(math.degrees(rel_ccw) * 0.75, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
                if dist < 74.0 and abs(rel_ccw) < 0.50:
                    # Press USE cleanly once, then wait for door to rise!
                    act[0] = 0.35
                    act[2] = turn_deg * 0.4
                    act[4] = 1.0
                    self.door_cooldown[lm_idx] = self.step_i + (18 if kind == "exit" else 42)
                    if kind in ("door", "locked_door"):
                        self.use_wait_steps = 8
                    return act
                else:
                    act[0] = 0.85 if abs(rel_ccw) < 0.65 else 0.30
                    act[2] = turn_deg
                    return act

        # 8. Priority 5: Useful visible pickup (weapon / medkit / ammo)
        if best_pickup is not None:
            _sc, aim_left = best_pickup
            act[0] = 0.88 if d_c > 10.0 else 0.35
            act[2] = float(np.clip(aim_left * 62.0, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            return act

        # 9. Priority 6: Unstuck recovery if jammed on a corner/door (`+turn` = LEFT!)
        if self.stall_count >= 5 and self.unstuck_steps <= 0:
            self.unstuck_steps = 6
            self.unstuck_turn_sign = 1.0 if (d_l + d_fl) >= (d_r + d_fr) else -1.0
            self.stall_count = 0
            # Try pulsing USE on the first unstuck tick in case of unmarked door/switch
            act[0] = 0.15
            act[2] = self.unstuck_turn_sign * 14.0
            act[4] = 1.0
            return act

        if self.unstuck_steps > 0:
            self.unstuck_steps -= 1
            act[0] = -0.35 if d_c < 9.0 else 0.65
            # Turn LEFT (`+`) -> strafe LEFT (`-`) to sidestep cleanly around obstacle!
            act[1] = -self.unstuck_turn_sign * 0.45
            act[2] = self.unstuck_turn_sign * 22.0
            return act

        # 10. Priority 7: Frontier exploration + open-corridor steering!
        # Score 5 forward-arc bearings (+deg = LEFT, matching DOOM CCW angle_deg & +act[2]!)
        rel_angles_deg = (50.0, 24.0, 0.0, -24.0, -50.0)
        depths = (d_fl, d_l, d_c, d_r, d_fr)
        best_score = -1e9
        best_rel = 0.0
        for rel_d, dep in zip(rel_angles_deg, depths):
            world_rad = math.radians(ang_deg + rel_d)
            c1 = (int(math.floor((x + 128.0 * math.cos(world_rad)) / 64.0)),
                  int(math.floor((y + 128.0 * math.sin(world_rad)) / 64.0)))
            c2 = (int(math.floor((x + 256.0 * math.cos(world_rad)) / 64.0)),
                  int(math.floor((y + 256.0 * math.sin(world_rad)) / 64.0)))
            v_pen = 1.0 / (1.0 + 0.65 * self.visited.get(c1, 0) + 0.35 * self.visited.get(c2, 0))
            clear_s = min(dep, 48.0) / 48.0
            center_bonus = 0.08 if rel_d == 0.0 else 0.0
            score = clear_s * (0.45 + 0.85 * v_pen) + center_bonus
            if dep < 9.5:
                score -= 0.75
            if score > best_score:
                best_score = score
                best_rel = rel_d

        if d_c < 9.5 and max(depths) < 12.0:
            # Dead-end corner: spin decisively toward the clearer side (`+` = LEFT!)
            turn_sign = 1.0 if (d_l + d_fl) >= (d_r + d_fr) else -1.0
            act[0] = -0.15
            act[2] = turn_sign * 26.0
        else:
            act[0] = 0.92 if (d_c > 14.0 and abs(best_rel) <= 25.0) else (0.55 if d_c > 9.5 else 0.15)
            act[2] = float(np.clip(best_rel * 0.55, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            # Subtle wall-centering strafe (`+` = RIGHT, `-` = LEFT)
            if d_l < 11.0 and d_r > 16.0:
                act[1] = 0.35
            elif d_r < 11.0 and d_l > 16.0:
                act[1] = -0.35
        return act
