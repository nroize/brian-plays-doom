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

from doom_spaun.wad_teacher import (
    VIZDOOM_FOV_HALF_RAD,
    NavNode,
    WadGeometryTeacher,
    WadNavGraph,
)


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
    {"Medikit", "Stimpack", "SoulSphere", "Soulsphere", "MegaSphere", "GreenArmor", "BlueArmor", "Berserk", "RadSuit"}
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
        self.nav: Optional[WadNavGraph] = None
        self.visited: dict[tuple[int, int], int] = {}
        self.door_cooldown: dict[int, int] = {}
        self.node_cooldown: dict[int, int] = {}
        self.activated_tags: set[int] = set()
        self.tag_press_step: dict[int, int] = {}
        self.temp_tag_expiry: dict[int, int] = {}
        self.cur_path: list[NavNode] = []
        self.path_idx: int = 0
        self.last_plan_step: int = -100
        self.last_plan_km: int = -1
        self.step_i: int = 0
        self.use_wait_steps: int = 0
        self.wpn_cooldown: int = 0
        self.strafe_sign: float = 1.0
        self.strafe_timer: int = 0
        self.unstuck_steps: int = 0
        self.unstuck_turn_sign: float = 1.0
        self.prev_x: float = 0.0
        self.prev_y: float = 0.0
        self.prev_hp: float = 100.0
        self.stall_count: int = 0
        # Execution-gated DAgger supervisor latches (`R4-1a`): committed on next step ONLY if prev_exec_act pulsed!
        self._pending_use: Optional[tuple] = None
        self._pending_shoot: Optional[tuple] = None
        self._pending_wpn_sw: bool = False
        self._prev_teacher_act: Optional[np.ndarray] = None

    def reset(self, wad_teacher: Optional[WadGeometryTeacher], x: float, y: float) -> None:
        self.teacher = wad_teacher
        self.nav = wad_teacher.get_nav_graph() if wad_teacher is not None else None
        self.visited.clear()
        self.door_cooldown.clear()
        self.node_cooldown.clear()
        self.activated_tags.clear()
        self.tag_press_step.clear()
        self.temp_tag_expiry.clear()
        self.cur_path.clear()
        self.path_idx = 0
        self.last_plan_step = -100
        self.last_plan_km = -1
        self.step_i = 0
        self.use_wait_steps = 0
        self.wpn_cooldown = 0
        self.strafe_sign = 1.0 if float(self.rng.random()) < 0.5 else -1.0
        self.strafe_timer = int(self.rng.integers(6, 16))
        self.unstuck_steps = 0
        self.unstuck_turn_sign = 1.0 if float(self.rng.random()) < 0.5 else -1.0
        self.prev_x = x
        self.prev_y = y
        self.prev_hp = 100.0
        self.stall_count = 0
        self._pending_use = None
        self._pending_shoot = None
        self._pending_wpn_sw = False
        self._prev_teacher_act = None

    def _commit_pending_latches(self, prev_exec_act: Optional[np.ndarray]) -> None:
        """Commit pending DAgger teacher latches ONLY when `prev_exec_act` actually pulsed that button,
        then unconditionally clear all pending latches so stale proposals can never misfire later."""
        if prev_exec_act is not None:
            if self._pending_wpn_sw and float(prev_exec_act[5]) > 0.5:
                self.wpn_cooldown = 7
            if self._pending_use is not None and float(prev_exec_act[4]) > 0.5:
                kind = self._pending_use[0]
                if kind == "nav_exit":
                    _, idx = self._pending_use
                    self.node_cooldown[idx] = self.step_i + 5
                elif kind == "nav_trigger":
                    _, idx, tag, is_temp = self._pending_use
                    self.node_cooldown[idx] = self.step_i + 20
                    if tag > 0:
                        self.activated_tags.add(tag)
                        self.tag_press_step[tag] = self.step_i
                        if not is_temp:
                            self.use_wait_steps = 22
                        self.last_plan_step = -100
                elif kind == "nav_door":
                    _, tx, ty = self._pending_use
                    cd_until = self.step_i + 20
                    if self.nav is not None:
                        for nd_c in self.nav.nodes:
                            if nd_c.kind in ("door", "lift") and math.hypot(nd_c.x - tx, nd_c.y - ty) < 72.0:
                                self.node_cooldown[nd_c.idx] = cd_until
                    self.use_wait_steps = 8
                elif kind == "lm_door":
                    _, lm_idx, lm_kind = self._pending_use
                    self.door_cooldown[lm_idx] = self.step_i + (18 if lm_kind == "exit" else 42)
                    if lm_kind in ("door", "locked_door"):
                        self.use_wait_steps = 8
            if self._pending_shoot is not None and float(prev_exec_act[3]) > 0.5:
                _, idx, tag = self._pending_shoot
                self.node_cooldown[idx] = self.step_i + 30
                if tag > 0:
                    self.activated_tags.add(tag)
                    self.last_plan_step = -100
        self._pending_use = None
        self._pending_shoot = None
        self._pending_wpn_sw = False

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
        prev_exec_act: Optional[np.ndarray] = None,
        supervisor_mode: bool = False,
    ) -> np.ndarray:
        """Compute `[fwd, strafe, turn_4tic_deg, attack, use, weapon_switch]` for current state."""
        act = self._compute_action_inner(
            st, x, y, ang_deg, hp, sel_wpn, ammo_pools, owned_wpns, acquired_key_mask,
            prev_exec_act=prev_exec_act, supervisor_mode=supervisor_mode,
        )
        self._prev_teacher_act = act.copy()
        return act

    def _compute_action_inner(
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
        prev_exec_act: Optional[np.ndarray] = None,
        supervisor_mode: bool = False,
    ) -> np.ndarray:
        act = np.zeros(6, dtype=np.float32)
        if st is None:
            self._pending_use = None
            self._pending_shoot = None
            self._pending_wpn_sw = False
            return act

        self.step_i += 1
        if supervisor_mode:
            self._commit_pending_latches(prev_exec_act)
        cell = (int(math.floor(x / 64.0)), int(math.floor(y / 64.0)))
        self.visited[cell] = self.visited.get(cell, 0) + 1

        moved = math.hypot(x - self.prev_x, y - self.prev_y)
        self.prev_x, self.prev_y = x, y
        followed_teacher = True
        if supervisor_mode and prev_exec_act is not None:
            if self._prev_teacher_act is None:
                followed_teacher = False
            else:
                followed_teacher = (
                    abs(float(prev_exec_act[0]) - float(self._prev_teacher_act[0])) < 0.25
                    and abs(float(prev_exec_act[2]) - float(self._prev_teacher_act[2])) < 8.0
                )
        if not followed_teacher:
            # Student diverged from teacher steering (e.g. rubbing a wall): never corrupt teacher labels with unstuck!
            self.unstuck_steps = 0
            self.stall_count = max(0, self.stall_count - 1)
        elif moved < 5.0 and self.use_wait_steps <= 0:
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
            if supervisor_mode:
                self._pending_wpn_sw = True
            else:
                self.wpn_cooldown = 7

        # 2. Parse visible sprites (`st.labels`)
        best_enemy = None  # (score, u_err, dist_est, is_melee)
        best_proj = None   # (u_err,)
        best_key = None    # (score, u_err)
        best_pickup = None # (score, u_err, urgent)
        close_barrel = False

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
                    # Reject flat dead corpses (`h / w < 0.62` or tiny floor gibs) while engaging mid-range enemies!
                    if h < 6.0 or (h / max(w, 1.0)) < 0.62:
                        continue
                    score = h * (1.35 - min(abs(aim_left), 0.5))
                    is_melee = name in ("Demon", "Spectre", "LostSoul")
                    if best_enemy is None or score > best_enemy[0]:
                        best_enemy = (score, aim_left, h, is_melee)
                elif name in PROJECTILE_NAMES:
                    if abs(aim_left) < 0.25 and h >= 5.0:
                        best_proj = aim_left
                elif name == "ExplosiveBarrel" and h >= 52.0 and abs(aim_left) < 0.16:
                    close_barrel = True
                elif name in KEYCARD_NAMES:
                    score = h * 2.5 + 30.0
                    if best_key is None or score > best_key[0]:
                        best_key = (score, aim_left)
                elif name in WEAPON_PICKUP_NAMES:
                    # Grab Shotgun/Chaingun aggressively if not already owned!
                    want_w = (name == "Shotgun" and not has_shotgun) or (name == "Chaingun" and not has_chaingun) or (name not in ("Shotgun", "Chaingun"))
                    score = (h * 3.0 + 45.0) if want_w else (h * 1.4 + 10.0)
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left, want_w or h > 22.0)
                elif name == "RadSuit":
                    score = h * 4.0 + 70.0
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left, True)
                elif name in MEDKIT_NAMES and hp < 85.0:
                    urgent_med = hp < 78.0 and h >= 9.0
                    score = h * 2.4 + (90.0 - hp) * 0.75
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left, urgent_med)
                elif name in AMMO_PICKUP_NAMES and (float(ammo_pools[0]) < 45.0 or float(ammo_pools[1]) < 12.0):
                    urgent_ammo = float(ammo_pools[0]) < 20.0 and float(ammo_pools[1]) < 6.0 and h >= 10.0
                    score = h * 1.2 + 8.0
                    if best_pickup is None or score > best_pickup[0]:
                        best_pickup = (score, aim_left, urgent_ammo)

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

        # 4. Priority 1: Visible living enemy -> smooth damped aim, crisp fire, strafe-dodge (slime-safe!)
        #    NEVER stop in damaging nukage slime to duel a distant enemy — sprint out of slime first!
        in_slime = (self.nav is not None) and self.nav.is_damaging_pos(x, y)
        near_drop = (self.nav is not None) and (not in_slime) and self.nav.near_lethal_drop(x, y)
        took_dmg = hp < self.prev_hp - 0.5
        self.prev_hp = hp
        if best_enemy is not None and (not in_slime or best_enemy[2] > 44.0):
            _sc, aim_left, h_px, is_melee = best_enemy
            # Crisp damped gain under `smooth_cmd` EMA so teacher centers dead-on crosshair!
            gain = 84.0 if abs(aim_left) > 0.05 else 62.0
            turn_cmd = float(np.clip(aim_left * gain, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            # Dodge incoming fireball laterally (`+strafe` = RIGHT, `-strafe` = LEFT!), EXCEPT on narrow bridges/rims!
            if near_drop:
                strafe = 0.0
            elif best_proj is not None:
                strafe = 0.85 if best_proj >= 0.0 else -0.85
            elif supervisor_mode:
                # `R4-1b`: deterministic observable strafe only (wall clearance); remove hidden RNG strafe MSE!
                if d_r < 10.0 and d_l >= 10.0:
                    strafe = -0.55
                elif d_l < 10.0 and d_r >= 10.0:
                    strafe = 0.55
                else:
                    strafe = 0.0
            else:
                strafe = 0.65 * self.strafe_sign
                if strafe > 0.0 and d_r < 10.0:
                    strafe = -0.65
                elif strafe < 0.0 and d_l < 10.0:
                    strafe = 0.65
            # Guard against strafing OR stepping forward/backward off narrow bridges/balconies into slime pits!
            rad_c = math.radians(ang_deg)
            if self.nav is not None and not in_slime:
                if abs(strafe) > 0.1:
                    s_dir = 1.0 if strafe > 0.0 else -1.0
                    bad_cur = any(
                        self.nav.is_lethal_slime_drop(x, y, x + math.sin(rad_c) * s_dir * dd, y - math.cos(rad_c) * s_dir * dd)
                        or self.nav.is_damaging_pos(x + math.sin(rad_c) * s_dir * dd, y - math.cos(rad_c) * s_dir * dd)
                        for dd in (28.0, 56.0, 84.0)
                    )
                    if bad_cur:
                        bad_opp = any(
                            self.nav.is_lethal_slime_drop(x, y, x - math.sin(rad_c) * s_dir * dd, y + math.cos(rad_c) * s_dir * dd)
                            or self.nav.is_damaging_pos(x - math.sin(rad_c) * s_dir * dd, y + math.cos(rad_c) * s_dir * dd)
                            for dd in (28.0, 56.0, 84.0)
                        )
                        strafe = 0.0 if bad_opp else (-0.35 * s_dir)

            if close_barrel:
                fwd = -0.90
            elif is_melee and h_px > 38.0:
                fwd = -0.80
            elif took_dmg or h_px > 50.0:
                fwd = -0.45
            elif h_px < 38.0 and d_c > 14.0:
                fwd = 0.45 if h_px < 20.0 else 0.35
            else:
                fwd = 0.0
            if self.nav is not None and not in_slime and abs(fwd) > 0.1:
                f_dir = 1.0 if fwd > 0.0 else -1.0
                if any(
                    self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad_c) * f_dir * dd, y + math.sin(rad_c) * f_dir * dd)
                    or self.nav.is_damaging_pos(x + math.cos(rad_c) * f_dir * dd, y + math.sin(rad_c) * f_dir * dd)
                    for dd in (24.0, 52.0, 80.0)
                ):
                    fwd = 0.0 if near_drop else (-0.35 * f_dir)

            act[0] = fwd
            act[1] = strafe
            act[2] = turn_cmd
            aim_fire_tol = 0.115 if h_px > 34.0 else 0.095
            if abs(aim_left) < aim_fire_tol and not close_barrel:
                act[3] = 1.0
            self.use_wait_steps = 0
            return act

        # 4b. Ambush awareness: in standalone mode uses `st.objects`; in `supervisor_mode` (`R4-1b`) uses
        #     strictly visually observable open-flank turn (`±28 deg`) so student never trains on omniscient snaps!
        if took_dmg and best_enemy is None and not in_slime:
            if supervisor_mode:
                act[0] = 0.0 if near_drop else -0.35
                act[1] = 0.0
                act[2] = 28.0 if (d_l + d_fl) >= (d_r + d_fr) else -28.0
                return act
            objs = getattr(st, "objects", None)
            if objs:
                rad_a = math.radians(ang_deg)
                best_amb = None  # (dist, rel_ccw)
                for o in objs:
                    if o.name in ENEMY_NAMES:
                        od = math.hypot(o.position_x - x, o.position_y - y)
                        if 16.0 < od < 550.0:
                            ob = math.atan2(o.position_y - y, o.position_x - x) - rad_a
                            orel = (ob + math.pi) % (2.0 * math.pi) - math.pi
                            if best_amb is None or od < best_amb[0]:
                                best_amb = (od, orel)
                if best_amb is not None:
                    act[0] = 0.0 if near_drop else -0.35
                    act[1] = 0.0 if near_drop else (0.55 * self.strafe_sign)
                    act[2] = float(np.clip(math.degrees(best_amb[1]) * 0.85, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
                    return act
        # 5. Priority 2: Currently waiting for a freshly-pressed door/bridge to rise (~0.9-2.5s patience!)
        if supervisor_mode and 0 < self.use_wait_steps <= 10 and d_c > 17.0:
            # Door is visually wide open -> cancel remaining wait early so teacher steers cleanly through!
            self.use_wait_steps = 0
        if self.use_wait_steps > 0:
            self.use_wait_steps -= 1
            rad_w = math.radians(ang_deg)
            pit_ahead = (
                self.nav is not None
                and not in_slime
                and any(
                    self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad_w) * dd, y + math.sin(rad_w) * dd)
                    for dd in (36.0, 68.0)
                )
            )
            # Stand completely still for slow bridge/stair waits (>10 steps) or pit ahead; push cleanly (>0.22 deadzone!) through rising doors!
            act[0] = 0.0 if (pit_ahead or self.use_wait_steps > 10) else (0.55 if d_c > 8.0 else 0.38)
            act[1] = 0.0
            act[2] = 0.0
            return act

        # 6. Priority 3: Visible keycard or urgent weapon/medkit pickup!
        if best_key is not None:
            _sc, aim_left = best_key
            rad_p = math.radians(ang_deg)
            f_pk = 0.90 if d_c > 9.0 else 0.35
            if self.nav is not None and not in_slime and any(
                self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad_p) * dd, y + math.sin(rad_p) * dd)
                for dd in (32.0, 64.0)
            ):
                f_pk = -0.45
            act[0] = f_pk
            act[1] = 0.0
            act[2] = float(np.clip(aim_left * 65.0, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            return act
        if best_pickup is not None and best_pickup[2] and self.stall_count < 4:
            _sc, aim_left, _urg = best_pickup
            rad_p = math.radians(ang_deg)
            f_pk = 0.88 if d_c > 10.0 else 0.35
            if self.nav is not None and not in_slime and any(
                self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad_p) * dd, y + math.sin(rad_p) * dd)
                for dd in (32.0, 64.0)
            ):
                f_pk = -0.45
            act[0] = f_pk
            act[2] = float(np.clip(aim_left * 65.0, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            return act

        # 6b. Active unstuck maneuver ALWAYS executes & decrements before navigation/fallback!
        if self.unstuck_steps > 0:
            self.unstuck_steps -= 1
            rad_u = math.radians(ang_deg)
            u_str = 0.0 if near_drop else (-self.unstuck_turn_sign * 0.45)
            if self.nav is not None and not in_slime and abs(u_str) > 0.1:
                sx_u = x + math.sin(rad_u) * u_str * 48.0
                sy_u = y - math.cos(rad_u) * u_str * 48.0
                if self.nav.is_lethal_slime_drop(x, y, sx_u, sy_u) or self.nav.is_damaging_pos(sx_u, sy_u):
                    u_str = 0.0
            fwd_u = -0.35 if d_c < 9.0 else 0.65
            if self.nav is not None and near_drop:
                f_du = 1.0 if fwd_u > 0.0 else -1.0
                if any(
                    self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad_u) * f_du * dd, y + math.sin(rad_u) * f_du * dd)
                    for dd in (28.0, 56.0)
                ):
                    fwd_u = -0.35 * f_du
            act[0] = fwd_u
            act[1] = u_str
            act[2] = self.unstuck_turn_sign * 22.0
            return act

        # 7. Priority 4: Global Offline WAD Sector/Portal Shortest-Path Navigation (`WadNavGraph`, `R3-1`!)
        rad = math.radians(ang_deg)
        if self.nav is not None and self.nav.exit_nodes:
            replan_period = 44 if in_slime else 14
            need_replan = (
                (not self.cur_path)
                or (self.path_idx >= len(self.cur_path))
                or (acquired_key_mask != self.last_plan_km)
                or (self.step_i - self.last_plan_step >= replan_period)
                or (self.stall_count >= 4)
            )
            if need_replan:
                self.cur_path = self.nav.plan_path(x, y, acquired_key_mask, self.activated_tags)
                self.path_idx = 0
                self.last_plan_step = self.step_i
                self.last_plan_km = acquired_key_mask

            if self.cur_path:
                # Advance past reached nodes (never skipping unactivated interactive exit/switch/door!)
                while self.path_idx < len(self.cur_path) - 1:
                    nd = self.cur_path[self.path_idx]
                    d_nd = math.hypot(nd.x - x, nd.y - y)
                    if nd.kind == "trigger" and nd.trigger_tag > 0 and nd.trigger_tag in self.activated_tags and d_nd < 64.0:
                        self.path_idx += 1
                    elif nd.kind == "trigger" and nd.interact == "walk" and d_nd < 42.0:
                        if nd.trigger_tag > 0:
                            self.activated_tags.add(nd.trigger_tag)
                        self.path_idx += 1
                    elif nd.kind in ("portal", "waypoint", "start", "teleport_dst") and d_nd < 46.0:
                        self.path_idx += 1
                    elif nd.kind in ("door", "lift") and self.node_cooldown.get(nd.idx, 0) > self.step_i and d_nd < 64.0:
                        self.path_idx += 1
                    else:
                        break

                # Smooth LOS lookahead across flat same-elevation walk nodes (NEVER shortcut across stairs/bridges!)
                cur_sec_now = self.nav.sector_at(x, y)
                cur_floor_now = self.nav._sector_floors[cur_sec_now] if 0 <= cur_sec_now < len(self.nav._sector_floors) else 0
                look_idx = self.path_idx
                while look_idx + 1 < len(self.cur_path):
                    cur_n = self.cur_path[look_idx]
                    is_pending_inter = cur_n.kind in ("door", "lift", "trigger", "exit", "key")
                    if cur_n.kind in ("door", "lift") and self.node_cooldown.get(cur_n.idx, 0) > self.step_i:
                        is_pending_inter = False
                    elif cur_n.kind == "trigger" and cur_n.trigger_tag > 0 and cur_n.trigger_tag in self.activated_tags:
                        is_pending_inter = False
                    if is_pending_inter or self.nav.is_tagged_node(cur_n) or abs(self.nav.floor_at_node(cur_n) - cur_floor_now) > 16:
                        break
                    nxt_n = self.cur_path[look_idx + 1]
                    if math.hypot(nxt_n.x - x, nxt_n.y - y) > 160.0:
                        break
                    if self.nav.is_tagged_node(nxt_n) or abs(self.nav.floor_at_node(nxt_n) - cur_floor_now) > 16:
                        break
                    if not self.nav.has_direct_walk_los(x, y, nxt_n.x, nxt_n.y):
                        break
                    # Never shortcut across a damaging slime pit or lethal drop rim!
                    if not in_slime and any(
                        self.nav.is_damaging_pos(x + f * (nxt_n.x - x), y + f * (nxt_n.y - y))
                        or self.nav.is_lethal_slime_drop(x, y, x + f * (nxt_n.x - x), y + f * (nxt_n.y - y))
                        for f in (0.25, 0.50, 0.75)
                    ):
                        break
                    look_idx += 1
                    nxt_pending = nxt_n.kind in ("door", "lift", "trigger", "exit", "key")
                    if nxt_n.kind in ("door", "lift") and self.node_cooldown.get(nxt_n.idx, 0) > self.step_i:
                        nxt_pending = False
                    elif nxt_n.kind == "trigger" and nxt_n.trigger_tag > 0 and nxt_n.trigger_tag in self.activated_tags:
                        nxt_pending = False
                    if nxt_pending:
                        break
                self.path_idx = look_idx
                tgt = self.cur_path[self.path_idx]

                # Handle unstuck if jammed on a corner/doorframe along the planned path
                if self.stall_count >= (3 if in_slime else 5):
                    # If stalled within 108u of a tagged door/bridge/lift whose trigger is marked activated
                    # (either a closed repeatable WR door like E1M4 tag=1 or a missed wall-switch like E1M4 tag=2!),
                    # discard its tag so WadNavGraph cleanly routes back to re-trigger it!
                    if self.activated_tags:
                        for nd_chk in self.nav.nodes:
                            if math.hypot(nd_chk.x - x, nd_chk.y - y) < 108.0:
                                for sc_chk in nd_chk.sectors:
                                    if 0 <= sc_chk < len(self.nav._sector_tags):
                                        tg_chk = self.nav._sector_tags[sc_chk]
                                        if tg_chk > 0 and tg_chk in self.activated_tags:
                                            tids = self.nav.trigger_nodes_by_tag.get(tg_chk, [])
                                            can_retrig = any(
                                                self.nav.nodes[ti].is_temp_trigger or self.nav.nodes[ti].interact == "use"
                                                for ti in tids
                                            )
                                            if can_retrig and (self.step_i - self.tag_press_step.get(tg_chk, -999) > 28):
                                                self.activated_tags.discard(tg_chk)
                    self.unstuck_steps = 4
                    self.unstuck_turn_sign = 1.0 if (d_l + d_fl) >= (d_r + d_fr) else -1.0
                    self.stall_count = 0
                    self.last_plan_step = -100
                    u_str = 0.0 if near_drop else (-self.unstuck_turn_sign * 0.65)
                    if not in_slime and abs(u_str) > 0.1:
                        sx_u = x + math.sin(rad) * u_str * 48.0
                        sy_u = y - math.cos(rad) * u_str * 48.0
                        if self.nav.is_lethal_slime_drop(x, y, sx_u, sy_u) or self.nav.is_damaging_pos(sx_u, sy_u):
                            u_str = 0.0
                    fwd_s = -0.30 if d_c < 10.0 else 0.45
                    if near_drop:
                        f_ds = 1.0 if fwd_s > 0.0 else -1.0
                        if any(
                            self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad) * f_ds * dd, y + math.sin(rad) * f_ds * dd)
                            for dd in (28.0, 56.0)
                        ):
                            fwd_s = -0.35 * f_ds
                    act[0] = fwd_s
                    act[1] = u_str
                    act[2] = self.unstuck_turn_sign * 18.0
                    if not supervisor_mode:
                        act[4] = 1.0  # Pulse USE only in standalone rollout; never label solid wall stalls USE=1!
                    return act

                dx_t = tgt.x - x
                dy_t = tgt.y - y
                dist_t = math.hypot(dx_t, dy_t)
                # For 1-sided switches/exits (`tgt` sits 24u in front of linedef along `-n`),
                # aim directly at the ACTUAL switch linedef midpoint `(wx, wy)` when approaching!
                is_wall_switch = (
                    tgt.kind in ("exit", "trigger")
                    and tgt.interact in ("use", "shoot")
                    and (abs(tgt.nx) + abs(tgt.ny) > 0.1)
                )
                if is_wall_switch:
                    wall_x = tgt.x + tgt.nx * 24.0
                    wall_y = tgt.y + tgt.ny * 24.0
                    dist_wall = math.hypot(wall_x - x, wall_y - y)
                else:
                    wall_x, wall_y = tgt.x, tgt.y
                    dist_wall = dist_t

                if is_wall_switch and dist_wall < 64.0:
                    bearing_t = math.atan2(wall_y - y, wall_x - x) - rad
                else:
                    bearing_t = math.atan2(dy_t, dx_t) - rad
                rel_ccw = (bearing_t + math.pi) % (2.0 * math.pi) - math.pi
                turn_deg = float(np.clip(math.degrees(rel_ccw) * 0.72, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))

                # Interactive node execution (`door`, `lift`, `trigger`, `exit`)
                # DOOM `P_UseLines` `USERANGE = 64u` from player center to actual linedef!
                if tgt.kind in ("door", "lift", "trigger", "exit"):
                    already_trig = tgt.kind == "trigger" and tgt.trigger_tag > 0 and (tgt.trigger_tag in self.activated_tags)
                    is_use_ready = (self.node_cooldown.get(tgt.idx, 0) <= self.step_i) and (not already_trig)
                    use_reach = 56.0 if tgt.kind == "exit" else (48.0 if is_wall_switch else 54.0)
                    cur_reach_dist = dist_wall if is_wall_switch else dist_t
                    # If approaching/inside a door and depth buffer clearly sees far open hallway beyond it, walk straight through!
                    door_already_open = (
                        tgt.kind == "door"
                        and d_c > 17.0
                        and ((dist_t < 54.0 and abs(rel_ccw) < 0.55) or dist_t < 28.0)
                    )
                    if door_already_open:
                        cd_until = self.step_i + 20
                        for nd_c in self.nav.nodes:
                            if nd_c.kind == "door" and math.hypot(nd_c.x - tgt.x, nd_c.y - tgt.y) < 72.0:
                                self.node_cooldown[nd_c.idx] = cd_until
                    elif tgt.interact == "use" and cur_reach_dist < use_reach and is_use_ready:
                        # Geometry-locked switch/door aim tolerance (keeps exit switch raycast inside ±14u half-width!)
                        if supervisor_mode:
                            if tgt.kind == "exit":
                                aim_tol = min(0.42, math.atan2(14.0, max(cur_reach_dist, 14.0)))
                            else:
                                aim_tol = 0.20 if is_wall_switch else 0.55
                        else:
                            aim_tol = 0.18 if tgt.kind == "exit" else (0.14 if is_wall_switch else 0.55)
                        if abs(rel_ccw) < aim_tol:
                            act[0] = 0.45 if cur_reach_dist > 20.0 else 0.28
                            act[2] = turn_deg * 0.35
                            act[4] = 1.0
                            if supervisor_mode:
                                if tgt.kind == "exit":
                                    self._pending_use = ("nav_exit", tgt.idx)
                                elif tgt.kind == "trigger":
                                    self._pending_use = ("nav_trigger", tgt.idx, tgt.trigger_tag, tgt.is_temp_trigger)
                                else:
                                    self._pending_use = ("nav_door", tgt.x, tgt.y)
                            else:
                                if tgt.kind == "exit":
                                    self.node_cooldown[tgt.idx] = self.step_i + 5
                                elif tgt.kind == "trigger":
                                    self.node_cooldown[tgt.idx] = self.step_i + 20
                                    if tgt.trigger_tag > 0:
                                        self.activated_tags.add(tgt.trigger_tag)
                                        self.tag_press_step[tgt.trigger_tag] = self.step_i
                                        if not tgt.is_temp_trigger:
                                            # Let slow raising bridges/stairs (e.g. E1M3 tag 14, E1M4 tag 2) finish rising!
                                            self.use_wait_steps = 22
                                        self.last_plan_step = -100
                                else:
                                    cd_until = self.step_i + 20
                                    for nd_c in self.nav.nodes:
                                        if nd_c.kind in ("door", "lift") and math.hypot(nd_c.x - tgt.x, nd_c.y - tgt.y) < 72.0:
                                            self.node_cooldown[nd_c.idx] = cd_until
                                    self.use_wait_steps = 8
                            return act
                        else:
                            act[0] = 0.28 if ((tgt.kind == "door" or cur_reach_dist > 24.0) and d_c > 12.0) else 0.0
                            act[2] = float(np.clip(math.degrees(rel_ccw) * 0.55, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
                            return act
                    elif tgt.interact == "shoot" and dist_t < 240.0 and is_use_ready:
                        act[0] = 0.0
                        act[2] = turn_deg
                        if abs(rel_ccw) < 0.14:
                            act[3] = 1.0
                            if supervisor_mode:
                                self._pending_shoot = ("nav_shoot", tgt.idx, tgt.trigger_tag)
                            else:
                                self.node_cooldown[tgt.idx] = self.step_i + 30
                                if tgt.trigger_tag > 0:
                                    self.activated_tags.add(tgt.trigger_tag)
                                    self.last_plan_step = -100
                        return act
                    elif tgt.interact == "walk" and dist_t < 42.0 and tgt.trigger_tag > 0:
                        self.activated_tags.add(tgt.trigger_tag)
                        self.last_plan_step = -100

                # Smooth corridor navigation toward active waypoint `tgt` (always > 0.22 deadzone when open ahead!)
                if abs(rel_ccw) < 0.45:
                    fwd_nav = 0.92 if d_c > 10.0 else 0.65
                elif abs(rel_ccw) < 0.95:
                    fwd_nav = 0.55 if d_c > 10.0 else 0.40
                elif abs(rel_ccw) < 1.50 and d_c > 12.0:
                    fwd_nav = 0.32
                else:
                    fwd_nav = 0.35 if (supervisor_mode and d_c > 12.0) else 0.0
                # Gate F2e: visually observable consistent-handedness wall-slide (`fwd_nav=0.35 > 0.30` keeps motion &
                # `tactile_stall` alive; strictly visual left-vs-right clearance with `+1.0` tie-break cures `0 deg` collapse!)
                if (
                    (not (tgt.kind in ("door", "lift", "trigger", "exit") and dist_t < 96.0))
                    and d_c < 8.0
                    and moved < 2.5
                ):
                    fwd_nav = 0.35
                    left_clr = d_l + d_fl
                    right_clr = d_r + d_fr
                    if left_clr > right_clr + 2.0:
                        esc_sign = 1.0
                    elif right_clr > left_clr + 2.0:
                        esc_sign = -1.0
                    else:
                        esc_sign = 1.0
                    turn_deg = esc_sign * 28.0
                str_nav = 0.0
                if not in_slime and not near_drop:
                    if d_l < 9.0 and d_r > 14.0:
                        str_nav = 0.35
                    elif d_r < 9.0 and d_l > 14.0:
                        str_nav = -0.35
                    if abs(str_nav) > 0.1:
                        sx_n = x + math.sin(rad) * str_nav * 48.0
                        sy_n = y - math.cos(rad) * str_nav * 48.0
                        if self.nav.is_damaging_pos(sx_n, sy_n):
                            str_nav = 0.0
                if not in_slime and fwd_nav > 0.15 and abs(rel_ccw) > 0.22:
                    # Only brake if angled off-path toward a genuine >48u lethal slime drop-off
                    # (never stall below the 0.22 deadzone when aligned straight down a safe walkway!)
                    if any(
                        self.nav.is_lethal_slime_drop(x, y, x + math.cos(rad) * dd, y + math.sin(rad) * dd)
                        for dd in (32.0, 60.0)
                    ):
                        fwd_nav = -0.25
                act[0] = fwd_nav
                act[1] = str_nav
                act[2] = turn_deg
                return act

        # 7b. Fallback nearby interactive landmark (strictly when WAD nav graph is unavailable)
        if (self.nav is None or not self.nav.exit_nodes) and self.teacher is not None and self.teacher.landmarks:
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
                    u = 0.5 - (math.tan(rel_ccw) / math.tan(VIZDOOM_FOV_HALF_RAD)) * 0.5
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
                    if supervisor_mode:
                        self._pending_use = ("lm_door", lm_idx, kind)
                    else:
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
            _sc, aim_left, _urg = best_pickup
            act[0] = 0.88 if d_c > 10.0 else 0.35
            act[2] = float(np.clip(aim_left * 62.0, -MAX_TURN_4TIC_DEG, MAX_TURN_4TIC_DEG))
            return act

        # 9. Priority 6: Unstuck recovery if jammed on a corner/door (`+turn` = LEFT!)
        if self.stall_count >= 5:
            self.unstuck_steps = 6
            self.unstuck_turn_sign = 1.0 if (d_l + d_fl) >= (d_r + d_fr) else -1.0
            self.stall_count = 0
            # Try pulsing USE on the first unstuck tick only in standalone mode (never label solid walls USE=1!)
            act[0] = 0.15
            act[2] = self.unstuck_turn_sign * 14.0
            if not supervisor_mode:
                act[4] = 1.0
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
