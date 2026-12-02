"""Unified DOOM environment wrapper supporting:
  1. Real `ViZDoom` scenarios (`my_way_home`, `deadly_corridor`, `basic`, `defend_the_center`,
     `health_gathering`), built-in full DOOM levels (`freedoom1_e1m1`, `freedoom2_map01`),
     and custom `--wad` + `--map` files.
  2. Built-in zero-dependency 3D First-Person Raycaster DOOM Arena (`synthetic`) with brick
     maze walls, glowing medkits, and patrolling demons so the entire closed-loop cognitive map,
     CNN training, and 4-panel video renderer work even without a WAD!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional
import numpy as np


# 18-channel Visual Cortex semantic layout (`DSWGT003`):
#   0..3  : enemy       (L, C, R)
#   3..6  : medkit/armor(L, C, R)
#   6..9  : ammo/key    (L, C, R)
#   9..12 : door/switch (L, C, R)
#  12..15 : exit/goal   (L, C, R)
#  15..18 : wall_prox   (L, C, R)
NUM_GT_SALIENCY_CHANNELS = 18


@dataclass
class EnvStep:
    rgb: np.ndarray  # uint8 [H, W, 3]
    x: float
    y: float
    angle_deg: float
    health: float
    ammo: float
    kills: int
    reward_delta: float
    forward_vel: float
    turn_vel_deg: float
    done: bool
    armor: float = 0.0
    items: int = 0
    level_completed: bool = False
    # Ground-truth 18-channel visual saliency vector (strictly for offline CNN teacher training!)
    gt_saliency: Optional[np.ndarray] = None
    # Ground-truth world object coordinates (strictly for offline eval_suite map metrics!)
    gt_objects: Optional[list[tuple[str, float, float]]] = None


class SyntheticDoomMazeEnv:
    """Fast pure-NumPy 3D raycast first-person DOOM-like maze with rooms, medkits, and enemies."""

    # 11x11 multi-room maze (1 = wall, 0 = open)
    MAZE = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
            [1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.int32,
    )
    CELL_SIZE = 140.0  # Maps 11x11 maze neatly into [-770, +770] DOOM units!

    def __init__(self, width: int = 320, height: int = 200, seed: int = 42):
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _grid_to_world(self, gx: float, gy: float) -> tuple[float, float]:
        half = self.MAZE.shape[0] * 0.5
        return ((gx - half) * self.CELL_SIZE, (gy - half) * self.CELL_SIZE)

    def _world_to_grid(self, x: float, y: float) -> tuple[float, float]:
        half = self.MAZE.shape[0] * 0.5
        return (x / self.CELL_SIZE + half, y / self.CELL_SIZE + half)

    def _is_wall(self, x: float, y: float) -> bool:
        gx, gy = self._world_to_grid(x, y)
        ix, iy = int(math.floor(gx)), int(math.floor(gy))
        if ix < 0 or iy < 0 or ix >= self.MAZE.shape[1] or iy >= self.MAZE.shape[0]:
            return True
        return bool(self.MAZE[iy, ix] != 0)

    def reset(self) -> EnvStep:
        self.x, self.y = self._grid_to_world(5.5, 5.5)
        self.angle_deg = 15.0
        self.health = 75.0
        self.armor = 0.0
        self.ammo = 40.0
        self.kills = 0
        self.items = 0
        self.step_count = 0
        self.medkits = [
            list(self._grid_to_world(2.5, 2.5)),
            list(self._grid_to_world(8.5, 2.5)),
            list(self._grid_to_world(2.5, 8.5)),
            list(self._grid_to_world(8.5, 8.5)),
        ]
        self.enemies = [
            [self._grid_to_world(5.5, 2.5)[0], self._grid_to_world(5.5, 2.5)[1], 60.0],
            [self._grid_to_world(2.5, 5.5)[0], self._grid_to_world(2.5, 5.5)[1], 60.0],
            [self._grid_to_world(8.5, 5.5)[0], self._grid_to_world(8.5, 5.5)[1], 60.0],
        ]
        rgb, gt = self._render_frame()
        return EnvStep(
            rgb=rgb,
            x=self.x,
            y=self.y,
            angle_deg=self.angle_deg,
            health=self.health,
            ammo=self.ammo,
            kills=self.kills,
            reward_delta=0.0,
            forward_vel=0.0,
            turn_vel_deg=0.0,
            done=False,
            armor=self.armor,
            items=self.items,
            gt_saliency=gt,
        )

    def step(
        self,
        move_forward: float,
        strafe: float,
        turn_delta_deg: float,
        attack: bool,
        use_action: bool,
    ) -> EnvStep:
        del use_action
        self.step_count += 1
        prev_x, prev_y = self.x, self.y
        self.angle_deg = (self.angle_deg + float(np.clip(turn_delta_deg, -18.0, 18.0))) % 360.0
        rad = math.radians(self.angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)

        speed = 16.0
        dx = (ca * move_forward - sa * strafe) * speed
        dy = (sa * move_forward + ca * strafe) * speed

        # Sliding collision against maze walls
        nx = self.x + dx
        ny = self.y + dy
        margin = 26.0
        if not self._is_wall(nx + math.copysign(margin, dx), self.y):
            self.x = nx
        if not self._is_wall(self.x, ny + math.copysign(margin, dy)):
            self.y = ny

        fwd_vel = (self.x - prev_x) * ca + (self.y - prev_y) * sa
        reward = 0.01 * max(0.0, fwd_vel / speed)

        # Medkit pickups
        for mk in self.medkits:
            if math.hypot(self.x - mk[0], self.y - mk[1]) < 62.0:
                self.health = min(100.0, self.health + 30.0)
                self.items += 1
                reward += 1.0
                # Respawn medkit in another open cell
                gx = self.rng.choice([2.5, 5.5, 8.5])
                gy = self.rng.choice([2.5, 8.5])
                mk[0], mk[1] = self._grid_to_world(gx, gy)

        # Combat: hitscan fire along player heading
        if attack and self.ammo > 0:
            self.ammo = max(0.0, self.ammo - 1.0)
            for en in self.enemies:
                if en[2] <= 0.0:
                    continue
                dist = math.hypot(en[0] - self.x, en[1] - self.y)
                bearing = math.atan2(en[1] - self.y, en[0] - self.x) - rad
                rel = (bearing + math.pi) % (2 * math.pi) - math.pi
                if abs(rel) < 0.18 and dist < 480.0:
                    en[2] -= 30.0
                    reward += 0.35
                    if en[2] <= 0.0:
                        self.kills += 1
                        reward += 1.5
                        # Respawn demon in another room
                        gx = self.rng.choice([2.5, 8.5])
                        gy = self.rng.choice([2.5, 5.5, 8.5])
                        en[0], en[1] = self._grid_to_world(gx, gy)
                        en[2] = 60.0

        # Enemy gentle patrol & proximity damage
        for idx, en in enumerate(self.enemies):
            t = self.step_count * 0.04 + idx * 2.1
            ex_try = en[0] + math.cos(t) * 3.0
            ey_try = en[1] + math.sin(t) * 3.0
            if not self._is_wall(ex_try, ey_try):
                en[0], en[1] = ex_try, ey_try
            if math.hypot(en[0] - self.x, en[1] - self.y) < 75.0:
                self.health = max(0.0, self.health - 2.0)
                reward -= 0.4

        done = self.health <= 0.0 or self.step_count >= 2100
        rgb, gt = self._render_frame()
        return EnvStep(
            rgb=rgb,
            x=self.x,
            y=self.y,
            angle_deg=self.angle_deg,
            health=self.health,
            ammo=self.ammo,
            kills=self.kills,
            reward_delta=float(reward),
            forward_vel=float(fwd_vel),
            turn_vel_deg=float(turn_delta_deg),
            done=done,
            armor=self.armor,
            items=self.items,
            gt_saliency=gt,
        )

    def _render_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized 3D raycaster rendering walls, floor, ceiling, medkits, and demons."""
        w, h = self.width, self.height
        img = np.zeros((h, w, 3), dtype=np.uint8)
        mid = h // 2
        y_top = np.linspace(38, 18, mid, dtype=np.float32)[:, None, None]
        img[:mid, :, 0] = (y_top * 0.85).astype(np.uint8)[:, :, 0]
        img[:mid, :, 1] = (y_top * 0.80).astype(np.uint8)[:, :, 0]
        img[:mid, :, 2] = (y_top * 0.90).astype(np.uint8)[:, :, 0]
        y_bot = np.linspace(26, 62, h - mid, dtype=np.float32)[:, None, None]
        img[mid:, :, 0] = (y_bot * 0.95).astype(np.uint8)[:, :, 0]
        img[mid:, :, 1] = (y_bot * 0.78).astype(np.uint8)[:, :, 0]
        img[mid:, :, 2] = (y_bot * 0.62).astype(np.uint8)[:, :, 0]

        fov = math.radians(78.0)
        rad = math.radians(self.angle_deg)
        cols = np.arange(w, dtype=np.float32)
        ray_angles = rad + (0.5 - cols / max(w - 1, 1)) * fov
        cos_r = np.cos(ray_angles)
        sin_r = np.sin(ray_angles)

        max_dist = 700.0
        step_sz = 12.0
        n_steps = int(max_dist / step_sz)
        z_buf = np.full(w, max_dist, dtype=np.float32)
        hit = np.zeros(w, dtype=bool)
        hit_side = np.zeros(w, dtype=np.float32)

        half_n = self.MAZE.shape[0] * 0.5
        inv_cell = 1.0 / self.CELL_SIZE
        mh, mw = self.MAZE.shape

        for s in range(1, n_steps + 1):
            d = s * step_sz
            active = ~hit
            if not np.any(active):
                break
            rx = self.x + cos_r[active] * d
            ry = self.y + sin_r[active] * d
            gx = np.floor(rx * inv_cell + half_n).astype(np.int32)
            gy = np.floor(ry * inv_cell + half_n).astype(np.int32)
            oob = (gx < 0) | (gy < 0) | (gx >= mw) | (gy >= mh)
            gx_c = np.clip(gx, 0, mw - 1)
            gy_c = np.clip(gy, 0, mh - 1)
            wall_hit = oob | (self.MAZE[gy_c, gx_c] != 0)
            if np.any(wall_hit):
                active_idx = np.flatnonzero(active)
                newly_hit = active_idx[wall_hit]
                perp = d * np.cos(ray_angles[newly_hit] - rad)
                z_buf[newly_hit] = np.maximum(perp, 16.0)
                hit[newly_hit] = True
                fx = (rx[wall_hit] * inv_cell) % 1.0
                hit_side[newly_hit] = ((fx > 0.08) & (fx < 0.92)).astype(np.float32)

        wall_h = np.clip((self.CELL_SIZE * h * 0.85) / z_buf, 2, h).astype(np.int32)
        shade = np.clip(1.0 - z_buf / max_dist, 0.15, 1.0)
        for x in range(w):
            wh = int(wall_h[x])
            y0 = max(0, mid - wh // 2)
            y1 = min(h, mid + wh // 2)
            sh = float(shade[x]) * (0.85 + 0.15 * float(hit_side[x]))
            img[y0:y1, x, 0] = int(95 * sh)
            img[y0:y1, x, 1] = int(88 * sh)
            img[y0:y1, x, 2] = int(98 * sh)

        # 18-channel ground-truth saliency vector (`DSWGT003` layout):
        # [enemy(3), medkit(3), ammo_key(3), door_switch(3), exit_goal(3), wall_prox(3)]
        gt = np.zeros(NUM_GT_SALIENCY_CHANNELS, dtype=np.float32)
        for z in range(3):
            c0 = (z * w) // 3
            c1 = ((z + 1) * w) // 3
            gt[15 + z] = float(np.clip(1.0 - np.mean(z_buf[c0:c1]) / 320.0, 0.0, 1.0))

        sprites: list[tuple[float, float, float, str]] = []
        for mk in self.medkits:
            dist = math.hypot(mk[0] - self.x, mk[1] - self.y)
            sprites.append((dist, mk[0], mk[1], "medkit"))
        for en in self.enemies:
            if en[2] > 0:
                dist = math.hypot(en[0] - self.x, en[1] - self.y)
                sprites.append((dist, en[0], en[1], "enemy"))
        sprites.sort(key=lambda t: t[0], reverse=True)

        for dist, sx, sy, kind in sprites:
            if dist < 18.0 or dist > max_dist:
                continue
            bearing = math.atan2(sy - self.y, sx - self.x) - rad
            rel = (bearing + math.pi) % (2 * math.pi) - math.pi
            if abs(rel) > fov * 0.55:
                continue
            cx = int((0.5 - rel / fov) * w)
            spr_h = int(np.clip((90.0 * h) / dist, 4, h * 0.85))
            spr_w = max(4, int(spr_h * (0.75 if kind == "enemy" else 0.65)))
            y0 = max(0, mid - spr_h // 2 + (spr_h // 6 if kind == "medkit" else 0))
            y1 = min(h, y0 + spr_h)
            x0 = max(0, cx - spr_w // 2)
            x1 = min(w, cx + spr_w // 2)
            visible_cols = 0
            for px in range(x0, x1):
                if dist < z_buf[px]:
                    visible_cols += 1
                    if kind == "medkit":
                        img[y0:y1, px, 0] = 40
                        img[y0:y1, px, 1] = 235
                        img[y0:y1, px, 2] = 75
                        cy0 = y0 + (y1 - y0) // 3
                        cy1 = y1 - (y1 - y0) // 3
                        if abs(px - cx) <= max(1, spr_w // 6):
                            img[cy0:cy1, px] = [245, 250, 245]
                    else:
                        img[y0:y1, px, 0] = 230
                        img[y0:y1, px, 1] = 42
                        img[y0:y1, px, 2] = 36
                        ey = y0 + (y1 - y0) // 4
                        if abs(px - cx) in (max(1, spr_w // 5), max(1, spr_w // 5) + 1):
                            img[ey : min(h, ey + 2), px] = [255, 220, 40]
            if visible_cols > 0:
                zone = min(2, max(0, int((cx * 3) / max(w, 1))))
                strength = float(np.clip(220.0 / dist, 0.15, 1.0))
                if kind == "enemy":
                    gt[zone] = max(gt[zone], strength)
                else:
                    gt[3 + zone] = max(gt[3 + zone], strength)

        return img, gt

    def close(self) -> None:
        pass


class VizDoomEnv:
    """Real ViZDoom environment wrapper with full-level (`freedoom1_e1m1`, `freedoom2_map01`)
    and custom WAD support, rich odometry/armor/items, and 18-channel offline teacher supervision."""

    SCENARIO_CFG = {
        "my_way_home": "my_way_home.cfg",
        "deadly_corridor": "deadly_corridor.cfg",
        "basic": "basic.cfg",
        "defend_the_center": "defend_the_center.cfg",
        "health_gathering": "health_gathering.cfg",
    }

    FULL_LEVEL_PRESETS = {
        "freedoom1_e1m1": ("freedoom1.wad", "e1m1"),
        "e1m1": ("freedoom1.wad", "e1m1"),
        "freedoom2_map01": ("freedoom2.wad", "map01"),
        "map01": ("freedoom2.wad", "map01"),
    }

    ENEMY_NAMES = {
        "Zombieman",
        "ShotgunGuy",
        "ChaingunGuy",
        "DoomImp",
        "DoomImpBall",
        "Demon",
        "Spectre",
        "Cacodemon",
        "CacodemonBall",
        "BaronOfHell",
        "BaronBall",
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
        "MarineChainsawVzd",
        "MarineBerserk",
        "MarinePistol",
        "MarineShotgun",
        "MarineChaingun",
    }

    MEDKIT_ARMOR_NAMES = {
        "GreenArmor",
        "BlueArmor",
        "Medikit",
        "Stimpack",
        "HealthBonus",
        "ArmorBonus",
        "SoulSphere",
        "MegaSphere",
        "CustomMedikit",
        "Berserk",
    }

    AMMO_KEY_NAMES = {
        "BlueCard",
        "RedCard",
        "YellowCard",
        "BlueSkull",
        "RedSkull",
        "YellowSkull",
        "Shotgun",
        "SuperShotgun",
        "Chaingun",
        "Chainsaw",
        "RocketLauncher",
        "PlasmaRifle",
        "BFG9000",
        "Clip",
        "ClipBox",
        "Shell",
        "ShellBox",
        "RocketAmmo",
        "RocketBox",
        "Cell",
        "CellPack",
        "Backpack",
    }

    def __init__(
        self,
        scenario: str = "my_way_home",
        wad_path: Optional[str] = None,
        doom_map: Optional[str] = None,
        visible: bool = False,
        enable_teacher_buffers: bool = False,
        enable_objects_info: bool = False,
        episode_timeout: int = 4200,
    ):
        import vizdoom as vzd

        self.vzd = vzd
        self.scenario_name = scenario.lower()
        self.enable_teacher_buffers = enable_teacher_buffers
        self.enable_objects_info = enable_objects_info
        self.episode_timeout = episode_timeout
        self.step_count = 0
        self.wad_teacher = None

        self.game = vzd.DoomGame()
        resolved_wad: Optional[Path] = None
        resolved_map: Optional[str] = doom_map

        if wad_path:
            resolved_wad = Path(wad_path)
            if resolved_map is None:
                resolved_map = "map01" if "doom2" in str(wad_path).lower() else "e1m1"
            self.game.set_doom_game_path(str(resolved_wad))
            self.game.set_doom_map(resolved_map)
            self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X200)
            self.game.set_screen_format(vzd.ScreenFormat.RGB24)
            self.game.set_doom_skill(2)  # "Hey, Not Too Rough" for learnable full-level progression
            self.game.set_episode_timeout(episode_timeout)
        elif self.scenario_name in self.FULL_LEVEL_PRESETS:
            wad_file, default_map = self.FULL_LEVEL_PRESETS[self.scenario_name]
            resolved_wad = Path(vzd.__file__).resolve().parent / wad_file
            if not resolved_wad.exists():
                raise FileNotFoundError(f"Bundled WAD not found: {resolved_wad}")
            resolved_map = resolved_map or default_map
            self.game.set_doom_game_path(str(resolved_wad))
            self.game.set_doom_map(resolved_map)
            self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X200)
            self.game.set_screen_format(vzd.ScreenFormat.RGB24)
            self.game.set_doom_skill(2)
            self.game.set_episode_timeout(episode_timeout)
        else:
            cfg_name = self.SCENARIO_CFG.get(self.scenario_name, f"{scenario}.cfg")
            cfg_path = Path(vzd.scenarios_path) / cfg_name
            if not cfg_path.exists():
                raise FileNotFoundError(f"ViZDoom scenario config not found: {cfg_path}")
            self.game.load_config(str(cfg_path))
            self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X200)
            self.game.set_screen_format(vzd.ScreenFormat.RGB24)

        self.is_full_level = resolved_wad is not None
        self.game.set_window_visible(visible)
        self.game.set_sound_enabled(False)
        if enable_teacher_buffers:
            self.game.set_depth_buffer_enabled(True)
            self.game.set_labels_buffer_enabled(True)
            if resolved_wad is not None and resolved_map is not None:
                from doom_spaun.wad_teacher import WadGeometryTeacher

                self.wad_teacher = WadGeometryTeacher(resolved_wad, resolved_map)
        if enable_objects_info:
            self.game.set_objects_info_enabled(True)

        # Uniform 8-button set including edge-triggered USE for doors, switches & exits
        self.buttons = [
            vzd.Button.MOVE_FORWARD,
            vzd.Button.MOVE_BACKWARD,
            vzd.Button.MOVE_LEFT,
            vzd.Button.MOVE_RIGHT,
            vzd.Button.TURN_LEFT,
            vzd.Button.TURN_RIGHT,
            vzd.Button.ATTACK,
            vzd.Button.USE,
        ]
        self.game.set_available_buttons(self.buttons)
        self.game.set_available_game_variables(
            [
                vzd.GameVariable.POSITION_X,
                vzd.GameVariable.POSITION_Y,
                vzd.GameVariable.ANGLE,
                vzd.GameVariable.HEALTH,
                vzd.GameVariable.SELECTED_WEAPON_AMMO,
                vzd.GameVariable.AMMO2,
                vzd.GameVariable.KILLCOUNT,
                vzd.GameVariable.ARMOR,
                vzd.GameVariable.ITEMCOUNT,
            ]
        )
        self.game.init()
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angle = 0.0
        self.last_health = 100.0

    def _read_state(self, reward_delta: float, done: bool) -> EnvStep:
        st = self.game.get_state()
        if st is None:
            level_completed = bool(
                done and self.is_full_level and self.last_health > 0.0 and self.step_count < self.episode_timeout
            )
            return EnvStep(
                rgb=np.zeros((200, 320, 3), dtype=np.uint8),
                x=self.prev_x,
                y=self.prev_y,
                angle_deg=self.prev_angle,
                health=self.last_health if level_completed else 0.0,
                ammo=0.0,
                kills=0,
                reward_delta=float(reward_delta + (5.0 if level_completed else 0.0)),
                forward_vel=0.0,
                turn_vel_deg=0.0,
                done=True,
                armor=0.0,
                items=0,
                level_completed=level_completed,
            )
        rgb = np.ascontiguousarray(st.screen_buffer, dtype=np.uint8)
        gv = st.game_variables
        x = float(gv[0]) if len(gv) > 0 else 0.0
        y = float(gv[1]) if len(gv) > 1 else 0.0
        ang = float(gv[2]) if len(gv) > 2 else 0.0
        hp = float(gv[3]) if len(gv) > 3 else 100.0
        sel_ammo = float(gv[4]) if len(gv) > 4 else -1.0
        ammo2 = float(gv[5]) if len(gv) > 5 else 50.0
        ammo = sel_ammo if sel_ammo >= 0.0 else ammo2
        kills = int(gv[6]) if len(gv) > 6 else 0
        armor = float(gv[7]) if len(gv) > 7 else 0.0
        items = int(gv[8]) if len(gv) > 8 else 0
        self.last_health = hp

        rad = math.radians(ang)
        fwd_vel = (x - self.prev_x) * math.cos(rad) + (y - self.prev_y) * math.sin(rad)
        turn_vel = ((ang - self.prev_angle + 180.0) % 360.0) - 180.0
        self.prev_x, self.prev_y, self.prev_angle = x, y, ang

        gt_saliency: Optional[np.ndarray] = None
        if self.enable_teacher_buffers:
            h, w, _ = rgb.shape
            gt = np.zeros(NUM_GT_SALIENCY_CHANNELS, dtype=np.float32)
            # 1. Wall proximity per L/C/R third from ViZDoom depth buffer in horizon band [22%..66%]
            if st.depth_buffer is not None:
                y0, y1 = int(h * 0.22), int(h * 0.66)
                depth_band = st.depth_buffer[y0:y1, :].astype(np.float32)
                for z in range(3):
                    c0, c1 = (z * w) // 3, ((z + 1) * w) // 3
                    med_d = float(np.percentile(depth_band[:, c0:c1], 35))
                    gt[15 + z] = float(np.clip(math.exp(-med_d / 20.0), 0.0, 1.0))
            # 2. Live enemies, medkits/armor, and ammo/keycards from ViZDoom labels
            if st.labels:
                for lb in st.labels:
                    name = lb.object_name
                    if name.startswith("Dead") or name.startswith("Gib") or name == "DoomPlayer":
                        continue
                    is_enemy = name in self.ENEMY_NAMES
                    is_med = name in self.MEDKIT_ARMOR_NAMES
                    is_ammo_key = name in self.AMMO_KEY_NAMES
                    if not (is_enemy or is_med or is_ammo_key):
                        continue
                    cx = lb.x + 0.5 * lb.width
                    zone = min(2, max(0, int((cx * 3.0) / max(w, 1))))
                    strength = float(np.clip(0.35 + 0.65 * (lb.height / max(h * 0.38, 1.0)), 0.35, 1.0))
                    if is_enemy:
                        gt[zone] = max(gt[zone], strength)
                    elif is_med:
                        gt[3 + zone] = max(gt[3 + zone], strength)
                    else:
                        gt[6 + zone] = max(gt[6 + zone], strength)
            # 3. Doors, switches, lifts & level exit switches from offline WAD geometry teacher!
            if self.wad_teacher is not None:
                door_s, exit_s = self.wad_teacher.project_saliency(
                    x, y, ang, depth_buffer=st.depth_buffer
                )
                gt[9:12] = door_s
                gt[12:15] = exit_s
            gt_saliency = gt

        gt_objects: Optional[list[tuple[str, float, float]]] = None
        if self.enable_objects_info and st.objects:
            gt_objects = [
                (str(o.name), float(o.position_x), float(o.position_y))
                for o in st.objects
                if o.name != "DoomPlayer"
            ]

        return EnvStep(
            rgb=rgb,
            x=x,
            y=y,
            angle_deg=ang,
            health=hp,
            ammo=ammo,
            kills=kills,
            reward_delta=float(reward_delta),
            forward_vel=float(fwd_vel),
            turn_vel_deg=float(turn_vel),
            done=done,
            armor=armor,
            items=items,
            level_completed=False,
            gt_saliency=gt_saliency,
            gt_objects=gt_objects,
        )

    def reset(self) -> EnvStep:
        self.step_count = 0
        self.last_health = 100.0
        self.game.new_episode()
        st = self._read_state(0.0, False)
        self.prev_x, self.prev_y, self.prev_angle = st.x, st.y, st.angle_deg
        return st

    def step(
        self,
        move_forward: float,
        strafe: float,
        turn_delta_deg: float,
        attack: bool,
        use_action: bool,
    ) -> EnvStep:
        self.step_count += 1
        action = [
            move_forward > 0.25,
            move_forward < -0.25,
            strafe < -0.25,
            strafe > 0.25,
            turn_delta_deg > 1.5,
            turn_delta_deg < -1.5,
            bool(attack),
            bool(use_action),
        ]
        reward = float(self.game.make_action(action, 1))
        done = bool(self.game.is_episode_finished())
        return self._read_state(reward, done)

    def close(self) -> None:
        self.game.close()


def make_env(
    scenario: str = "synthetic",
    wad_path: Optional[str] = None,
    doom_map: Optional[str] = None,
    width: int = 320,
    height: int = 200,
    visible: bool = False,
    seed: int = 42,
    enable_teacher_buffers: bool = False,
    enable_objects_info: bool = False,
):
    if scenario.lower() == "synthetic" and wad_path is None:
        return SyntheticDoomMazeEnv(width=width, height=height, seed=seed)
    return VizDoomEnv(
        scenario=scenario,
        wad_path=wad_path,
        doom_map=doom_map,
        visible=visible,
        enable_teacher_buffers=enable_teacher_buffers,
        enable_objects_info=enable_objects_info,
    )
