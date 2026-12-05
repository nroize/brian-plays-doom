"""Unified DOOM environment wrapper supporting:
  1. Real `ViZDoom` scenarios (`my_way_home`, `deadly_corridor`, `basic`, `defend_the_center`,
     `health_gathering`), built-in full DOOM levels (`freedoom1_e1m1`, `freedoom2_map01`),
     and custom `--wad` + `--map` files — using continuous analog `TURN_LEFT_RIGHT_DELTA`
     for sub-degree biological oculomotor/head aiming and egocentric self-motion `(forward_vel, strafe_vel, turn_vel)`.
  2. Built-in zero-dependency 3D First-Person Raycaster DOOM Arena (`synthetic`).

90-Channel Foveated Visual Cortex Semantic Layout (`DSWGT006`, 10 concepts x 9 foveated columns):
  Columns: [0.00, 0.14, 0.27, 0.38, 0.455, 0.545, 0.62, 0.73, 0.86, 1.00] (center fovea = col 4!)
     0..9  : enemy        (living monsters)
     9..18 : projectile   (Imp/Baron/Cacodemon fireballs & rockets!)
    18..27 : medkit       (medkits, stimpacks, armor vests, soulspheres, radsuits)
    27..36 : ammo_weapon  (weapons: Shotgun/Chaingun/etc. & ammo boxes/clips/shells)
    36..45 : keycard      (Red/Blue/Yellow keycards & skull keys!)
    45..54 : door         (unlocked sliding doors via offline WAD teacher)
    54..63 : locked_door  (keyed doors via offline WAD teacher)
    63..72 : switch       (wall switches & pressable lifts via offline WAD teacher)
    72..81 : exit_goal    (level exit switches via offline WAD teacher)
    81..90 : wall         (9-column horizon depth proximity!)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional
import numpy as np

from doom_spaun.wad_teacher import (
    FOVEA_CENTER,
    FOVEA_EDGES,
    NUM_FOVEA_ZONES,
    foveated_zone_from_u,
)


NUM_SEMANTIC_CLASSES = 10
NUM_GT_SALIENCY_CHANNELS = NUM_SEMANTIC_CLASSES * NUM_FOVEA_ZONES  # 90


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
    strafe_vel: float = 0.0
    armor: float = 0.0
    items: int = 0
    level_completed: bool = False
    vel_z: float = 0.0
    selected_weapon: int = 2
    ammo_pools: tuple[float, float, float, float] = (50.0, 0.0, 0.0, 0.0)
    # Ground-truth 90-channel foveated visual saliency (strictly for offline teacher training!)
    gt_saliency: Optional[np.ndarray] = None
    # Ground-truth world object coordinates (strictly for offline eval_suite / dataset collection!)
    gt_objects: Optional[list[tuple[str, float, float]]] = None


class SyntheticDoomMazeEnv:
    """Fast pure-NumPy 3D raycast first-person DOOM-like maze with rooms, medkits, and enemies."""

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
    CELL_SIZE = 140.0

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
            strafe_vel=0.0,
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
        weapon_switch: bool = False,
    ) -> EnvStep:
        del use_action, weapon_switch
        self.step_count += 1
        prev_x, prev_y = self.x, self.y
        self.angle_deg = (self.angle_deg + float(np.clip(turn_delta_deg, -18.0, 18.0))) % 360.0
        rad = math.radians(self.angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)

        speed = 16.0
        # DOOM right vector = (sin, -cos) so positive strafe moves right!
        dx = (ca * move_forward + sa * strafe) * speed
        dy = (sa * move_forward - ca * strafe) * speed

        nx = self.x + dx
        ny = self.y + dy
        margin = 26.0
        if not self._is_wall(nx + math.copysign(margin, dx), self.y):
            self.x = nx
        if not self._is_wall(self.x, ny + math.copysign(margin, dy)):
            self.y = ny

        fwd_vel = (self.x - prev_x) * ca + (self.y - prev_y) * sa
        strafe_vel = (self.x - prev_x) * sa - (self.y - prev_y) * ca
        reward = 0.01 * max(0.0, fwd_vel / speed)

        for mk in self.medkits:
            if math.hypot(self.x - mk[0], self.y - mk[1]) < 62.0:
                self.health = min(100.0, self.health + 30.0)
                self.items += 1
                reward += 1.0
                gx = self.rng.choice([2.5, 5.5, 8.5])
                gy = self.rng.choice([2.5, 8.5])
                mk[0], mk[1] = self._grid_to_world(gx, gy)

        if attack and self.ammo > 0:
            self.ammo = max(0.0, self.ammo - 1.0)
            for en in self.enemies:
                if en[2] <= 0.0:
                    continue
                dist = math.hypot(en[0] - self.x, en[1] - self.y)
                bearing = math.atan2(en[1] - self.y, en[0] - self.x) - rad
                rel = (bearing + math.pi) % (2 * math.pi) - math.pi
                if abs(rel) < 0.16 and dist < 480.0:
                    en[2] -= 30.0
                    reward += 0.35
                    if en[2] <= 0.0:
                        self.kills += 1
                        reward += 1.5
                        gx = self.rng.choice([2.5, 8.5])
                        gy = self.rng.choice([2.5, 5.5, 8.5])
                        en[0], en[1] = self._grid_to_world(gx, gy)
                        en[2] = 60.0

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
            strafe_vel=float(strafe_vel),
            turn_vel_deg=float(turn_delta_deg),
            done=done,
            armor=self.armor,
            items=self.items,
            gt_saliency=gt,
        )

    def _render_frame(self) -> tuple[np.ndarray, np.ndarray]:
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

        # 90-channel foveated ground-truth saliency (`DSWGT006` layout)
        gt = np.zeros(NUM_GT_SALIENCY_CHANNELS, dtype=np.float32)
        for z in range(NUM_FOVEA_ZONES):
            c0 = int(round(FOVEA_EDGES[z] * w))
            c1 = max(c0 + 1, int(round(FOVEA_EDGES[z + 1] * w)))
            gt[81 + z] = float(np.clip(1.0 - np.mean(z_buf[c0:c1]) / 320.0, 0.0, 1.0))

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
                    sh = float(np.clip(1.2 - dist / max_dist, 0.3, 1.0))
                    if kind == "enemy":
                        img[y0:y1, px, 0] = int(235 * sh)
                        img[y0:y1, px, 1] = int(35 * sh)
                        img[y0:y1, px, 2] = int(35 * sh)
                    else:
                        img[y0:y1, px, 0] = int(40 * sh)
                        img[y0:y1, px, 1] = int(235 * sh)
                        img[y0:y1, px, 2] = int(60 * sh)
            if visible_cols > 0:
                u = float(np.clip(cx / max(w, 1), 0.0, 1.0))
                z_col = foveated_zone_from_u(u)
                strength = float(np.clip(1.15 - dist / 460.0, 0.0, 1.0))
                base = 0 if kind == "enemy" else 18
                gt[base + z_col] = max(gt[base + z_col], strength)

        return img, gt

    def close(self) -> None:
        pass


DOOM1_CAMPAIGN_MAPS: tuple[str, ...] = (
    "e1m1",
    "e1m2",
    "e1m3",
    "e1m4",
    "e1m5",
    "e1m6",
    "e1m7",
    "e1m8",
)

DOOM_MAP_TITLES: dict[str, str] = {
    "e1m1": "DOOM E1M1: HANGAR",
    "e1m2": "DOOM E1M2: NUCLEAR PLANT",
    "e1m3": "DOOM E1M3: TOXIN REFINERY",
    "e1m4": "DOOM E1M4: COMMAND CONTROL",
    "e1m5": "DOOM E1M5: PHOBOS LAB",
    "e1m6": "DOOM E1M6: CENTRAL PROCESSING",
    "e1m7": "DOOM E1M7: COMPUTER STATION",
    "e1m8": "DOOM E1M8: PHOBOS ANOMALY",
    "e1m9": "DOOM E1M9: MILITARY BASE",
    "map01": "DOOM II MAP01: ENTRYWAY",
}


class VizDoomEnv:
    """Real ViZDoom environment wrapper with continuous analog aiming (`TURN_LEFT_RIGHT_DELTA`),
    egocentric self-motion `(forward_vel, strafe_vel, turn_vel)`, weapon switching, and 90-ch
    foveated offline teacher supervision."""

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
        "MarineChainsawVzd",
        "MarineBerserk",
        "MarinePistol",
        "MarineShotgun",
        "MarineChaingun",
    }

    PROJECTILE_NAMES = {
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

    MEDKIT_ARMOR_NAMES = {
        "GreenArmor",
        "BlueArmor",
        "Medikit",
        "Stimpack",
        "HealthBonus",
        "ArmorBonus",
        "SoulSphere",
        "Soulsphere",
        "MegaSphere",
        "CustomMedikit",
        "Berserk",
        "RadSuit",
        "BlurSphere",
    }

    KEYCARD_NAMES = {
        "BlueCard",
        "RedCard",
        "YellowCard",
        "BlueSkull",
        "RedSkull",
        "YellowSkull",
    }

    AMMO_WEAPON_NAMES = {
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

    # Backwards-compatible union alias
    AMMO_KEY_NAMES = KEYCARD_NAMES | AMMO_WEAPON_NAMES

    def __init__(
        self,
        scenario: str = "my_way_home",
        wad_path: Optional[str] = None,
        doom_map: Optional[str] = None,
        visible: bool = False,
        enable_teacher_buffers: bool = False,
        enable_objects_info: bool = False,
        episode_timeout: int = 21000,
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
            self.game.set_render_hud(True)
            self.game.set_render_screen_flashes(True)
            self.game.set_episode_start_time(14)
            self.game.set_doom_skill(2)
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
            self.game.set_render_hud(True)
            self.game.set_render_screen_flashes(True)
            self.game.set_episode_start_time(14)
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
            self.game.set_render_hud(True)
            self.game.set_render_screen_flashes(True)

        self.resolved_wad = resolved_wad
        self.current_map = (resolved_map or scenario).lower()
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

        # Continuous analog yaw (`TURN_LEFT_RIGHT_DELTA`) + WASD + ATTACK + USE + SELECT_NEXT_WEAPON
        self.buttons = [
            vzd.Button.MOVE_FORWARD,
            vzd.Button.MOVE_BACKWARD,
            vzd.Button.MOVE_LEFT,
            vzd.Button.MOVE_RIGHT,
            vzd.Button.TURN_LEFT_RIGHT_DELTA,
            vzd.Button.ATTACK,
            vzd.Button.USE,
            vzd.Button.SELECT_NEXT_WEAPON,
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
                vzd.GameVariable.POSITION_Z,
                vzd.GameVariable.SELECTED_WEAPON,
                vzd.GameVariable.AMMO3,
                vzd.GameVariable.AMMO5,
                vzd.GameVariable.AMMO6,
            ]
        )
        self.game.init()
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_z = 0.0
        self.prev_angle = 0.0
        self.last_health = 100.0

    def _read_state(self, reward_delta: float, done: bool) -> EnvStep:
        st = self.game.get_state()
        if st is None:
            level_completed = bool(
                done
                and self.is_full_level
                and (not self.game.is_player_dead())
                and self.last_health > 0.0
                and self.step_count < self.episode_timeout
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
                strafe_vel=0.0,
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
        z = float(gv[9]) if len(gv) > 9 else 0.0
        sel_wpn = int(round(float(gv[10]))) if len(gv) > 10 else 2
        ammo3 = float(gv[11]) if len(gv) > 11 else 0.0
        ammo5 = float(gv[12]) if len(gv) > 12 else 0.0
        ammo6 = float(gv[13]) if len(gv) > 13 else 0.0
        ammo_pools = (ammo2, ammo3, ammo5, ammo6)
        self.last_health = hp

        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        dx = x - self.prev_x
        dy = y - self.prev_y
        dz = z - self.prev_z
        fwd_vel = dx * ca + dy * sa
        strafe_vel = dx * sa - dy * ca  # Body-frame right-positive!
        turn_vel = ((ang - self.prev_angle + 180.0) % 360.0) - 180.0
        self.prev_x, self.prev_y, self.prev_z, self.prev_angle = x, y, z, ang

        gt_saliency: Optional[np.ndarray] = None
        if self.enable_teacher_buffers:
            h, w, _ = rgb.shape
            gt = np.zeros(NUM_GT_SALIENCY_CHANNELS, dtype=np.float32)
            # 1. 9-column foveated wall proximity in horizon band [22%..66%]
            if st.depth_buffer is not None:
                y0, y1 = int(h * 0.22), int(h * 0.66)
                depth_band = st.depth_buffer[y0:y1, :].astype(np.float32)
                for z in range(NUM_FOVEA_ZONES):
                    c0 = int(round(FOVEA_EDGES[z] * w))
                    c1 = max(c0 + 1, int(round(FOVEA_EDGES[z + 1] * w)))
                    med_d = float(np.percentile(depth_band[:, c0:c1], 35))
                    gt[81 + z] = float(np.clip(math.exp(-med_d / 20.0), 0.0, 1.0))

            # 2. Live sprites across 5 distinct object classes in 9 foveated columns!
            if st.labels:
                for lb in st.labels:
                    name = lb.object_name
                    if name.startswith("Dead") or name.startswith("Gib") or name == "DoomPlayer":
                        continue
                    if name in self.ENEMY_NAMES:
                        base = 0
                        min_w, min_h, base_str = 4, 5, 0.72
                    elif name in self.PROJECTILE_NAMES:
                        base = 9
                        min_w, min_h, base_str = 2, 2, 0.86
                    elif name in self.MEDKIT_ARMOR_NAMES:
                        base = 18
                        min_w, min_h, base_str = 4, 4, 0.72
                    elif name in self.AMMO_WEAPON_NAMES:
                        base = 27
                        min_w, min_h, base_str = 4, 4, 0.72
                    elif name in self.KEYCARD_NAMES:
                        base = 36
                        min_w, min_h, base_str = 2, 3, 0.90
                    else:
                        continue
                    if lb.width < min_w or lb.height < min_h:
                        continue
                    u_c = (lb.x + 0.5 * lb.width) / max(float(w), 1.0)
                    u_lo = lb.x / max(float(w), 1.0)
                    u_hi = (lb.x + lb.width) / max(float(w), 1.0)
                    strength = float(
                        np.clip(
                            base_str + (1.0 - base_str) * (lb.height / max(h * 0.28, 1.0)),
                            base_str,
                            1.0,
                        )
                    )
                    z_c = foveated_zone_from_u(u_c)
                    gt[base + z_c] = max(gt[base + z_c], strength)
                    # If target hitbox overlaps central ±4° crosshair fovea [0.455..0.545], lock fovea!
                    if u_lo <= 0.545 and u_hi >= 0.455:
                        gt[base + FOVEA_CENTER] = max(gt[base + FOVEA_CENTER], strength)

            # 3. Offline WAD geometry teacher: door, locked_door, switch, exit_goal!
            if self.wad_teacher is not None:
                door_s, locked_s, switch_s, exit_s = self.wad_teacher.project_saliency(
                    x, y, ang, depth_buffer=st.depth_buffer
                )
                gt[45:54] = door_s
                gt[54:63] = locked_s
                gt[63:72] = switch_s
                gt[72:81] = exit_s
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
            strafe_vel=float(strafe_vel),
            turn_vel_deg=float(turn_vel),
            done=done,
            armor=armor,
            items=items,
            level_completed=False,
            vel_z=float(dz),
            selected_weapon=sel_wpn,
            ammo_pools=ammo_pools,
            gt_saliency=gt_saliency,
            gt_objects=gt_objects,
        )

    def reset(self) -> EnvStep:
        self.step_count = 0
        self.last_health = 100.0
        self.game.new_episode()
        st = self._read_state(0.0, False)
        self.prev_x, self.prev_y, self.prev_angle = st.x, st.y, st.angle_deg
        # Zero frame-0 self-motion so zero-GPS SSP-SLAM starts cleanly at (0, 0, 0)!
        st.forward_vel = 0.0
        st.strafe_vel = 0.0
        st.turn_vel_deg = 0.0
        st.vel_z = 0.0
        return st

    def step(
        self,
        move_forward: float,
        strafe: float,
        turn_delta_deg: float,
        attack: bool,
        use_action: bool,
        weapon_switch: bool = False,
    ) -> EnvStep:
        self.step_count += 1
        # Motor Cortex `turn_delta_deg > 0` = turn LEFT; ViZDoom `TURN_LEFT_RIGHT_DELTA > 0` = turn RIGHT!
        yaw_delta = float(np.clip(-turn_delta_deg, -18.0, 18.0))
        action = [
            1.0 if move_forward > 0.22 else 0.0,
            1.0 if move_forward < -0.22 else 0.0,
            1.0 if strafe < -0.22 else 0.0,
            1.0 if strafe > 0.22 else 0.0,
            yaw_delta,
            1.0 if attack else 0.0,
            1.0 if use_action else 0.0,
            1.0 if weapon_switch else 0.0,
        ]
        reward = float(self.game.make_action(action, 1))
        done = bool(self.game.is_episode_finished())
        return self._read_state(reward, done)

    def set_map(self, doom_map: str) -> EnvStep:
        """Advance to another map inside the loaded WAD (used for sequential campaign play!)."""
        self.current_map = doom_map.lower()
        self.game.set_doom_map(self.current_map)
        if self.enable_teacher_buffers and self.resolved_wad is not None:
            from doom_spaun.wad_teacher import WadGeometryTeacher

            self.wad_teacher = WadGeometryTeacher(self.resolved_wad, self.current_map)
        return self.reset()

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
