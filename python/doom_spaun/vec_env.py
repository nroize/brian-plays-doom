"""Shared-memory vectorized multi-map ViZDoom environment pool (`vec_env.py`).

Strictly `torch`-free (workers import only stdlib + `numpy` + `vizdoom` + `wad_teacher`) so Windows
`spawn` workers never allocate ROCm DLL commit charge (~3 GB/proc).

Key architectural invariants (Phases 1–3):
  - Canonical `160x100` retina (exact 2x2 rounded box-downsample from 16:10 `RES_320X200`,
    100.4 deg HFOV), unified `render_hud=True` and `render_screen_flashes=True`, and
    `episode_start_time=14` on full WADs (skipping ZDoom's weapon-raise freeze).
  - Explicit 4-tic inner loop (`FRAME_SKIP = 4`) matching Rust 35 Hz `MotorCerebellum`:
      * `turn_per_tic = clamp(turn_cmd / 4.0, -9.5, 9.5)` through exact `smooth_cmd` EMA filter
      * `BT_USE` and `SELECT_NEXT_WEAPON` pulsed ONLY on `sub_tic == 0` (`[1, 0, 0, 0]`)
      * 1-tic (`28.6 ms`) RGB frame pair (`sub_tic 2 -> sub_tic 3`) exported in `obs_rgb`
        so Dorsal `ΔRGB` and optical flow never alias at `60 px` and match 35 Hz Rust 1-to-1
      * Per-tic body-frame `(fwd_vel, strafe_vel, turn_vel_deg, dz)` exported in `[B, 4, 4]`
        for aliasing-free HexSSP VCO integration (`<= 18u/tic << L_fine = 60u`) and lift-gated
        proprioceptive wall stamping (`|dz| < 0.5 u/tic`)
  - Flash-immune retinal center-surround `STBAR` keybox patches (`keybox_rgb - bezel_ref_rgb`,
    9 floats) extracted from full `320x200` RGB before downsampling/HUD masking.
  - Zero-GPS interoception (`EGO_DIM = 30`): 4 vestibular (`fwd, strafe, turn, sum(dz)/24`),
    6 vitals/deltas, 4 distinct DOOM ammo pools (`AMMO2, AMMO3, AMMO5, AMMO6`), 7-bit one-hot
    `selected_weapon` (`slot 1..7`), and 9 bezel-diff `STBAR` key RGBs.
  - Exploit-free domain-general reward: total-inventory `AMMO2/3/5/6` + `WEAPON1..7` deltas
    (`weapon_switch` = 0.0 reward!), privileged `o.id` keycard disappearance (`+3.0`/color),
    anti-masochism (`+0.02/HP` heal < `-0.04/HP` dmg), calibrated `-0.005` wasted-ammo penalty.
  - Leak-proof lifecycle: Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), Linux
    `PR_SET_PDEATHSIG`, and cross-platform `os.getppid() != init_ppid` watchdog.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import math
from multiprocessing.connection import Client, Listener
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from typing import Optional
import uuid
import numpy as np

from doom_spaun.wad_teacher import WadGeometryTeacher, WadSpawnSampler

# ---------------------------------------------------------------------------
# Canonical Shared Constants (Single Source of Truth across Phases 1–3)
# ---------------------------------------------------------------------------

SRC_H: int = 200
SRC_W: int = 320
RETINA_H: int = 100
RETINA_W: int = 160
FRAME_SKIP: int = 4

EGO_DIM: int = 30
SUBTIC_DIM: int = 4  # [fwd_vel, strafe_vel, turn_vel_deg, dz]
ACT_DIM: int = 6     # [fwd, strafe, turn_delta_deg_4tic, attack, use, weapon_switch]
REWARD_PARTS_DIM: int = 6  # [combat, survival, pickup, key, exit, living_and_waste]
INFO_DIM: int = 8    # [level_completed, died, kills, items, health, map_idx, sel_wpn, key_bits]

MAX_TURN_DEG_PER_TIC: float = 9.5
MAX_TURN_4TIC_DEG: float = 34.0
MAX_TURN_ACCEL_DEG: float = 4.2

KEY_COLOR_BY_NAME: dict[str, int] = {
    "BlueCard": 0,
    "BlueSkull": 0,
    "YellowCard": 1,
    "YellowSkull": 1,
    "RedCard": 2,
    "RedSkull": 2,
}

# Train / Held-Out Splits (P2-3)
DOOM1_TRAIN_MAPS: tuple[str, ...] = ("e1m1", "e1m2", "e1m3", "e1m4", "e1m6", "e1m9")
DOOM1_HELDOUT_MAPS: tuple[str, ...] = ("e1m5", "e1m7")
DOOM1_BOSS_MAP: str = "e1m8"

FREEDOOM1_HELDOUT_MAPS: tuple[str, ...] = ("e1m5", "e1m7", "e2m2", "e2m4", "e2m6", "e3m2")
FREEDOOM1_TRAIN_MAPS: tuple[str, ...] = (
    "e1m1", "e1m2", "e1m3", "e1m4", "e1m6", "e1m9",
    "e2m1", "e2m3", "e2m5", "e2m7", "e2m9",
    "e3m1", "e3m3", "e3m4",
)
FREEDOOM2_HELDOUT_MAPS: tuple[str, ...] = ("map01", "map02", "map03")

MICRO_SCENARIOS: frozenset[str] = frozenset(
    {
        "basic",
        "simpler_basic",
        "defend_the_center",
        "defend_the_line",
        "health_gathering",
        "health_gathering_supreme",
        "my_way_home",
        "deadly_corridor",
        "take_cover",
    }
)


@dataclass(frozen=True)
class MapEntry:
    """Single playable task/map entry in a multi-map worker pool."""

    kind: str  # "wad" | "micro" | "door_switch_micro"
    name: str  # e.g. "e1m1", "basic", "door_e1m1"
    wad_path: Optional[str] = None
    doom_map: Optional[str] = None
    skill_min: int = 1
    skill_max: int = 3
    episode_timeout_tics: int = 14000
    mid_spawn_prob: float = 0.0
    use_native_reward: bool = False


@dataclass
class VecEnvConfig:
    num_envs: int = 64
    num_workers: int = 8
    maps: list[MapEntry] = field(default_factory=list)
    seed: int = 2026
    frame_skip: int = FRAME_SKIP
    use_smooth_cmd: bool = True
    compute_teacher_actions: bool = False  # Strictly offline warm-start ONLY (never RL/eval!)
    curriculum_stage: Optional[int] = None  # Phase 4.4 geodesic reverse-curriculum (0..3 or None)


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Retinal Downsampling & Flash-Immune STBAR Key Extraction
# ---------------------------------------------------------------------------

def downsample_2x2_box(rgb320: np.ndarray) -> np.ndarray:
    """Exact rounded 2x2 box-downsample from `(200, 320, 3)` to `(100, 160, 3)` `uint8`.
    Matches Rust Phase 3 integer formula `((p00 + p01 + p10 + p11 + 2) >> 2)` bit-for-bit."""
    p00 = rgb320[0::2, 0::2].astype(np.uint16)
    p01 = rgb320[0::2, 1::2].astype(np.uint16)
    p10 = rgb320[1::2, 0::2].astype(np.uint16)
    p11 = rgb320[1::2, 1::2].astype(np.uint16)
    return ((p00 + p01 + p10 + p11 + 2) >> 2).astype(np.uint8)


def extract_stbar_key_patches(rgb320: np.ndarray) -> np.ndarray:
    """Extract 9 flash-immune center-surround `STBAR` keybox RGBs (`keybox_rgb - bezel_ref_rgb`).

    Verified empirically on `RES_320X200` (`render_hud=True, render_screen_flashes=True`):
      - Blue keybox:   `y=171:176, x=239:246`
      - Yellow keybox: `y=181:186, x=239:246`
      - Red keybox:    `y=191:196, x=239:246`
      - Gray bezel:    `y=171:196, x=235:238`
    Cancels pickup/pain screen flash tint to `< 0.001` chroma error while preserving `+0.35` key chroma!
    """
    inv = np.float32(1.0 / 255.0)
    b = rgb320[171:176, 239:246].mean(axis=(0, 1), dtype=np.float32) * inv
    y = rgb320[181:186, 239:246].mean(axis=(0, 1), dtype=np.float32) * inv
    r = rgb320[191:196, 239:246].mean(axis=(0, 1), dtype=np.float32) * inv
    ref = rgb320[171:196, 235:238].mean(axis=(0, 1), dtype=np.float32) * inv
    out = np.empty(9, dtype=np.float32)
    out[0:3] = b - ref
    out[3:6] = y - ref
    out[6:9] = r - ref
    return out


def compute_r_intero_step(
    ego: np.ndarray,
    prev_ammo_ego: np.ndarray,
    seen_key_bits: np.ndarray,
    is_first_mask: np.ndarray,
) -> np.ndarray:
    """Unified pure zero-GPS interoceptive valence `r_intero` (`R3-2`), bit-for-bit identical
    to Rust `brain_model::compute_r_intero`. Accepts batched `[B, 30]` float32 `ego`."""
    cur_ammo = ego[:, 10:14].astype(np.float32, copy=False)
    kp = ego[:, 21:30].reshape(-1, 3, 3)
    chroma = np.sqrt(np.sum(kp * kp, axis=2, dtype=np.float32))
    cur_keys = (
        ((chroma[:, 0] > 0.18).astype(np.uint8) << 0)
        | ((chroma[:, 1] > 0.18).astype(np.uint8) << 1)
        | ((chroma[:, 2] > 0.18).astype(np.uint8) << 2)
    )
    d_hp = ego[:, 6] * np.float32(25.0)
    d_armor = ego[:, 7] * np.float32(25.0)
    d_kills = ego[:, 8]
    d_items = ego[:, 9]
    d_ammo = np.maximum(np.float32(0.0), cur_ammo - prev_ammo_ego)
    ammo_gain = (
        np.float32(1.0) * d_ammo[:, 0]
        + np.float32(2.0) * d_ammo[:, 1]
        + np.float32(6.0) * d_ammo[:, 2]
        + np.float32(3.0) * d_ammo[:, 3]
    )
    newly_seen = cur_keys & (~seen_key_bits & np.uint8(0x7))
    new_keys = (
        ((newly_seen & 1) > 0).astype(np.float32)
        + ((newly_seen & 2) > 0).astype(np.float32)
        + ((newly_seen & 4) > 0).astype(np.float32)
    )
    r_intero = (
        np.float32(1.5) * d_kills
        + np.float32(0.25) * d_items
        + np.float32(0.02) * np.maximum(np.float32(0.0), d_hp)
        - np.float32(0.04) * np.maximum(np.float32(0.0), -d_hp)
        + np.float32(0.02) * np.maximum(np.float32(0.0), d_armor)
        + ammo_gain
        + np.float32(3.0) * new_keys
    ).astype(np.float32)
    first_b = np.asarray(is_first_mask, dtype=bool)
    r_intero = np.where(first_b, np.float32(0.0), r_intero)
    prev_ammo_ego[:] = cur_ammo
    seen_key_bits[:] = np.where(first_b, cur_keys, seen_key_bits | cur_keys)
    return r_intero


class InteroValenceTracker:
    """Zero-GPS batched tracker computing `r_intero` & linear `ammo_spent` identically across Python & Rust."""

    def __init__(self, batch_size: int) -> None:
        self.batch_size = int(batch_size)
        self.prev_ammo = np.zeros((self.batch_size, 4), dtype=np.float32)
        self.seen_keys = np.zeros((self.batch_size,), dtype=np.uint8)
        self.last_ammo_spent = np.zeros((self.batch_size,), dtype=np.float32)

    def reset_from_ego(self, ego: np.ndarray) -> np.ndarray:
        self.last_ammo_spent.fill(0.0)
        return compute_r_intero_step(
            ego, self.prev_ammo, self.seen_keys, np.ones(self.batch_size, dtype=bool)
        )

    def step(self, ego: np.ndarray, reset_mask: np.ndarray) -> np.ndarray:
        # Snapshot linear `prev_ammo` BEFORE `compute_r_intero_step` overwrites `self.prev_ammo`!
        cur_ammo = ego[:, 10:14].astype(np.float32, copy=False)
        d_spent = np.maximum(np.float32(0.0), self.prev_ammo - cur_ammo)
        ammo_spent = np.clip(
            np.float32(70.0) * d_spent[:, 0]
            + np.float32(25.0) * d_spent[:, 1]
            + np.float32(50.0) * d_spent[:, 2]
            + np.float32(30.0) * d_spent[:, 3],
            np.float32(0.0),
            np.float32(2.0),
        ).astype(np.float32)
        first_b = np.asarray(reset_mask, dtype=bool)
        self.last_ammo_spent[:] = np.where(first_b, np.float32(0.0), ammo_spent)
        return compute_r_intero_step(ego, self.prev_ammo, self.seen_keys, reset_mask)


# ---------------------------------------------------------------------------
# Platform-Specific Leak-Proof Process Lifecycle Helpers
# ---------------------------------------------------------------------------

class _Win32JobGuard:
    """Assigns child processes to a Win32 Job Object with `KILL_ON_JOB_CLOSE`."""

    def __init__(self) -> None:
        self._handle = None
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job,
                9,  # JobObjectExtendedLimitInformation
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = job
            else:
                kernel32.CloseHandle(job)
        except Exception:
            self._handle = None

    def assign(self, pid: int) -> None:
        if self._handle is None or sys.platform != "win32":
            return
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            h_proc = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
            if h_proc:
                kernel32.AssignProcessToJobObject(self._handle, h_proc)
                kernel32.CloseHandle(h_proc)
        except Exception:
            pass

    def close(self) -> None:
        if self._handle is not None and sys.platform == "win32":
            try:
                import ctypes

                ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _enable_linux_pdeathsig() -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Single ViZDoom Instance Managed Inside a Worker Process
# ---------------------------------------------------------------------------

def _entry_sig(entry: MapEntry) -> tuple[str, Optional[str], Optional[str]]:
    """Process-reuse signature: entries sharing a signature swap maps via `set_doom_map()`
    with ZERO `game.close()` / `g.init()` subprocess respawns."""
    return (entry.kind, entry.wad_path, entry.doom_map if entry.kind == "micro" else None)


class _SingleManagedEnv:
    """One ViZDoom instance inside a `torch`-free worker process."""

    def __init__(
        self,
        env_idx: int,
        maps: list[MapEntry],
        samplers: dict[tuple[str, str], WadSpawnSampler],
        rng: np.random.Generator,
        frame_skip: int = FRAME_SKIP,
        use_smooth_cmd: bool = True,
        teachers: Optional[dict[tuple[str, str], WadGeometryTeacher]] = None,
        compute_teacher_actions: bool = False,
        curriculum_stage: Optional[int] = None,
        pin_wad: bool = False,
    ) -> None:
        import vizdoom as vzd

        self.vzd = vzd
        self.env_idx = env_idx
        self.maps = maps
        self.samplers = samplers
        self.teachers = teachers or {}
        self.curriculum_stage: Optional[int] = curriculum_stage
        self.compute_teacher_actions = compute_teacher_actions
        self.offline_teacher = None
        if compute_teacher_actions:
            from doom_spaun.offline_teacher import OfflineMultiMapTeacher

            self.offline_teacher = OfflineMultiMapTeacher(rng=rng)
        self.rng = rng
        self.frame_skip = frame_skip
        self.use_smooth_cmd = use_smooth_cmd

        self.game: Optional[vzd.DoomGame] = None
        self.cur_map_idx: int = env_idx % len(maps)
        self.cur_entry: MapEntry = maps[self.cur_map_idx]
        self._loaded_signature: Optional[tuple[str, Optional[str], Optional[str]]] = None
        self._pin_wad: bool = bool(pin_wad)
        self._pinned_sig: Optional[tuple[str, Optional[str], Optional[str]]] = (
            _entry_sig(self.cur_entry) if self._pin_wad else None
        )

        # Neuromuscular filter state (exact match to Rust MotorCerebellum)
        self.smooth_fwd: float = 0.0
        self.smooth_str: float = 0.0
        self.smooth_turn: float = 0.0

        # Previous state trackers (strictly zero-GPS relative deltas)
        self.prev_x: float = 0.0
        self.prev_y: float = 0.0
        self.prev_z: float = 0.0
        self.prev_ang: float = 0.0
        self.prev_hp: float = 100.0
        self.prev_armor: float = 0.0
        self.prev_kills: int = 0
        self.prev_items: int = 0
        self.prev_hits: int = 0
        self.prev_ammo_pools: np.ndarray = np.zeros(4, dtype=np.float32)  # AMMO2, AMMO3, AMMO5, AMMO6
        self.prev_wpn_count: int = 0
        self.last_health: float = 100.0
        self.step_count: int = 0
        self.max_steps: int = 3500

        # Privileged keycard ID tracking (training reward ONLY, never exposed to obs)
        self.initial_key_ids: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
        self.acquired_key_mask: int = 0

        # Optional door_switch_micro crossing plane (mx, my, into_nx, into_ny)
        self.door_goal: Optional[tuple[float, float, float, float]] = None

        self._init_game_for_entry(self.cur_entry)

    def _init_game_for_entry(self, entry: MapEntry) -> None:
        vzd = self.vzd
        sig = _entry_sig(entry)
        if self.game is not None and self._loaded_signature == sig:
            if entry.kind in ("wad", "door_switch_micro") and entry.doom_map is not None:
                self.game.set_doom_map(entry.doom_map)
                skill = int(self.rng.integers(entry.skill_min, entry.skill_max + 1))
                self.game.set_doom_skill(skill)
                self.game.set_episode_timeout(entry.episode_timeout_tics)
            return

        if self.game is not None:
            try:
                self.game.close()
            except Exception:
                pass
            self.game = None

        g = vzd.DoomGame()
        if entry.kind in ("wad", "door_switch_micro"):
            assert entry.wad_path is not None and entry.doom_map is not None
            g.set_doom_game_path(str(entry.wad_path))
            g.set_doom_map(entry.doom_map)
            skill = int(self.rng.integers(entry.skill_min, entry.skill_max + 1))
            g.set_doom_skill(skill)
            if entry.kind == "door_switch_micro":
                g.add_game_args("-nomonsters")
            g.set_episode_timeout(entry.episode_timeout_tics)
            g.set_episode_start_time(14)
            g.set_objects_info_enabled(True)
        elif entry.kind == "weapon_switch_micro":
            cfg_path = Path(vzd.scenarios_path) / "defend_the_center.cfg"
            if not cfg_path.exists():
                raise FileNotFoundError(f"ViZDoom scenario cfg not found: {cfg_path}")
            g.load_config(str(cfg_path))
            g.set_episode_timeout(entry.episode_timeout_tics)
        else:
            cfg_path = Path(vzd.scenarios_path) / f"{entry.name}.cfg"
            if not cfg_path.exists():
                raise FileNotFoundError(f"ViZDoom scenario cfg not found: {cfg_path}")
            g.load_config(str(cfg_path))

        # Canonical camera & HUD across ALL maps and micro-scenarios (P1-3)
        g.set_screen_resolution(vzd.ScreenResolution.RES_320X200)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_render_hud(True)
        g.set_render_screen_flashes(True)
        g.set_window_visible(False)
        g.set_sound_enabled(False)
        if self.compute_teacher_actions:
            g.set_depth_buffer_enabled(True)
            g.set_labels_buffer_enabled(True)

        g.set_available_buttons(
            [
                vzd.Button.MOVE_FORWARD,
                vzd.Button.MOVE_BACKWARD,
                vzd.Button.MOVE_LEFT,
                vzd.Button.MOVE_RIGHT,
                vzd.Button.TURN_LEFT_RIGHT_DELTA,
                vzd.Button.ATTACK,
                vzd.Button.USE,
                vzd.Button.SELECT_NEXT_WEAPON,
            ]
        )
        g.set_available_game_variables(
            [
                vzd.GameVariable.POSITION_X,       # 0
                vzd.GameVariable.POSITION_Y,       # 1
                vzd.GameVariable.POSITION_Z,       # 2
                vzd.GameVariable.ANGLE,            # 3
                vzd.GameVariable.HEALTH,           # 4
                vzd.GameVariable.ARMOR,            # 5
                vzd.GameVariable.KILLCOUNT,        # 6
                vzd.GameVariable.ITEMCOUNT,        # 7
                vzd.GameVariable.HITCOUNT,         # 8
                vzd.GameVariable.SELECTED_WEAPON,  # 9
                vzd.GameVariable.AMMO2,            # 10 (Bullets)
                vzd.GameVariable.AMMO3,            # 11 (Shells)
                vzd.GameVariable.AMMO5,            # 12 (Rockets)
                vzd.GameVariable.AMMO6,            # 13 (Cells)
                vzd.GameVariable.WEAPON1,          # 14 (Fist=1, +Chainsaw=2)
                vzd.GameVariable.WEAPON2,          # 15 (Pistol)
                vzd.GameVariable.WEAPON3,          # 16 (Shotgun)
                vzd.GameVariable.WEAPON4,          # 17 (Chaingun)
                vzd.GameVariable.WEAPON5,          # 18 (Rocket)
                vzd.GameVariable.WEAPON6,          # 19 (Plasma)
                vzd.GameVariable.WEAPON7,          # 20 (BFG)
            ]
        )
        g.init()
        self.game = g
        self._loaded_signature = sig
        timeout_tics = int(g.get_episode_timeout())
        if timeout_tics <= 0:
            timeout_tics = entry.episode_timeout_tics
        self.max_steps = max(1, timeout_tics // self.frame_skip)

    def _parse_gv(self, gv) -> tuple[float, float, float, float, float, float, int, int, int, int, np.ndarray, int]:
        x = float(gv[0])
        y = float(gv[1])
        z = float(gv[2])
        ang = float(gv[3])
        hp = float(gv[4])
        armor = float(gv[5])
        kills = int(gv[6])
        items = int(gv[7])
        hits = int(gv[8])
        sel_wpn = int(round(float(gv[9])))
        ammo_pools = np.array([float(gv[10]), float(gv[11]), float(gv[12]), float(gv[13])], dtype=np.float32)
        wpn_count = int(sum(int(round(float(gv[i]))) for i in range(14, 21)))
        return x, y, z, ang, hp, armor, kills, items, hits, sel_wpn, ammo_pools, wpn_count

    def _record_initial_keys(self, st) -> None:
        self.initial_key_ids = {0: set(), 1: set(), 2: set()}
        self.acquired_key_mask = 0
        if st is None or not getattr(st, "objects", None):
            return
        for obj in st.objects:
            col = KEY_COLOR_BY_NAME.get(obj.name)
            if col is not None:
                self.initial_key_ids[col].add(int(obj.id))

    def _check_new_keys(self, st) -> int:
        """Return number of newly acquired key colors (`o.id` disappearance, `R2-3`)."""
        if st is None or self.game is None or self.game.is_player_dead():
            return 0
        objs = getattr(st, "objects", None)
        if objs is None:
            return 0
        present_ids = {int(o.id) for o in objs if o.name in KEY_COLOR_BY_NAME}
        newly = 0
        for col in (0, 1, 2):
            if self.acquired_key_mask & (1 << col):
                continue
            init_ids = self.initial_key_ids[col]
            if not init_ids:
                continue
            # Any initial key object of this color vanished -> picked up!
            if any(kid not in present_ids for kid in init_ids):
                self.acquired_key_mask |= (1 << col)
                newly += 1
        return newly

    def _build_ego(
        self,
        subtic_motion: np.ndarray,
        hp: float,
        armor: float,
        d_hp: float,
        d_armor: float,
        d_kills: int,
        d_items: int,
        ammo_pools: np.ndarray,
        sel_wpn: int,
        key_patches: np.ndarray,
    ) -> np.ndarray:
        ego = np.zeros(EGO_DIM, dtype=np.float32)
        ego[0] = float(np.clip(subtic_motion[:, 0].mean() / 16.0, -1.5, 1.5))
        ego[1] = float(np.clip(subtic_motion[:, 1].mean() / 16.0, -1.5, 1.5))
        ego[2] = float(np.clip(subtic_motion[:, 2].mean() / MAX_TURN_DEG_PER_TIC, -1.5, 1.5))
        ego[3] = float(np.clip(subtic_motion[:, 3].sum() / 24.0, -1.0, 1.0))
        ego[4] = float(np.clip(hp / 100.0, 0.0, 2.0))
        ego[5] = float(np.clip(armor / 100.0, 0.0, 2.0))
        ego[6] = float(np.clip(d_hp / 25.0, -2.0, 2.0))
        ego[7] = float(np.clip(d_armor / 25.0, -2.0, 2.0))
        ego[8] = float(np.clip(float(d_kills), 0.0, 4.0))
        ego[9] = float(np.clip(float(d_items), 0.0, 4.0))
        ego[10] = float(np.clip(ammo_pools[0] / 200.0, 0.0, 2.0))
        ego[11] = float(np.clip(ammo_pools[1] / 50.0, 0.0, 2.0))
        ego[12] = float(np.clip(ammo_pools[2] / 50.0, 0.0, 2.0))
        ego[13] = float(np.clip(ammo_pools[3] / 300.0, 0.0, 2.0))
        if 1 <= sel_wpn <= 7:
            ego[14 + (sel_wpn - 1)] = 1.0
        ego[21:30] = key_patches
        return ego

    def reset(
        self,
        rgb_slot: np.ndarray,
        subtic_slot: np.ndarray,
        ego_slot: np.ndarray,
        info_slot: np.ndarray,
        force_map_idx: Optional[int] = None,
        teacher_slot: Optional[np.ndarray] = None,
    ) -> None:
        if force_map_idx is not None:
            self.cur_map_idx = int(force_map_idx) % len(self.maps)
            if self._pin_wad:
                self._pinned_sig = _entry_sig(self.maps[self.cur_map_idx])
        elif len(self.maps) > 1:
            if self._pinned_sig is not None:
                same_sig = [i for i, m in enumerate(self.maps) if _entry_sig(m) == self._pinned_sig]
                if same_sig:
                    self.cur_map_idx = same_sig[int(self.rng.integers(0, len(same_sig)))]
                else:
                    self.cur_map_idx = int(self.rng.integers(0, len(self.maps)))
            else:
                self.cur_map_idx = int(self.rng.integers(0, len(self.maps)))
        self.cur_entry = self.maps[self.cur_map_idx]
        self._init_game_for_entry(self.cur_entry)

        assert self.game is not None
        self.game.set_seed(int(self.rng.integers(1, 2_000_000_000)))
        self.game.new_episode()
        self.smooth_fwd = 0.0
        self.smooth_str = 0.0
        self.smooth_turn = 0.0
        self.step_count = 0
        self.door_goal = None

        # Optional mid-level WAD warp spawn or door_switch_micro spawn
        if self.cur_entry.kind == "weapon_switch_micro":
            # Spawn facing enemies in a simple arena with Fist (W1) selected + loaded Shotgun (W3) in inventory
            # (take pistol so DOOM never auto-switches off Fist, and 1 pulse of SELECT_NEXT_WEAPON equips W3!)
            self.game.send_game_command("sv_cheats 1")
            self.game.send_game_command("give fist")
            self.game.send_game_command("give shotgun")
            self.game.send_game_command("give shellbox")
            self.game.send_game_command("take pistol")
            self.game.make_action([0.0] * 8, 2)
            self.game.send_game_command("use fist")
            for _ in range(26):
                self.game.make_action([0.0] * 8, 1)
                st_f = self.game.get_state()
                if st_f is not None and int(round(float(st_f.game_variables[9]))) == 1:
                    break
        elif self.cur_entry.kind == "door_switch_micro" and self.cur_entry.wad_path and self.cur_entry.doom_map:
            sampler = self.samplers.get((self.cur_entry.wad_path, self.cur_entry.doom_map.upper()))
            if sampler is not None and sampler.door_anchors:
                idx = int(self.rng.integers(0, len(sampler.door_anchors)))
                sx, sy, face_deg, mx, my, inx, iny = sampler.door_anchors[idx]
                self.game.send_game_command("sv_cheats 1")
                self.game.send_game_command(f"warp {int(round(sx))} {int(round(sy))}")
                self.game.make_action([0.0] * 8, 1)
                st_w = self.game.get_state()
                if st_w is not None:
                    cur_ang = float(st_w.game_variables[3])
                    jitter = float(self.rng.uniform(-35.0, 35.0))
                    target_ang = (face_deg + jitter) % 360.0
                    diff = ((target_ang - cur_ang + 180.0) % 360.0) - 180.0
                    self.game.make_action([0.0, 0.0, 0.0, 0.0, -diff, 0.0, 0.0, 0.0], 1)
                self.door_goal = (mx, my, inx, iny)
        elif (
            self.cur_entry.kind == "wad"
            and self.curriculum_stage is not None
            and self.cur_entry.wad_path
            and self.cur_entry.doom_map
        ):
            # Phase 4.4 Generalized Geodesic Reverse-Curriculum (`d_goal` at key_mask=0, legally clearable!)
            sampler = self.samplers.get((self.cur_entry.wad_path, self.cur_entry.doom_map.upper()))
            if sampler is not None:
                c_spawn = sampler.sample_curriculum_spawn(int(self.curriculum_stage), self.rng)
                if c_spawn is not None:
                    sx, sy, sang, _d_goal, dist_start = c_spawn
                    self.game.send_game_command("sv_cheats 1")
                    self.game.send_game_command(f"warp {int(round(sx))} {int(round(sy))}")
                    self.game.make_action([0.0] * 8, 1)
                    st_w = self.game.get_state()
                    if st_w is not None:
                        cur_ang = float(st_w.game_variables[3])
                        target_ang = (sang + float(self.rng.uniform(-75.0, 75.0))) % 360.0
                        diff = ((target_ang - cur_ang + 180.0) % 360.0) - 180.0
                        self.game.make_action([0.0, 0.0, 0.0, 0.0, -diff, 0.0, 0.0, 0.0], 1)

                    # `R3-4` / `R4-4` Mid-Map Loadout Randomization (strictly on warped mid-map spawns
                    # with dist_start > 600u — NEVER natural spawns or eval; preserves `key_mask = 0`!
                    # 25% W3 Shotgun, 15% W4 Chaingun, 60% natural W2 Pistol so W2 stays fluent!)
                    if int(self.curriculum_stage) in (0, 1, 2, 3) and dist_start > 600.0:
                        u_lo = float(self.rng.random())
                        target_wpn = 0
                        if u_lo < 0.25:
                            self.game.send_game_command("give shotgun")
                            self.game.send_game_command("give shells")
                            self.game.send_game_command("use shotgun")
                            target_wpn = 3
                        elif u_lo < 0.40:
                            self.game.send_game_command("give chaingun")
                            self.game.send_game_command("give clipbox")
                            self.game.send_game_command("use chaingun")
                            target_wpn = 4
                        if target_wpn > 0:
                            for _ in range(18):
                                self.game.make_action([0.0] * 8, 1)
                                st_l = self.game.get_state()
                                if st_l is not None and int(round(float(st_l.game_variables[9]))) == target_wpn:
                                    break
        elif (
            self.cur_entry.kind == "wad"
            and self.cur_entry.mid_spawn_prob > 0.0
            and self.cur_entry.wad_path
            and self.cur_entry.doom_map
            and float(self.rng.random()) < self.cur_entry.mid_spawn_prob
        ):
            sampler = self.samplers.get((self.cur_entry.wad_path, self.cur_entry.doom_map.upper()))
            if sampler is not None and sampler.safe_spawns:
                idx = int(self.rng.integers(0, len(sampler.safe_spawns)))
                sx, sy, sang = sampler.safe_spawns[idx]
                self.game.send_game_command("sv_cheats 1")
                self.game.send_game_command(f"warp {int(round(sx))} {int(round(sy))}")
                self.game.make_action([0.0] * 8, 1)
                st_w = self.game.get_state()
                if st_w is not None:
                    cur_ang = float(st_w.game_variables[3])
                    target_ang = (sang + float(self.rng.uniform(-90.0, 90.0))) % 360.0
                    diff = ((target_ang - cur_ang + 180.0) % 360.0) - 180.0
                    self.game.make_action([0.0, 0.0, 0.0, 0.0, -diff, 0.0, 0.0, 0.0], 1)

        st = self.game.get_state()
        if st is None:
            # Extremely rare warp onto death/hazard fallback -> clean natural episode
            self.game.new_episode()
            self.door_goal = None
            st = self.game.get_state()

        assert st is not None
        rgb320 = np.ascontiguousarray(st.screen_buffer, dtype=np.uint8)
        rgb160 = downsample_2x2_box(rgb320)
        key_patches = extract_stbar_key_patches(rgb320)
        x, y, z, ang, hp, armor, kills, items, hits, sel_wpn, ammo_pools, wpn_count = self._parse_gv(st.game_variables)

        # Anchor relative deltas AFTER any frame-0 warp + settle tic!
        self.prev_x, self.prev_y, self.prev_z, self.prev_ang = x, y, z, ang
        self.prev_hp, self.prev_armor = hp, armor
        self.prev_kills, self.prev_items, self.prev_hits = kills, items, hits
        self.prev_ammo_pools = ammo_pools.copy()
        self.prev_wpn_count = wpn_count
        self.last_health = hp
        self._record_initial_keys(st)

        rgb_slot[0] = rgb160
        rgb_slot[1] = rgb160
        subtic_slot.fill(0.0)
        ego_slot[:] = self._build_ego(
            subtic_slot, hp, armor, 0.0, 0.0, 0, 0, ammo_pools, sel_wpn, key_patches
        )
        info_slot[:] = np.array(
            [0.0, 0.0, float(kills), float(items), hp, float(self.cur_map_idx), float(sel_wpn), 0.0],
            dtype=np.float32,
        )
        if self.offline_teacher is not None:
            wt = None
            if self.cur_entry.wad_path and self.cur_entry.doom_map:
                wt = self.teachers.get((self.cur_entry.wad_path, self.cur_entry.doom_map.upper()))
            self.offline_teacher.reset(wt, x, y)
            if teacher_slot is not None:
                owned_wpns = np.array([float(st.game_variables[i]) for i in range(14, 21)], dtype=np.float32)
                teacher_slot[:] = self.offline_teacher.compute_action(
                    st, x, y, ang, hp, sel_wpn, ammo_pools, owned_wpns, self.acquired_key_mask,
                    prev_exec_act=None, supervisor_mode=True,
                )

    def step(
        self,
        act: np.ndarray,
        rgb_slot: np.ndarray,
        subtic_slot: np.ndarray,
        ego_slot: np.ndarray,
        info_slot: np.ndarray,
        reward_parts_slot: np.ndarray,
        teacher_slot: Optional[np.ndarray] = None,
    ) -> tuple[float, bool, bool]:
        assert self.game is not None
        self.step_count += 1
        raw_fwd = float(np.clip(act[0], -1.0, 1.0))
        raw_str = float(np.clip(act[1], -1.0, 1.0))
        target_turn_tic = float(np.clip(act[2] / float(self.frame_skip), -MAX_TURN_DEG_PER_TIC, MAX_TURN_DEG_PER_TIC))
        want_attack = bool(act[3] > 0.5)
        want_use = bool(act[4] > 0.5)
        want_wpn_sw = bool(act[5] > 0.5)

        subtic_slot.fill(0.0)
        native_reward_sum = 0.0
        rgb_t2: Optional[np.ndarray] = None
        rgb_t3: Optional[np.ndarray] = None
        last_rgb320: Optional[np.ndarray] = None
        last_st = None
        finished = False
        door_crossed = False

        for s in range(self.frame_skip):
            if self.use_smooth_cmd:
                self.smooth_fwd = 0.50 * self.smooth_fwd + 0.50 * raw_fwd
                self.smooth_str = 0.45 * self.smooth_str + 0.55 * raw_str
                filt_turn = 0.48 * self.smooth_turn + 0.52 * target_turn_tic
                t_step = float(np.clip(filt_turn - self.smooth_turn, -MAX_TURN_ACCEL_DEG, MAX_TURN_ACCEL_DEG))
                self.smooth_turn = float(np.clip(self.smooth_turn + t_step, -MAX_TURN_DEG_PER_TIC, MAX_TURN_DEG_PER_TIC))
                clean_turn = 0.0 if (abs(self.smooth_turn) < 0.30 and abs(target_turn_tic) < 0.30) else self.smooth_turn
                cmd_fwd = self.smooth_fwd
                cmd_str = self.smooth_str
            else:
                cmd_fwd = raw_fwd
                cmd_str = raw_str
                clean_turn = target_turn_tic

            # Motor convention: +turn = LEFT; ViZDoom TURN_LEFT_RIGHT_DELTA > 0 = RIGHT!
            yaw_delta = float(np.clip(-clean_turn, -MAX_TURN_DEG_PER_TIC, MAX_TURN_DEG_PER_TIC))
            tic_action = [
                1.0 if cmd_fwd > 0.22 else 0.0,
                1.0 if cmd_fwd < -0.22 else 0.0,
                1.0 if cmd_str < -0.22 else 0.0,
                1.0 if cmd_str > 0.22 else 0.0,
                yaw_delta,
                1.0 if want_attack else 0.0,
                1.0 if (want_use and s == 0) else 0.0,       # Rising-edge pulse ONLY on sub_tic 0!
                1.0 if (want_wpn_sw and s == 0) else 0.0,    # Rising-edge pulse ONLY on sub_tic 0!
            ]
            try:
                native_reward_sum += float(self.game.make_action(tic_action, 1))
                finished = bool(self.game.is_episode_finished())
                st = self.game.get_state()
            except Exception:
                # Rare Windows ViZDoom subprocess exit under 128-env load: cleanly restart slot & truncate!
                self.close()
                self._loaded_signature = None
                reward_parts_slot.fill(0.0)
                info_slot[:] = np.array(
                    [0.0, 0.0, float(self.prev_kills), float(self.prev_items), float(self.prev_hp),
                     float(self.cur_map_idx), 2.0, float(self.acquired_key_mask)],
                    dtype=np.float32,
                )
                term_info = info_slot.copy()
                self.reset(rgb_slot, subtic_slot, ego_slot, info_slot, teacher_slot=teacher_slot)
                info_slot[:] = term_info
                return 0.0, False, True

            if st is not None:
                last_st = st
                gv = st.game_variables
                x, y, z, ang = float(gv[0]), float(gv[1]), float(gv[2]), float(gv[3])
                rad = math.radians(ang)
                ca, sa = math.cos(rad), math.sin(rad)
                dx = x - self.prev_x
                dy = y - self.prev_y
                dz = z - self.prev_z
                fwd_v = dx * ca + dy * sa
                str_v = dx * sa - dy * ca
                turn_v = ((ang - self.prev_ang + 180.0) % 360.0) - 180.0
                self.prev_x, self.prev_y, self.prev_z, self.prev_ang = x, y, z, ang
                subtic_slot[s, 0] = fwd_v
                subtic_slot[s, 1] = str_v
                subtic_slot[s, 2] = turn_v
                subtic_slot[s, 3] = dz
                self.last_health = float(gv[4])

                if s == self.frame_skip - 2:
                    rgb_t2 = downsample_2x2_box(np.ascontiguousarray(st.screen_buffer, dtype=np.uint8))
                elif s == self.frame_skip - 1:
                    last_rgb320 = np.ascontiguousarray(st.screen_buffer, dtype=np.uint8)
                    rgb_t3 = downsample_2x2_box(last_rgb320)

                if self.door_goal is not None:
                    mx, my, inx, iny = self.door_goal
                    if (x - mx) * inx + (y - my) * iny > 56.0:
                        door_crossed = True
                        finished = True
                        break
            if finished:
                break

        # Evaluate termination / truncation / rewards
        is_full_wad = self.cur_entry.kind == "wad"
        died = bool(self.game.is_player_dead())
        level_completed = False
        if door_crossed:
            level_completed = True
        elif finished and is_full_wad and (not died) and self.last_health > 0.0 and self.step_count < self.max_steps:
            level_completed = True

        # Only genuine horizon timeouts are truncations; any early ViZDoom episode completion
        # (monster killed in basic, vest reached in my_way_home/deadly_corridor, level exit, death) is terminal!
        hit_timeout = self.step_count >= self.max_steps
        truncated = bool(hit_timeout and (not died) and (not level_completed))
        terminated = bool((died or level_completed or finished) and not truncated)

        reward_parts_slot.fill(0.0)
        if last_st is not None:
            _x, _y, _z, _ang, hp, armor, kills, items, hits, sel_wpn, ammo_pools, wpn_count = self._parse_gv(
                last_st.game_variables
            )
            d_hp = hp - self.prev_hp
            d_armor = armor - self.prev_armor
            d_kills = max(0, kills - self.prev_kills)
            d_items = max(0, items - self.prev_items)
            d_hits = max(0, hits - self.prev_hits)
            d_ammo = ammo_pools - self.prev_ammo_pools
            d_wpn = max(0, wpn_count - self.prev_wpn_count)
            new_keys = self._check_new_keys(last_st) if is_full_wad else 0

            self.prev_hp, self.prev_armor = hp, armor
            self.prev_kills, self.prev_items, self.prev_hits = kills, items, hits
            self.prev_ammo_pools = ammo_pools.copy()
            self.prev_wpn_count = wpn_count
        else:
            hp = self.last_health if level_completed else 0.0
            armor = self.prev_armor
            kills, items, sel_wpn = self.prev_kills, self.prev_items, -1
            ammo_pools = self.prev_ammo_pools
            d_hp = hp - self.prev_hp
            d_armor, d_kills, d_items, d_hits, d_wpn, new_keys = 0.0, 0, 0, 0, 0, 0
            d_ammo = np.zeros(4, dtype=np.float32)

        turn_norm = float(np.clip(act[2] / MAX_TURN_4TIC_DEG, -1.0, 1.0))
        r_miss_attack = -0.015 if (want_attack and d_hits == 0) else 0.0
        r_wpn_cost = -0.005 if want_wpn_sw else 0.0
        r_use_cost = -0.0005 if want_use else 0.0
        r_turn_effort = -0.003 * (turn_norm * turn_norm)

        if self.cur_entry.use_native_reward:
            reward = float(native_reward_sum)
            reward_parts_slot[0] = reward
        elif self.cur_entry.kind == "door_switch_micro":
            r_exit = 5.0 if door_crossed else 0.0
            r_surv = -0.07 * max(0.0, -d_hp) - (5.0 if died else 0.0)
            r_liv = -0.004 + r_miss_attack + r_wpn_cost + r_use_cost + r_turn_effort
            reward_parts_slot[1] = r_surv
            reward_parts_slot[4] = r_exit
            reward_parts_slot[5] = r_liv
            reward = float(r_exit + r_surv + r_liv)
        else:
            # Unified exploit-free domain-general reward (P0-1, P0-4, Phase 4.3 effort & per-pool ammo costs)
            r_combat = 1.5 * float(d_kills) + 0.15 * float(d_hits)
            r_surv = -0.07 * max(0.0, -d_hp) - (5.0 if died else 0.0)
            # Weighted total-inventory ammo pickups (per-pool <= wasted-ammo cost to block max-cap farm!)
            ammo_gain = (
                0.005 * max(0.0, float(d_ammo[0]))   # Bullets
                + 0.04 * max(0.0, float(d_ammo[1]))  # Shells
                + 0.12 * max(0.0, float(d_ammo[2]))  # Rockets
                + 0.01 * max(0.0, float(d_ammo[3]))  # Cells
            )
            r_pickup = (
                0.02 * max(0.0, d_hp)
                + 0.02 * max(0.0, d_armor)
                + ammo_gain
                + 1.0 * float(d_wpn)
                + 0.25 * float(d_items)
            )
            r_key = 3.0 * float(new_keys)
            r_exit = 20.0 if level_completed else 0.0
            spent = np.maximum(0.0, -d_ammo)
            r_ammo_waste = (
                -(
                    0.018 * float(spent[0])
                    + 0.04 * float(spent[1])
                    + 0.12 * float(spent[2])
                    + 0.01 * float(spent[3])
                )
                if d_hits == 0
                else 0.0
            )
            r_liv_waste = -0.0015 + r_miss_attack + r_ammo_waste + r_wpn_cost + r_use_cost + r_turn_effort

            reward_parts_slot[0] = r_combat
            reward_parts_slot[1] = r_surv
            reward_parts_slot[2] = r_pickup
            reward_parts_slot[3] = r_key
            reward_parts_slot[4] = r_exit
            reward_parts_slot[5] = r_liv_waste
            reward = float(r_combat + r_surv + r_pickup + r_key + r_exit + r_liv_waste)

        info_slot[:] = np.array(
            [
                1.0 if level_completed else 0.0,
                1.0 if died else 0.0,
                float(kills),
                float(items),
                float(hp),
                float(self.cur_map_idx),
                float(sel_wpn),
                float(self.acquired_key_mask),
            ],
            dtype=np.float32,
        )

        if terminated or truncated:
            # Preserve terminal info_slot while auto-resetting observation buffers for next episode!
            term_info = info_slot.copy()
            self.reset(rgb_slot, subtic_slot, ego_slot, info_slot, teacher_slot=teacher_slot)
            info_slot[:] = term_info
            return reward, terminated, truncated

        # Normal continuing step: write exact 1-tic RGB pair & ego vector
        if rgb_t3 is None and last_st is not None:
            last_rgb320 = np.ascontiguousarray(last_st.screen_buffer, dtype=np.uint8)
            rgb_t3 = downsample_2x2_box(last_rgb320)
        if rgb_t2 is None:
            rgb_t2 = rgb_t3
        assert rgb_t2 is not None and rgb_t3 is not None and last_rgb320 is not None
        rgb_slot[0] = rgb_t2
        rgb_slot[1] = rgb_t3
        key_patches = extract_stbar_key_patches(last_rgb320)
        ego_slot[:] = self._build_ego(
            subtic_slot, hp, armor, d_hp, d_armor, d_kills, d_items, ammo_pools, sel_wpn, key_patches
        )
        if teacher_slot is not None and self.offline_teacher is not None and last_st is not None:
            owned_wpns = np.array([float(last_st.game_variables[i]) for i in range(14, 21)], dtype=np.float32)
            teacher_slot[:] = self.offline_teacher.compute_action(
                last_st, _x, _y, _ang, hp, sel_wpn, ammo_pools, owned_wpns, self.acquired_key_mask,
                prev_exec_act=act, supervisor_mode=True,
            )
        return reward, False, False

    def close(self) -> None:
        if self.game is not None:
            try:
                self.game.close()
            except Exception:
                pass
            self.game = None


# ---------------------------------------------------------------------------
# Worker Process Entry Point (100% torch-free!)
# ---------------------------------------------------------------------------

def _worker_main(
    worker_id: int,
    env_start: int,
    env_end: int,
    total_envs: int,
    shm_names: dict[str, str],
    maps: list[MapEntry],
    seed: int,
    frame_skip: int,
    use_smooth_cmd: bool,
    compute_teacher_actions: bool,
    curriculum_stage: Optional[int],
    conn,
) -> None:
    _enable_linux_pdeathsig()
    init_ppid = os.getppid()
    win_timer = False
    if sys.platform == "win32":
        try:
            import ctypes

            if ctypes.WinDLL("winmm").timeBeginPeriod(1) == 0:
                win_timer = True
        except Exception:
            pass

    shms: dict[str, SharedMemory] = {}
    envs: list[_SingleManagedEnv] = []
    try:
        for key, name in shm_names.items():
            shm = SharedMemory(name=name, create=False)
            shms[key] = shm
            if sys.platform != "win32":
                try:
                    from multiprocessing import resource_tracker

                    resource_tracker.unregister(shm._name, "shared_memory")
                except Exception:
                    pass

        obs_rgb = np.ndarray((total_envs, 2, RETINA_H, RETINA_W, 3), dtype=np.uint8, buffer=shms["obs_rgb"].buf)
        obs_subtic = np.ndarray((total_envs, frame_skip, SUBTIC_DIM), dtype=np.float32, buffer=shms["obs_subtic"].buf)
        obs_ego = np.ndarray((total_envs, EGO_DIM), dtype=np.float32, buffer=shms["obs_ego"].buf)
        actions = np.ndarray((total_envs, ACT_DIM), dtype=np.float32, buffer=shms["actions"].buf)
        rewards = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["rewards"].buf)
        reward_parts = np.ndarray((total_envs, REWARD_PARTS_DIM), dtype=np.float32, buffer=shms["reward_parts"].buf)
        dones = np.ndarray((total_envs,), dtype=np.uint8, buffer=shms["dones"].buf)
        truncs = np.ndarray((total_envs,), dtype=np.uint8, buffer=shms["truncs"].buf)
        infos = np.ndarray((total_envs, INFO_DIM), dtype=np.float32, buffer=shms["infos"].buf)
        teacher_actions = (
            np.ndarray((total_envs, ACT_DIM), dtype=np.float32, buffer=shms["teacher_actions"].buf)
            if "teacher_actions" in shms
            else None
        )

        # Parse each unique (wad_path, map_name) once per worker
        samplers: dict[tuple[str, str], WadSpawnSampler] = {}
        teachers: dict[tuple[str, str], WadGeometryTeacher] = {}
        for m in maps:
            if m.wad_path and m.doom_map and (
                m.kind == "door_switch_micro" or m.mid_spawn_prob > 0.0 or curriculum_stage is not None
            ):
                k = (m.wad_path, m.doom_map.upper())
                if k not in samplers:
                    samplers[k] = WadSpawnSampler(m.wad_path, m.doom_map)
            if compute_teacher_actions and m.wad_path and m.doom_map:
                k = (m.wad_path, m.doom_map.upper())
                if k not in teachers:
                    teachers[k] = WadGeometryTeacher(m.wad_path, m.doom_map)

        init_sigs = {_entry_sig(maps[i % len(maps)]) for i in range(total_envs)}
        all_sigs = {_entry_sig(m) for m in maps}
        pin_wad = bool(init_sigs == all_sigs)

        for idx in range(env_start, env_end):
            rng = np.random.default_rng(seed + 1009 * idx + 31 * worker_id)
            envs.append(
                _SingleManagedEnv(
                    env_idx=idx,
                    maps=maps,
                    samplers=samplers,
                    rng=rng,
                    frame_skip=frame_skip,
                    use_smooth_cmd=use_smooth_cmd,
                    teachers=teachers,
                    compute_teacher_actions=compute_teacher_actions,
                    curriculum_stage=curriculum_stage,
                    pin_wad=pin_wad,
                )
            )

        conn.send(("ready", "torch" in sys.modules))

        while True:
            if os.getppid() != init_ppid:
                break
            if not conn.poll(0.5):
                continue
            try:
                msg = conn.recv()
            except EOFError:
                break

            cmd = msg[0]
            if cmd == "close":
                break
            elif cmd == "reset":
                for local_i, env in enumerate(envs):
                    b = env_start + local_i
                    t_slot = teacher_actions[b] if teacher_actions is not None else None
                    env.reset(
                        obs_rgb[b], obs_subtic[b], obs_ego[b], infos[b],
                        force_map_idx=b % len(maps), teacher_slot=t_slot,
                    )
                    rewards[b] = 0.0
                    reward_parts[b].fill(0.0)
                    dones[b] = 0
                    truncs[b] = 0
                conn.send(("ok",))
            elif cmd == "set_curriculum_stage":
                new_stage = msg[1]
                for m in maps:
                    if m.wad_path and m.doom_map and m.kind == "wad" and new_stage is not None:
                        k = (m.wad_path, m.doom_map.upper())
                        if k not in samplers:
                            samplers[k] = WadSpawnSampler(m.wad_path, m.doom_map)
                for env in envs:
                    env.curriculum_stage = new_stage
                conn.send(("ok",))
            elif cmd == "step":
                for local_i, env in enumerate(envs):
                    b = env_start + local_i
                    t_slot = teacher_actions[b] if teacher_actions is not None else None
                    r, term, trunc = env.step(
                        actions[b],
                        obs_rgb[b],
                        obs_subtic[b],
                        obs_ego[b],
                        infos[b],
                        reward_parts[b],
                        teacher_slot=t_slot,
                    )
                    rewards[b] = r
                    dones[b] = 1 if term else 0
                    truncs[b] = 1 if trunc else 0
                conn.send(("ok",))
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        for env in envs:
            env.close()
        for shm in shms.values():
            try:
                shm.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass
        if win_timer and sys.platform == "win32":
            try:
                import ctypes

                ctypes.WinDLL("winmm").timeEndPeriod(1)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Public Shared-Memory Vectorized Pool
# ---------------------------------------------------------------------------

class SharedMemoryVecDoomEnv:
    """Zero-copy shared-memory pool of `B` parallel ViZDoom envs across `K` `torch`-free workers."""

    def __init__(self, cfg: VecEnvConfig) -> None:
        if not cfg.maps:
            raise ValueError("VecEnvConfig.maps must contain at least one MapEntry")
        self.cfg = cfg
        self.num_envs = int(cfg.num_envs)
        self.num_workers = max(1, min(int(cfg.num_workers), self.num_envs))
        self.frame_skip = int(cfg.frame_skip)
        self._closed = False
        self._job_guard = _Win32JobGuard()
        self._win_timer_set = False
        if sys.platform == "win32":
            try:
                import ctypes

                if ctypes.WinDLL("winmm").timeBeginPeriod(1) == 0:
                    self._win_timer_set = True
            except Exception:
                pass

        tag = f"ds_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        shm_tag = f"d{os.getpid() % 10000:04d}{uuid.uuid4().hex[:4]}"
        short_keys = {
            "obs_rgb": "rgb",
            "obs_subtic": "sub",
            "obs_ego": "ego",
            "actions": "act",
            "rewards": "rew",
            "reward_parts": "rpt",
            "dones": "don",
            "truncs": "trc",
            "infos": "inf",
            "teacher_actions": "tea",
        }
        specs = {
            "obs_rgb": ((self.num_envs, 2, RETINA_H, RETINA_W, 3), np.uint8),
            "obs_subtic": ((self.num_envs, self.frame_skip, SUBTIC_DIM), np.float32),
            "obs_ego": ((self.num_envs, EGO_DIM), np.float32),
            "actions": ((self.num_envs, ACT_DIM), np.float32),
            "rewards": ((self.num_envs,), np.float32),
            "reward_parts": ((self.num_envs, REWARD_PARTS_DIM), np.float32),
            "dones": ((self.num_envs,), np.uint8),
            "truncs": ((self.num_envs,), np.uint8),
            "infos": ((self.num_envs, INFO_DIM), np.float32),
        }
        if cfg.compute_teacher_actions:
            specs["teacher_actions"] = ((self.num_envs, ACT_DIM), np.float32)

        self._shms: dict[str, SharedMemory] = {}
        self._shm_names: dict[str, str] = {}
        try:
            for key, (shape, dtype) in specs.items():
                nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
                shm_name = f"{shm_tag}_{short_keys.get(key, key[:3])}"
                shm = SharedMemory(name=shm_name, create=True, size=max(nbytes, 16))
                self._shms[key] = shm
                self._shm_names[key] = shm.name

            self.obs_rgb = np.ndarray(specs["obs_rgb"][0], dtype=np.uint8, buffer=self._shms["obs_rgb"].buf)
            self.obs_subtic = np.ndarray(specs["obs_subtic"][0], dtype=np.float32, buffer=self._shms["obs_subtic"].buf)
            self.obs_ego = np.ndarray(specs["obs_ego"][0], dtype=np.float32, buffer=self._shms["obs_ego"].buf)
            self.actions = np.ndarray(specs["actions"][0], dtype=np.float32, buffer=self._shms["actions"].buf)
            self.rewards = np.ndarray(specs["rewards"][0], dtype=np.float32, buffer=self._shms["rewards"].buf)
            self.reward_parts = np.ndarray(
                specs["reward_parts"][0], dtype=np.float32, buffer=self._shms["reward_parts"].buf
            )
            self.dones = np.ndarray(specs["dones"][0], dtype=np.uint8, buffer=self._shms["dones"].buf)
            self.truncs = np.ndarray(specs["truncs"][0], dtype=np.uint8, buffer=self._shms["truncs"].buf)
            self.infos = np.ndarray(specs["infos"][0], dtype=np.float32, buffer=self._shms["infos"].buf)
            self.teacher_actions = (
                np.ndarray(specs["teacher_actions"][0], dtype=np.float32, buffer=self._shms["teacher_actions"].buf)
                if "teacher_actions" in self._shms
                else None
            )

            # Launch strictly `torch`-free workers via `subprocess.Popen` (never `mp.Process` spawn,
            # which re-imports `__main__` and leaks `torch` + 3 GB ROCm DLLs into every worker on Windows!)
            self._procs: list[subprocess.Popen] = []
            self._conns = []
            self._listeners: list[Listener] = []
            self._sock_paths: list[str] = []
            self.worker_had_torch: list[bool] = []

            family = "AF_PIPE" if sys.platform == "win32" else "AF_UNIX"
            auth_bytes = os.urandom(16)
            auth_hex = auth_bytes.hex()
            base = self.num_envs // self.num_workers
            rem = self.num_envs % self.num_workers
            cursor = 0
            worker_specs = []
            for w in range(self.num_workers):
                cnt = base + (1 if w < rem else 0)
                start, end = cursor, cursor + cnt
                cursor = end
                if sys.platform == "win32":
                    addr = rf"\\.\pipe\{tag}_w{w}"
                else:
                    addr = str(Path(tempfile.gettempdir()) / f"{tag}_w{w}.sock")
                    self._sock_paths.append(addr)
                lst = Listener(address=addr, family=family, authkey=auth_bytes)
                self._listeners.append(lst)
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "doom_spaun.vec_env",
                        "--worker-pipe",
                        addr,
                        "--worker-auth",
                        auth_hex,
                    ],
                )
                if proc.pid is not None:
                    self._job_guard.assign(proc.pid)
                self._procs.append(proc)
                worker_specs.append((w, start, end))

            for lst, (w, start, end) in zip(self._listeners, worker_specs):
                conn = lst.accept()
                lst.close()
                conn.send(
                    (
                        w,
                        start,
                        end,
                        self.num_envs,
                        self._shm_names,
                        list(cfg.maps),
                        cfg.seed,
                        self.frame_skip,
                        cfg.use_smooth_cmd,
                        cfg.compute_teacher_actions,
                        cfg.curriculum_stage,
                    )
                )
                self._conns.append(conn)
            self._listeners.clear()

            for w, conn in enumerate(self._conns):
                reply = conn.recv()
                if reply[0] == "error":
                    raise RuntimeError(f"Worker {w} failed during startup:\n{reply[1]}")
                self.worker_had_torch.append(bool(reply[1]))
        except Exception:
            self.close()
            raise

        atexit.register(self.close)

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for conn in self._conns:
            conn.send(("reset",))
        for w, conn in enumerate(self._conns):
            if not conn.poll(180.0):
                raise TimeoutError(f"Worker {w} timed out (>180s) during reset")
            reply = conn.recv()
            if reply[0] == "error":
                raise RuntimeError(f"Worker {w} failed during reset:\n{reply[1]}")
        return self.obs_rgb, self.obs_subtic, self.obs_ego

    def set_curriculum_stage(self, stage: Optional[int]) -> None:
        """Dynamically update Phase 4.4 geodesic reverse-curriculum stage (`0..3` or `None`) on all workers."""
        for conn in self._conns:
            conn.send(("set_curriculum_stage", stage))
        for w, conn in enumerate(self._conns):
            if not conn.poll(180.0):
                raise TimeoutError(f"Worker {w} timed out (>180s) during set_curriculum_stage")
            reply = conn.recv()
            if reply[0] == "error":
                raise RuntimeError(f"Worker {w} failed during set_curriculum_stage:\n{reply[1]}")

    def step(
        self, action_batch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        np.copyto(self.actions, action_batch, casting="unsafe")
        for conn in self._conns:
            conn.send(("step",))
        for w, conn in enumerate(self._conns):
            if not conn.poll(120.0):
                raise TimeoutError(f"Worker {w} timed out (>120s) during step")
            reply = conn.recv()
            if reply[0] == "error":
                raise RuntimeError(f"Worker {w} failed during step:\n{reply[1]}")
        return (
            self.obs_rgb,
            self.obs_subtic,
            self.obs_ego,
            self.rewards,
            self.dones,
            self.truncs,
            self.infos,
            self.reward_parts,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in getattr(self, "_conns", []):
            try:
                conn.send(("close",))
            except Exception:
                pass
        for lst in getattr(self, "_listeners", []):
            try:
                lst.close()
            except Exception:
                pass
        for proc in getattr(self, "_procs", []):
            try:
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        for sp in getattr(self, "_sock_paths", []):
            try:
                if os.path.exists(sp):
                    os.unlink(sp)
            except Exception:
                pass
        for conn in getattr(self, "_conns", []):
            try:
                conn.close()
            except Exception:
                pass
        for shm in getattr(self, "_shms", {}).values():
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._job_guard.close()
        if getattr(self, "_win_timer_set", False) and sys.platform == "win32":
            try:
                import ctypes

                ctypes.WinDLL("winmm").timeEndPeriod(1)
            except Exception:
                pass
            self._win_timer_set = False

    def __enter__(self) -> "SharedMemoryVecDoomEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Standard Map Pool Builders
# ---------------------------------------------------------------------------

def _bundled_wad(filename: str) -> str:
    import vizdoom as vzd

    p = Path(vzd.__file__).resolve().parent / filename
    if not p.exists():
        raise FileNotFoundError(f"Bundled ViZDoom WAD not found: {p}")
    return str(p)


def build_micro_pool(scenario: str, wad_path: Optional[str] = None) -> list[MapEntry]:
    sc = scenario.lower()
    if sc == "weapon_switch_micro":
        return [
            MapEntry(
                kind="weapon_switch_micro",
                name="weapon_switch_micro",
                episode_timeout_tics=1050,
                use_native_reward=False,
            )
        ]
    if sc == "door_switch_micro":
        wad = wad_path if (wad_path and Path(wad_path).exists()) else _bundled_wad("freedoom1.wad")
        return [
            MapEntry(
                kind="door_switch_micro",
                name=f"door_{m}",
                wad_path=wad,
                doom_map=m,
                skill_min=1,
                skill_max=1,
                episode_timeout_tics=600,
                use_native_reward=False,
            )
            for m in ("e1m1", "e1m3", "e1m6", "e1m9")
        ]
    return [
        MapEntry(
            kind="micro",
            name=sc,
            use_native_reward=True,
        )
    ]


def build_single_map_pool(
    doom1_wad: str,
    doom_map: str = "e1m1",
    skill_min: int = 2,
    skill_max: int = 2,
    mid_spawn_prob: float = 0.0,
    episode_timeout_tics: int = 8400,
) -> list[MapEntry]:
    return [
        MapEntry(
            kind="wad",
            name=f"doom1_{doom_map.lower()}",
            wad_path=str(Path(doom1_wad).resolve()),
            doom_map=doom_map.lower(),
            skill_min=skill_min,
            skill_max=skill_max,
            episode_timeout_tics=episode_timeout_tics,
            mid_spawn_prob=mid_spawn_prob,
            use_native_reward=False,
        )
    ]


def build_multimap_train_pool(
    doom1_wad: Optional[str] = None,
    include_freedoom1: bool = True,
    mid_spawn_prob: float = 0.35,
    episode_timeout_tics: int = 8400,
    doom1_maps: Optional[tuple[str, ...]] = None,
    freedoom1_maps: Optional[tuple[str, ...]] = None,
) -> list[MapEntry]:
    entries: list[MapEntry] = []
    if doom1_wad and Path(doom1_wad).exists():
        # Double-weight DOOM1 train maps relative to Freedoom1 for crisp DOOM1 mastery + cross-WAD transfer
        d1_list = doom1_maps if doom1_maps is not None else DOOM1_TRAIN_MAPS
        for _ in range(2):
            for m in d1_list:
                entries.append(
                    MapEntry(
                        kind="wad",
                        name=f"doom1_{m}",
                        wad_path=str(Path(doom1_wad).resolve()),
                        doom_map=m,
                        skill_min=2,
                        skill_max=2,
                        episode_timeout_tics=episode_timeout_tics,
                        mid_spawn_prob=mid_spawn_prob,
                        use_native_reward=False,
                    )
                )
    if include_freedoom1:
        f1 = _bundled_wad("freedoom1.wad")
        f1_list = freedoom1_maps if freedoom1_maps is not None else FREEDOOM1_TRAIN_MAPS
        for m in f1_list:
            entries.append(
                MapEntry(
                    kind="wad",
                    name=f"freedoom1_{m}",
                    wad_path=f1,
                    doom_map=m,
                    skill_min=2,
                    skill_max=2,
                    episode_timeout_tics=episode_timeout_tics,
                    mid_spawn_prob=mid_spawn_prob,
                    use_native_reward=False,
                )
            )
    return entries


def build_heldout_eval_pool(
    doom1_wad: Optional[str] = None,
    include_freedoom1: bool = True,
    include_freedoom2: bool = False,
    include_e1m8_boss: bool = False,
    episode_timeout_tics: int = 14000,
) -> list[MapEntry]:
    entries: list[MapEntry] = []
    if doom1_wad and Path(doom1_wad).exists():
        maps = list(DOOM1_HELDOUT_MAPS) + ([DOOM1_BOSS_MAP] if include_e1m8_boss else [])
        for m in maps:
            entries.append(
                MapEntry(
                    kind="wad",
                    name=f"doom1_{m}",
                    wad_path=str(Path(doom1_wad).resolve()),
                    doom_map=m,
                    skill_min=2,
                    skill_max=2,
                    episode_timeout_tics=episode_timeout_tics,
                    mid_spawn_prob=0.0,
                    use_native_reward=False,
                )
            )
    if include_freedoom1:
        f1 = _bundled_wad("freedoom1.wad")
        for m in FREEDOOM1_HELDOUT_MAPS:
            entries.append(
                MapEntry(
                    kind="wad",
                    name=f"freedoom1_{m}",
                    wad_path=f1,
                    doom_map=m,
                    skill_min=2,
                    skill_max=2,
                    episode_timeout_tics=episode_timeout_tics,
                    mid_spawn_prob=0.0,
                    use_native_reward=False,
                )
            )
    if include_freedoom2:
        f2 = _bundled_wad("freedoom2.wad")
        for m in FREEDOOM2_HELDOUT_MAPS:
            entries.append(
                MapEntry(
                    kind="wad",
                    name=f"freedoom2_{m}",
                    wad_path=f2,
                    doom_map=m,
                    skill_min=2,
                    skill_max=2,
                    episode_timeout_tics=episode_timeout_tics,
                    mid_spawn_prob=0.0,
                    use_native_reward=False,
                )
            )
    return entries


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Benchmark SharedMemoryVecDoomEnv (Gate 1.1) or run worker")
    parser.add_argument("--worker-pipe", type=str, default=None)
    parser.add_argument("--worker-auth", type=str, default=None)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--wad", type=str, default=None)
    parser.add_argument("--scenario", type=str, default="multimap")
    args = parser.parse_args()

    if args.worker_pipe is not None:
        family = "AF_PIPE" if sys.platform == "win32" else "AF_UNIX"
        auth_b = bytes.fromhex(args.worker_auth) if args.worker_auth else None
        conn = Client(address=args.worker_pipe, family=family, authkey=auth_b)
        init_payload = conn.recv()
        _worker_main(*init_payload, conn)
        raise SystemExit(0)

    if args.scenario == "multimap":
        maps = build_multimap_train_pool(doom1_wad=args.wad, include_freedoom1=True, mid_spawn_prob=0.35)
    else:
        maps = build_micro_pool(args.scenario, wad_path=args.wad)

    cfg = VecEnvConfig(num_envs=args.envs, num_workers=args.workers, maps=maps)
    t_start = time.perf_counter()
    with SharedMemoryVecDoomEnv(cfg) as pool:
        assert not any(pool.worker_had_torch), f"torch leaked into worker: {pool.worker_had_torch}"
        t_init = time.perf_counter() - t_start
        obs_rgb, obs_subtic, obs_ego = pool.reset()
        rng = np.random.default_rng(123)
        t0 = time.perf_counter()
        total_terms = 0
        total_truncs = 0
        for _ in range(args.steps):
            acts = np.zeros((args.envs, ACT_DIM), dtype=np.float32)
            acts[:, 0] = rng.uniform(0.2, 1.0, size=args.envs)
            acts[:, 1] = rng.uniform(-0.5, 0.5, size=args.envs)
            acts[:, 2] = rng.uniform(-16.0, 16.0, size=args.envs)
            acts[:, 3] = (rng.random(args.envs) < 0.15).astype(np.float32)
            acts[:, 4] = (rng.random(args.envs) < 0.10).astype(np.float32)
            _, _, _, _, dones, truncs, _, _ = pool.step(acts)
            total_terms += int(dones.sum())
            total_truncs += int(truncs.sum())
        elapsed = time.perf_counter() - t0
        policy_fps = (args.envs * args.steps) / elapsed
        tic_fps = policy_fps * FRAME_SKIP
        print(
            f"[Gate 1.1] B={args.envs} K={args.workers} | init={t_init:.2f}s | "
            f"{args.steps} steps in {elapsed:.2f}s | "
            f"policy_FPS={policy_fps:.1f} | DOOM_tic_FPS={tic_fps:.1f} | "
            f"terms={total_terms} truncs={total_truncs} | workers_torch={pool.worker_had_torch}"
        )
