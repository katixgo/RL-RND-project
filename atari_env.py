"""Atari environments for the PPO+RND port (gymnasium + ale-py, no envpool).

`AtariEnv` re-implements, on top of ale-py's `ALEInterface`, the Atari preprocessing that
CleanRL's reference script gets from envpool (sail-sg/envpool, `envpool/atari/atari_env.h`).
Two presets select the environment settings:

- `paper`   (default): settings of the original RND code (openai/random-network-distillation,
            `atari_wrappers.py`, `run_atari.py`, `vec_env.py`): an episode ends only at game
            over, capped at 4500 agent steps (18,000 frames); no noop start; no fire reset;
            zero-padded frame stack after a reset.
- `cleanrl`: exactly envpool's behaviour with the arguments of the reference script
            (`episodic_life=True`): a life loss ends the episode (the game continues), cap of
            108,000 agent steps (envpool 0.6.6, the version CleanRL pins; newer envpool
            versions use 27,000), 1-30 noops plus FIRE at reset, frame stack filled with the
            first frame after a game reset.

Common to both: frame skip 4 with max-pooling over the last two frames, grayscale via the ALE
palette, 84x84 `INTER_AREA` resize, stack of 4 frames, sticky actions with p=0.25 (applied by
ALE on every emulator frame), minimal action set, reward clipped to its sign. The unclipped
reward and the lives are returned in `info`.

Known difference to the paper code, kept on purpose (documented only): the paper max-pools the
two RGB frames and then converts to grayscale with `cv2.cvtColor`; envpool and this module
convert each frame to grayscale with the ALE palette first and then max-pool.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import asdict, dataclass, replace
from functools import partial

import cv2
import gymnasium as gym
import numpy as np
from ale_py import Action, ALEInterface, LoggerMode, roms

cv2.setNumThreads(1)  # one env per process; avoid oversubscribing CPU cores
ALEInterface.setLoggerMode(LoggerMode.Error)  # silence the ALE banner in every worker

# RAM address of the current room, from the OpenAI code (`atari_wrappers.py`, make_atari).
ROOM_RAM_ADDRESS = {"montezuma_revenge": 3, "pitfall": 1}


@dataclass(frozen=True)
class AtariConfig:
    """Environment settings. See `PRESETS` for the two presets."""

    episodic_life: bool
    """a lost life ends the episode (the game itself continues), as envpool's `episodic_life`"""
    max_episode_steps: int
    """time limit in agent steps (each agent step = `frame_skip` emulator frames)"""
    noop_max: int
    """at reset, take 1..noop_max NOOP actions (FIRE counts as one of them); 0 disables"""
    fire_reset: bool
    """press FIRE at reset if the game has a FIRE action"""
    stack_padding: str
    """how to fill the frame stack after a game reset: "first_frame" (envpool) or "zeros" (paper)"""
    frame_skip: int = 4
    stack_num: int = 4
    img_size: int = 84
    repeat_action_probability: float = 0.25
    full_action_space: bool = False

    def __post_init__(self):
        if self.stack_padding not in ("first_frame", "zeros"):
            raise ValueError(f"stack_padding must be 'first_frame' or 'zeros', got {self.stack_padding!r}")
        if self.noop_max < 0 or self.max_episode_steps <= 0 or self.frame_skip <= 0:
            raise ValueError(f"invalid config: {self}")


PRESETS = {
    # openai/random-network-distillation: run_atari.py (--max_episode_steps 4500),
    # atari_wrappers.make_atari (no NoopReset/FireReset/EpisodicLife wrappers,
    # StickyActionEnv p=0.25, MaxAndSkipEnv skip=4), vec_env.VecFrameStack (zero padding).
    "paper": AtariConfig(
        episodic_life=False, max_episode_steps=4500, noop_max=0, fire_reset=False, stack_padding="zeros"
    ),
    # envpool 0.6.6 (pinned by CleanRL, see reference/pyproject.toml): AtariEnvFns::DefaultConfig
    # + atari/registration.py (max_episode_steps=108000 agent steps; 27000 since envpool 0.7)
    # + the arguments of envpool.make in the reference script.
    "cleanrl": AtariConfig(
        episodic_life=True, max_episode_steps=108000, noop_max=30, fire_reset=True, stack_padding="first_frame"
    ),
}


def make_config(preset: str, **overrides) -> AtariConfig:
    """Return the preset's config with every override that is not None applied."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}, choose from {list(PRESETS)}")
    return replace(PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None})


def game_from_env_id(env_id: str) -> str:
    """'MontezumaRevenge-v5' / 'ALE/MontezumaRevenge-v5' / 'montezuma_revenge' -> 'montezuma_revenge'."""
    name = env_id.split("/")[-1]
    name = re.sub(r"-v\d+$", "", name)
    name = re.sub(r"NoFrameskip$", "", name)
    if not name.islower():
        name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    if roms.get_rom_path(name) is None:
        raise ValueError(f"no ALE ROM named {name!r} (from env id {env_id!r})")
    return name


class AtariEnv(gym.Env):
    """One Atari game with envpool-style preprocessing.

    Observation: uint8 array (stack_num, 84, 84). Reward: clipped to {-1, 0, 1}.
    `terminated`/`truncated` follow envpool: `truncated` means the step cap was hit.
    Info keys: `lives`, `raw_reward` (unclipped), `game_over`; when a full game ends (game over
    or step cap, independent of life-loss episodes) also `episode` with the unclipped
    full-game return `r`, length `l` in agent steps, and for room-tracked games `rooms`
    (sorted tuple of visited rooms) and `n_rooms`.

    A reset is a full game reset if a seed is passed, `options={"force": True}` is given, the
    game is over, the step cap was hit, or `episodic_life` is off. Otherwise (life lost with
    `episodic_life`) the game continues, as in envpool.
    """

    metadata = {"render_modes": []}

    def __init__(self, game: str, config: AtariConfig, seed: int = 0):
        super().__init__()
        self.game = game
        self.cfg = config
        self._rom_path = roms.get_rom_path(game)
        if self._rom_path is None:
            raise ValueError(f"no ALE ROM named {game!r}")
        self.ale = ALEInterface()
        self._load_rom(seed)

        action_set = self.ale.getLegalActionSet() if config.full_action_space else self.ale.getMinimalActionSet()
        self._action_set = list(action_set)
        self._has_fire = Action.FIRE in self._action_set
        self.action_space = gym.spaces.Discrete(len(self._action_set))
        size = config.img_size
        self.observation_space = gym.spaces.Box(0, 255, (config.stack_num, size, size), np.uint8)

        height, width = self.ale.getScreenDims()
        self._raw = [np.zeros((height, width), np.uint8) for _ in range(2)]  # envpool maxpool_buf_
        self._zeros = np.zeros((size, size), np.uint8)
        self._stack = deque([self._zeros] * config.stack_num, maxlen=config.stack_num)
        self._elapsed = config.max_episode_steps + 1  # forces a game reset on the first reset (envpool)
        self._lives = 0
        self._room_address = ROOM_RAM_ADDRESS.get(game)
        self._new_game_stats()

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        force = bool((options or {}).get("force", False))
        if seed is not None:
            self._load_rom(seed)
            force = True
        self._reset_game_or_life(force)
        return self._obs(), {"lives": self._lives, "raw_reward": 0.0, "game_over": False}

    def step(self, action):
        cfg = self.cfg
        ale_action = self._action_set[int(action)]
        # envpool AtariEnv::Step: repeat the action, sum rewards, stop early at game over,
        # keep the last two frames for max-pooling.
        reward = 0
        done = False
        skip_id = cfg.frame_skip
        pooled_frame_count = min(cfg.frame_skip, 2)
        while skip_id > 0 and not done:
            reward += self.ale.act(ale_action)
            done = self.ale.game_over()
            if skip_id <= pooled_frame_count:
                self.ale.getScreenGrayscale(self._raw[pooled_frame_count - skip_id])
            skip_id -= 1
        # Like envpool: no max-pool if the loop stopped early (the pushed frame may then be stale).
        self._push_stack(push_all=False, maxpool=cfg.frame_skip > 1 and skip_id == 0)
        self._elapsed += 1

        game_over = done
        cap_hit = self._elapsed >= cfg.max_episode_steps
        done = done or cap_hit
        lives = self.ale.lives()
        if cfg.episodic_life and 0 < lives < self._lives:
            done = True
        self._lives = lives
        truncated = done and cap_hit  # envpool: trunc = done && elapsed_step >= max_episode_steps
        terminated = done and not truncated

        # full-game statistics (unclipped score), independent of life-loss episodes
        self._ep_return += reward
        self._ep_length += 1
        if self._room_address is not None:
            self._rooms.add(int(self.ale.getRAM()[self._room_address]))
        info = {"lives": lives, "raw_reward": float(reward), "game_over": game_over}
        if game_over or cap_hit:
            info["episode"] = self._game_stats()

        return self._obs(), float(np.sign(reward)), terminated, truncated, info

    # ------------------------------------------------------------------ internals
    def _load_rom(self, seed: int):
        self.ale.setInt("random_seed", int(seed))
        self.ale.setFloat("repeat_action_probability", self.cfg.repeat_action_probability)
        self.ale.setInt("frame_skip", 1)
        self.ale.setInt("max_num_frames_per_episode", 0)  # the step cap is handled here
        self.ale.loadROM(self._rom_path)
        self._rng = np.random.default_rng(seed)
        self._elapsed = self.cfg.max_episode_steps + 1

    def _reset_game_or_life(self, force: bool):
        """envpool AtariEnv::Reset, with noop_max=0 / fire_reset=False for the paper preset."""
        cfg = self.cfg
        fire = cfg.fire_reset and self._has_fire
        noop = 0
        if cfg.noop_max > 0:
            noop = int(self._rng.integers(0, cfg.noop_max)) + 1 - int(fire)
        push_all = False
        if force or not cfg.episodic_life or self.ale.game_over() or self._elapsed >= cfg.max_episode_steps:
            self.ale.reset_game()
            self._elapsed = 0
            push_all = True
            self._new_game_stats()
        for _ in range(noop):
            self.ale.act(Action.NOOP)
            if self.ale.game_over():
                self.ale.reset_game()
                push_all = True
        if fire:
            self.ale.act(Action.FIRE)
        self.ale.getScreenGrayscale(self._raw[0])
        self._push_stack(push_all=push_all, maxpool=False)
        self._lives = self.ale.lives()

    def _push_stack(self, push_all: bool, maxpool: bool):
        """envpool AtariEnv::PushStack; padding after a game reset depends on the preset."""
        frame = self._raw[0]
        if maxpool:
            np.maximum(frame, self._raw[1], out=frame)  # in place, as envpool
        size = self.cfg.img_size
        img = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
        self._stack.append(img)
        if push_all:
            pad = img if self.cfg.stack_padding == "first_frame" else self._zeros
            for i in range(self.cfg.stack_num - 1):
                self._stack[i] = pad

    def _obs(self) -> np.ndarray:
        return np.stack(self._stack, axis=0)

    def _new_game_stats(self):
        self._ep_return = 0.0
        self._ep_length = 0
        self._rooms: set[int] = set()

    def _game_stats(self) -> dict:
        stats = {"r": float(self._ep_return), "l": int(self._ep_length)}
        if self._room_address is not None:
            stats["rooms"] = tuple(sorted(self._rooms))
            stats["n_rooms"] = len(self._rooms)
        return stats


def make_vector_env(
    env_id: str, num_envs: int, seed: int, config: AtariConfig, vector_mode: str = "async"
) -> gym.vector.VectorEnv:
    """Vector env with same-step autoreset; sub-env i is seeded with seed + i (as envpool).

    "async" runs each env in its own process (spawn start method on every OS, so it behaves
    the same on Windows, macOS and Linux); "sync" runs them in the main process.
    """
    game = game_from_env_id(env_id)
    fns = [partial(AtariEnv, game, config, seed + i) for i in range(num_envs)]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if vector_mode == "sync":
        return gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)
    if vector_mode == "async":
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode, context="spawn", shared_memory=True)
    raise ValueError(f"vector_mode must be 'async' or 'sync', got {vector_mode!r}")


def describe(config: AtariConfig) -> str:
    return ", ".join(f"{k}={v}" for k, v in asdict(config).items())
