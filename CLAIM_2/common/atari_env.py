"""Shared pixel environment; ALE RAM is telemetry only."""
import cv2
import gymnasium as gym
import ale_py
import numpy as np

ENV_ID = "ALE/MontezumaRevenge-v5"
OBS_SHAPE = (4, 84, 84)
ROOM_RAM_INDEX = 3  # OpenAI RND's MontezumaInfoWrapper


class RepeatPool(gym.Wrapper):
    """Gymnasium's AtariPreprocessing can return stale pixels on early exits.

    Collect the last two actual grayscale screens of *this* repeat instead.
    No reset actions are injected. ALE's own skip must be one.
    """

    def __init__(self, env, repeat=4):
        super().__init__(env)
        if env.unwrapped._frameskip != 1:
            raise ValueError("ALE frameskip must be 1 before applying RepeatPool")
        self.repeat = repeat
        self.observation_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)

    @staticmethod
    def resize(screen):
        return cv2.resize(screen, (84, 84), interpolation=cv2.INTER_AREA)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self.resize(self.unwrapped.ale.getScreenGrayscale()), info

    def step(self, action):
        reward = 0.0
        previous = None
        for index in range(self.repeat):
            _, raw, terminated, truncated, info = self.env.step(action)
            reward += raw
            screen = self.unwrapped.ale.getScreenGrayscale()
            if terminated or truncated:
                break
            # Retain the penultimate frame, without mixing previous decisions.
            if index < self.repeat - 1:
                previous = screen
        pooled = screen if previous is None else np.maximum(previous, screen)
        return self.resize(pooled), reward, terminated, truncated, info


def make_atari(env_id=ENV_ID, episode_cap=18_000):
    if env_id != ENV_ID:
        raise ValueError(f"The research environment must be {ENV_ID}")
    gym.register_envs(ale_py)
    env = gym.make(env_id, frameskip=1, repeat_action_probability=0.25,
                   full_action_space=False, max_num_frames_per_episode=episode_cap,
                   max_episode_steps=-1)
    return gym.wrappers.FrameStackObservation(RepeatPool(env), 4, padding_type="reset")


def room_id(env):
    ram = env.unwrapped.ale.getRAM()
    if ram.shape != (128,):
        raise RuntimeError(f"Unexpected ALE RAM shape: {ram.shape}")
    return int(ram[ROOM_RAM_INDEX])
