"""Random Network Distillation (Burda et al., 2019), independent of the RL algorithm.

Used by ppo_rnd.py; meant to be imported by other algorithms (e.g. DQN) as well. Contains the
RND networks, the observation normalization for the RND input, the intrinsic-reward
normalization and their statistics.

Moved out of ppo_rnd.py, the port of CleanRL's ppo_rnd_envpool.py (MIT license, see
reference/LICENSE-cleanrl.txt). The code is unchanged; `intrinsic_reward` and `predictor_loss`
were inline in the training loop. Every change to the CleanRL original is marked with "PORT:"
and listed in README.md.

Use by an algorithm (see ppo_rnd.py):
    normalize_obs = ObsNormalizer(obs_rms, device)          # obs_rms: RunningMeanStd(shape=(1, 1, 84, 84))
    r_int = intrinsic_reward(rnd_model, normalize_obs(newest_frames_uint8))
    update_int_reward_rms(r_int_rollout, reward_filter, reward_rms, "paper")
    r_int_rollout / np.sqrt(reward_rms.var)                 # normalized intrinsic reward
    loss = algorithm_loss + predictor_loss(rnd_model, normalize_obs(frames), update_proportion)
    obs_rms.update(frames); normalize_obs.refresh()
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# PORT: replaces gym.wrappers.normalize.RunningMeanStd (gym 0.23), same algorithm (float64).
class RunningMeanStd:
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, "float64")
        self.var = np.ones(shape, "float64")
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean, self.var, self.count = new_mean, m_2 / tot_count, tot_count


def rms_state(rms: RunningMeanStd) -> dict:
    return {"mean": rms.mean, "var": rms.var, "count": rms.count}


def load_rms_state(rms: RunningMeanStd, state: dict):
    rms.mean, rms.var, rms.count = state["mean"], state["var"], state["count"]


class ObsNormalizer:
    """PORT: RND input normalization ((x - mean) / std, clipped to [-5, 5]) from uint8 frames.

    The original subtracts the float64 numpy statistics from a float32 tensor (so the math runs in
    float64) and casts the result to float32. Same here; on MPS (no float64) it runs in float32.
    """

    def __init__(self, obs_rms: RunningMeanStd, device: torch.device):
        self.obs_rms = obs_rms
        self.device = device
        self.dtype = torch.float32 if device.type == "mps" else torch.float64
        self.refresh()

    def refresh(self):
        """Call after obs_rms changed."""
        self.mean = torch.from_numpy(self.obs_rms.mean).to(self.device, self.dtype)
        self.std = torch.sqrt(torch.from_numpy(self.obs_rms.var)).to(self.device, self.dtype)

    def __call__(self, frames_uint8: torch.Tensor) -> torch.Tensor:
        """frames: (N, 84, 84) or (N, 1, 84, 84) uint8 -> (N, 1, 84, 84) float32."""
        x = frames_uint8.reshape(-1, 1, 84, 84).to(self.dtype)
        return ((x - self.mean) / self.std).clip(-5, 5).float()


class RNDModel(nn.Module):
    # PORT: leaky_slope is the slope of the LeakyReLUs for negative inputs. 0.01 (default) is
    # PyTorch's default, as in the reference script; the original code uses TensorFlow's
    # default, 0.2 (--rnd-leaky-slope 0.2).
    def __init__(self, input_size, output_size, leaky_slope: float = 0.01):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size
        self.leaky_slope = leaky_slope

        feature_output = 7 * 7 * 64

        # Prediction network
        self.predictor = nn.Sequential(
            layer_init(nn.Conv2d(in_channels=1, out_channels=32, kernel_size=8, stride=4)),
            nn.LeakyReLU(leaky_slope),
            layer_init(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2)),
            nn.LeakyReLU(leaky_slope),
            layer_init(nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)),
            nn.LeakyReLU(leaky_slope),
            nn.Flatten(),
            layer_init(nn.Linear(feature_output, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 512)),
        )

        # Target network
        self.target = nn.Sequential(
            layer_init(nn.Conv2d(in_channels=1, out_channels=32, kernel_size=8, stride=4)),
            nn.LeakyReLU(leaky_slope),
            layer_init(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2)),
            nn.LeakyReLU(leaky_slope),
            layer_init(nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)),
            nn.LeakyReLU(leaky_slope),
            nn.Flatten(),
            layer_init(nn.Linear(feature_output, 512)),
        )

        # target network is not trainable
        for param in self.target.parameters():
            param.requires_grad = False

    def forward(self, next_obs):
        target_feature = self.target(next_obs)
        predict_feature = self.predictor(next_obs)

        return predict_feature, target_feature


@torch.no_grad()
def intrinsic_reward(rnd_model: RNDModel, rnd_obs: torch.Tensor) -> torch.Tensor:
    """PORT: moved from the training loop of the original (same operations).

    Intrinsic reward per sample: squared prediction error of the predictor against the fixed
    target network, summed over the features and halved (the OpenAI code uses the mean; the
    scale is removed by the reward normalization).
    rnd_obs: normalized observations from ObsNormalizer, (N, 1, 84, 84) -> (N,)
    """
    target_next_feature = rnd_model.target(rnd_obs)
    predict_next_feature = rnd_model.predictor(rnd_obs)
    return ((target_next_feature - predict_next_feature).pow(2).sum(1) / 2).data


def predictor_loss(rnd_model: RNDModel, rnd_obs: torch.Tensor, update_proportion: float) -> torch.Tensor:
    """PORT: moved from the training loop of the original (same operations).

    Training loss of the RND predictor: mean squared error against the fixed target over the
    features, for a random share `update_proportion` of the samples (mask per sample), averaged
    over the kept samples (at least 1). Draws one random number per sample from torch's
    generator on rnd_obs's device.
    rnd_obs: normalized observations from ObsNormalizer, (N, 1, 84, 84) -> shape (1,)
    """
    device = rnd_obs.device
    predict_next_state_feature, target_next_state_feature = rnd_model(rnd_obs)
    forward_loss = F.mse_loss(
        predict_next_state_feature, target_next_state_feature.detach(), reduction="none"
    ).mean(-1)

    mask = torch.rand(len(forward_loss), device=device)
    mask = (mask < update_proportion).float()  # PORT: was .type(torch.FloatTensor).to(device)
    forward_loss = (forward_loss * mask).sum() / torch.max(
        mask.sum(), torch.tensor([1], device=device, dtype=torch.float32)
    )
    return forward_loss


class RewardForwardFilter:
    def __init__(self, gamma):
        self.rewems = None
        self.gamma = gamma

    def update(self, rews):
        if self.rewems is None:
            self.rewems = rews
        else:
            self.rewems = self.rewems * self.gamma + rews
        return self.rewems


def update_int_reward_rms(curiosity_rewards: np.ndarray, discounted_reward: RewardForwardFilter,
                          reward_rms: RunningMeanStd, mode: str):
    """PORT: update the intrinsic-reward statistics with the rollout's rewards (num_steps, num_envs).

    "paper" (default): OpenAI RND code (ppo_agent.py, PpoAgent.update). Its buffer is
    (nenvs, nsteps), so `.T` iterates over time: the forward filter accumulates the discounted
    intrinsic return of each env over time; statistics over all num_steps * num_envs values.
    "cleanrl": the reference script. Its buffer is (num_steps, num_envs), so the same `.T`
    iterates over the envs: the filter discounts across the env axis, and count = num_envs.
    """
    if mode == "paper":
        rffs_int = np.array([discounted_reward.update(rews) for rews in curiosity_rewards])
        reward_rms.update(rffs_int.ravel())
    elif mode == "cleanrl":
        curiosity_reward_per_env = np.array(
            [discounted_reward.update(reward_per_step) for reward_per_step in curiosity_rewards.T]
        )
        mean, std, count = (
            np.mean(curiosity_reward_per_env),
            np.std(curiosity_reward_per_env),
            len(curiosity_reward_per_env),
        )
        reward_rms.update_from_moments(mean, std**2, count)
    else:
        raise ValueError(f"unknown int_reward_norm {mode!r}")


def last_frames_for_rnd(next_obs_np: np.ndarray, infos: dict) -> np.ndarray:
    """PORT: newest frame of each env's real next observation.

    With same-step autoreset, `next_obs` of a finished env is already the first observation of
    the next episode; the observation the action actually led to is `infos["final_obs"]`.
    The intrinsic reward of that transition uses the latter, as in the reference (envpool returns
    the final observation on the done step). The paper code used the reset observation here.
    """
    frames = next_obs_np[:, 3].copy()
    if "final_obs" in infos:
        for i in np.flatnonzero(infos["_final_obs"]):
            frames[i] = infos["final_obs"][i][3]
    return frames


def frames_for_rnd(next_obs_np: np.ndarray, infos: dict, score_reset_frame: bool = False) -> np.ndarray:
    """PORT: the frame of each env that RND scores after a step (newest frame, uint8).

    The two rules differ only on a step that ends an episode:
    - score_reset_frame=False (default): the last frame of the finished episode
      (last_frames_for_rnd), as the reference effectively does.
    - score_reset_frame=True (--rnd-score-reset-frame): the first frame of the new episode, as
      the original code does. Its vector env replaces the last observation with the reset
      observation, so RND never sees an episode's last frame. With same-step autoreset that
      frame is simply the newest frame of `next_obs`, which is also the next rollout observation.
    """
    if score_reset_frame:
        return next_obs_np[:, 3].copy()
    return last_frames_for_rnd(next_obs_np, infos)
