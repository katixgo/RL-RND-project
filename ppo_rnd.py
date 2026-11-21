# Port of CleanRL's ppo_rnd_envpool.py (MIT license, see reference/LICENSE-cleanrl.txt) to
# gymnasium + ale-py. The original is in reference/ppo_rnd_envpool.py; docs and results of the
# original: https://docs.cleanrl.dev/rl-algorithms/ppo-rnd/#ppo_rnd_envpoolpy
# Every change to the original is marked with "PORT:" and listed in README.md.
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from atari_env import describe, make_config, make_vector_env


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    device: str = "auto"
    """PORT: torch device: "auto" (cuda > mps > cpu), or e.g. "cuda", "cuda:1", "mps", "cpu" """
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: Optional[str] = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder) (unused, as in the original)"""

    # Algorithm specific arguments
    env_id: str = "MontezumaRevenge-v5"
    """the id of the environment"""
    total_timesteps: int = 2000000000
    """total timesteps of the experiments"""
    learning_rate: float = 1e-4
    """the learning rate of the optimizer"""
    num_envs: int = 128
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = False
    """PORT: Toggle learning rate annealing for policy and value networks (original default: True). Off by default: the linear decay is stretched over total_timesteps, so in shortened runs it cuts learning off early and makes results depend on the planned run length. The OpenAI RND code uses a constant rate. Use --anneal-lr to match the reference script."""
    gamma: float = 0.999
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = False
    """PORT: Toggles advantages normalization (original default: True; OpenAI RND code: none). Use --norm-adv to match the reference script."""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = False
    """PORT: Toggles whether or not to use a clipped loss for the value function, as per the paper (original default: True; OpenAI RND code: unclipped). Use --clip-vloss to match the reference script."""
    ent_coef: float = 0.001
    """coefficient of the entropy"""
    vf_coef: float = 1.0
    """PORT: coefficient of the value function, applied to 0.5 * MSE per value head (original default: 0.5; OpenAI RND code: 1.0). Use --vf-coef 0.5 to match the reference script."""
    max_grad_norm: float = 0.0
    """PORT: the maximum norm for the gradient clipping, 0 = no clipping (original default: 0.5; OpenAI RND code: no clipping). Use --max-grad-norm 0.5 to match the reference script."""
    target_kl: Optional[float] = None
    """the target KL divergence threshold"""
    adam_eps: float = 1e-8
    """PORT: epsilon of the Adam optimizer (original: hard-coded 1e-5; OpenAI RND code: TensorFlow's default 1e-8). Use --adam-eps 1e-5 to match the reference script."""

    # RND arguments
    update_proportion: float = 0.25
    """proportion of exp used for predictor update"""
    int_coef: float = 1.0
    """coefficient of intrinsic reward (PORT: help text fixed, swapped with ext_coef in the original)"""
    ext_coef: float = 2.0
    """coefficient of extrinsic reward (PORT: help text fixed, swapped with int_coef in the original)"""
    int_gamma: float = 0.99
    """Intrinsic reward discount rate"""
    num_iterations_obs_norm_init: int = 50
    """number of iterations to initialize the observations normalization parameters"""
    int_reward_norm: Literal["paper", "cleanrl"] = "paper"
    """PORT: intrinsic reward normalization. "paper" (default): OpenAI RND code (discounted-return filter runs over time, statistics over all rewards); "cleanrl": as the original script (filter runs over the env axis, statistics counted per env)"""

    # PORT: environment settings (see atari_env.py). The preset sets all of them;
    # each one below overrides the preset if given.
    env_preset: Literal["paper", "cleanrl"] = "paper"
    """"paper": original RND code (episode ends at game over, 4500-step cap, no noop/fire reset, zero-padded stack); "cleanrl": envpool 0.6.6 as in the reference script (life loss ends the episode, 108000-step cap, noop + fire reset, first-frame padding)"""
    episodic_life: Optional[bool] = None
    """override: a lost life ends the episode"""
    max_episode_steps: Optional[int] = None
    """override: episode cap in agent steps"""
    noop_max: Optional[int] = None
    """override: max number of noop actions at reset (0 = none)"""
    fire_reset: Optional[bool] = None
    """override: press FIRE at reset"""
    stack_padding: Optional[Literal["zeros", "first_frame"]] = None
    """override: frame-stack padding after a game reset"""
    vector_mode: Literal["async", "sync"] = "async"
    """"async": one process per env; "sync": all envs in the main process (for debugging)"""

    # PORT: checkpointing
    checkpoint_dir: str = "checkpoints"
    """checkpoints are saved to <checkpoint_dir>/<run_name>/latest.pt"""
    checkpoint_every: int = 50
    """save a checkpoint every N iterations (0: only at the end / at --stop-after-iterations)"""
    resume: Optional[str] = None
    """resume from a checkpoint file or a run's checkpoint directory; all other settings are taken from the checkpoint except those in RESUME_OVERRIDABLE"""
    stop_after_iterations: Optional[int] = None
    """save a checkpoint and exit after this many iterations in this process (e.g. for cluster time limits)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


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


# ALGO LOGIC: initialize agent here:
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 448)),
            nn.ReLU(),
        )
        self.extra_layer = nn.Sequential(layer_init(nn.Linear(448, 448), std=0.1), nn.ReLU())
        self.actor = nn.Sequential(
            layer_init(nn.Linear(448, 448), std=0.01),
            nn.ReLU(),
            layer_init(nn.Linear(448, envs.single_action_space.n), std=0.01),
        )
        self.critic_ext = layer_init(nn.Linear(448, 1), std=0.01)
        self.critic_int = layer_init(nn.Linear(448, 1), std=0.01)

    # PORT: x may be uint8; `x / 255.0` gives the same float32 values as for a float32 input.
    def get_action_and_value(self, x, action=None):
        hidden = self.network(x / 255.0)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        features = self.extra_layer(hidden)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            self.critic_ext(features + hidden),
            self.critic_int(features + hidden),
        )

    def get_value(self, x):
        hidden = self.network(x / 255.0)
        features = self.extra_layer(hidden)
        return self.critic_ext(features + hidden), self.critic_int(features + hidden)


class RNDModel(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        feature_output = 7 * 7 * 64

        # Prediction network
        self.predictor = nn.Sequential(
            layer_init(nn.Conv2d(in_channels=1, out_channels=32, kernel_size=8, stride=4)),
            nn.LeakyReLU(),
            layer_init(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2)),
            nn.LeakyReLU(),
            layer_init(nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)),
            nn.LeakyReLU(),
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
            nn.LeakyReLU(),
            layer_init(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2)),
            nn.LeakyReLU(),
            layer_init(nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)),
            nn.LeakyReLU(),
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


# PORT: device selection CUDA > Apple MPS > CPU, with override.
def select_device(choice: str, allow_cuda: bool) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if allow_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


def finished_games(infos: dict):
    """PORT: yields (env_index, stats) for every env whose full game ended in this step.

    stats: unclipped full-game return "r", length "l" (agent steps) and, for Montezuma's
    Revenge / Pitfall, the visited "rooms". With same-step autoreset the step's info of a
    finished env is in infos["final_info"].
    """
    final = infos.get("final_info")
    if not final or "episode" not in final:
        return
    ep = final["episode"]
    for i in np.flatnonzero(final["_episode"]):
        stats = {"r": float(ep["r"][i]), "l": int(ep["l"][i])}
        if "rooms" in ep:
            stats["rooms"] = ep["rooms"][i]
        yield i, stats


# PORT: checkpointing -------------------------------------------------------------------------
# Settings that may differ when resuming (they don't change the algorithm).
RESUME_OVERRIDABLE = ("resume", "device", "cuda", "vector_mode", "checkpoint_dir", "checkpoint_every",
                      "stop_after_iterations")


def rms_state(rms: RunningMeanStd) -> dict:
    return {"mean": rms.mean, "var": rms.var, "count": rms.count}


def load_rms_state(rms: RunningMeanStd, state: dict):
    rms.mean, rms.var, rms.count = state["mean"], state["var"], state["count"]


def rng_states(device: torch.device) -> dict:
    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        states["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        states["mps"] = torch.mps.get_rng_state()
    return states


def load_rng_states(states: dict, device: torch.device):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if device.type == "cuda" and "cuda" in states and len(states["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(states["cuda"])
    elif device.type == "mps" and "mps" in states:
        torch.mps.set_rng_state(states["mps"])
    else:
        print("warning: GPU random state not restored (different device type than when saved)")


def resolve_checkpoint_path(path: str) -> str:
    return os.path.join(path, "latest.pt") if os.path.isdir(path) else path


def save_checkpoint(path: str, state: dict):
    """Write to a temporary file first, so an interruption never leaves a broken checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


if __name__ == "__main__":
    args = tyro.cli(Args)
    checkpoint = None
    if args.resume:
        # PORT: resume with the saved settings (only RESUME_OVERRIDABLE may change)
        checkpoint_path = resolve_checkpoint_path(args.resume)
        # weights_only=False: the checkpoint also holds numpy arrays and RNG states. Only load
        # checkpoints you created yourself.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        keep = {k: getattr(args, k) for k in RESUME_OVERRIDABLE}
        defaults = vars(Args())
        ignored = [
            k for k, v in vars(args).items()
            if k not in RESUME_OVERRIDABLE and v != defaults[k] and v != checkpoint["args"].get(k)
        ]
        if ignored:
            print(f"warning: resuming uses the checkpoint's settings; ignoring command-line values for {ignored}")
        args = Args(**{**checkpoint["args"], **keep})
        run_name = checkpoint["run_name"]
        print(f"resuming {run_name} from {checkpoint_path} (iteration {checkpoint['update']}, global_step {checkpoint['global_step']})")
    else:
        args.batch_size = int(args.num_envs * args.num_steps)
        args.minibatch_size = int(args.batch_size // args.num_minibatches)
        args.num_iterations = args.total_timesteps // args.batch_size
        run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    checkpoint_path = os.path.join(args.checkpoint_dir, run_name, "latest.pt")
    # PORT: resolve the environment preset and overrides
    env_config = make_config(
        args.env_preset,
        episodic_life=args.episodic_life,
        max_episode_steps=args.max_episode_steps,
        noop_max=args.noop_max,
        fire_reset=args.fire_reset,
        stack_padding=args.stack_padding,
    )
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            # PORT: continue the same wandb run when resuming
            id=checkpoint.get("wandb_id") if checkpoint else None,
            resume="allow" if checkpoint else None,
        )
    if checkpoint is None:
        writer = SummaryWriter(f"runs/{run_name}")
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
        )
        writer.add_text("env_config", describe(env_config))
    else:
        # PORT: same log directory; drop events a crashed run logged after the checkpoint
        writer = SummaryWriter(f"runs/{run_name}", purge_step=checkpoint["global_step"] + 1)

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = select_device(args.device, args.cuda)
    print(f"device: {device} | env: {args.env_id}, preset={args.env_preset} ({describe(env_config)})")

    # env setup
    # PORT: gymnasium vector env with same-step autoreset instead of envpool (see atari_env.py)
    envs = make_vector_env(args.env_id, args.num_envs, args.seed, env_config, args.vector_mode)
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = Agent(envs).to(device)
    rnd_model = RNDModel(4, envs.single_action_space.n).to(device)
    combined_parameters = list(agent.parameters()) + list(rnd_model.predictor.parameters())
    optimizer = optim.Adam(
        combined_parameters,
        lr=args.learning_rate,
        eps=args.adam_eps,  # PORT: was hard-coded 1e-5 (default now 1e-8, as the OpenAI code)
    )

    reward_rms = RunningMeanStd()
    obs_rms = RunningMeanStd(shape=(1, 1, 84, 84))
    discounted_reward = RewardForwardFilter(args.int_gamma)

    # ALGO Logic: Storage setup
    # PORT: observations are stored as uint8 (as delivered by the env) instead of float32
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape, dtype=torch.uint8).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    curiosity_rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    ext_values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    int_values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    avg_returns = deque(maxlen=20)
    all_rooms = set()  # PORT: rooms visited so far (Montezuma's Revenge / Pitfall)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_update = 1
    if checkpoint is not None:
        # PORT: restore everything needed to continue unchanged
        agent.load_state_dict(checkpoint["agent"])
        rnd_model.load_state_dict(checkpoint["rnd_model"])  # predictor and the fixed target
        optimizer.load_state_dict(checkpoint["optimizer"])
        load_rms_state(obs_rms, checkpoint["obs_rms"])
        load_rms_state(reward_rms, checkpoint["reward_rms"])
        discounted_reward.rewems = checkpoint["reward_filter"]
        avg_returns.extend(checkpoint["avg_returns"])
        all_rooms.update(checkpoint["all_rooms"])
        global_step = checkpoint["global_step"]
        start_update = checkpoint["update"] + 1
    start_global_step = global_step
    start_time = time.time()
    # PORT: env i is seeded with seed + i. The emulator state is not checkpointed: after a resume
    # all envs start new games (seeded differently, so they don't replay the first episodes).
    env_seed = args.seed if checkpoint is None else args.seed + checkpoint["update"] * args.num_envs
    next_obs, _ = envs.reset(seed=env_seed)
    next_obs = torch.from_numpy(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    num_updates = args.total_timesteps // args.batch_size

    if checkpoint is None:
        print("Start to initialize observation normalization parameter.....")
        # PORT: preallocated uint8 buffer instead of a Python list; int frames -> float64 statistics as before
        next_ob = np.zeros((args.num_steps * args.num_envs, 1, 84, 84), dtype=np.uint8)
        for step in range(args.num_steps * args.num_iterations_obs_norm_init):
            acs = np.random.randint(0, envs.single_action_space.n, size=(args.num_envs,))
            s, r, term, trunc, _ = envs.step(acs)
            pos = (step % args.num_steps) * args.num_envs
            next_ob[pos : pos + args.num_envs] = s[:, 3:4]

            if (step + 1) % args.num_steps == 0:
                obs_rms.update(next_ob.astype(np.float64))
        print("End to initialize...")
        # Note (unchanged from the original): next_obs still holds the observation from envs.reset(),
        # not the one the random agent left the envs in, so the first transition of the first rollout
        # starts from a stale observation.
    else:
        load_rng_states(checkpoint["rng"], device)  # last, after everything that consumes random numbers
    normalize_obs = ObsNormalizer(obs_rms, device)

    for update in range(start_update, num_updates + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += 1 * args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                value_ext, value_int = agent.get_value(obs[step])
                ext_values[step], int_values[step] = (
                    value_ext.flatten(),
                    value_int.flatten(),
                )
                action, logprob, _, _, _ = agent.get_action_and_value(obs[step])

            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            # PORT: 5-value step API; done = terminated or truncated, as envpool's `done`
            next_obs_np, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.from_numpy(next_obs_np).to(device), torch.Tensor(done).to(device)
            with torch.no_grad():  # PORT: no_grad (the original kept only `.data` of the result)
                rnd_next_obs = normalize_obs(torch.from_numpy(last_frames_for_rnd(next_obs_np, infos)).to(device))
                target_next_feature = rnd_model.target(rnd_next_obs)
                predict_next_feature = rnd_model.predictor(rnd_next_obs)
                curiosity_rewards[step] = ((target_next_feature - predict_next_feature).pow(2).sum(1) / 2).data
            # PORT: log when a full game ends (game over or step cap); the original logged at
            # game over only (`done and lives == 0`). Returns are unclipped full-game scores.
            for idx, ep in finished_games(infos):
                avg_returns.append(ep["r"])
                epi_ret = np.average(avg_returns)
                msg = ""
                if "rooms" in ep:
                    all_rooms.update(ep["rooms"])
                    msg = f", rooms={list(ep['rooms'])}"
                    writer.add_scalar("charts/episode_rooms", len(ep["rooms"]), global_step)
                    writer.add_scalar("charts/total_rooms", len(all_rooms), global_step)
                print(
                    f"global_step={global_step}, episodic_return={ep['r']}, curiosity_reward={np.mean(curiosity_rewards[step].cpu().numpy())}{msg}"
                )
                writer.add_scalar("charts/avg_episodic_return", epi_ret, global_step)
                writer.add_scalar("charts/episodic_return", ep["r"], global_step)
                writer.add_scalar(
                    "charts/episode_curiosity_reward",
                    curiosity_rewards[step][idx],
                    global_step,
                )
                writer.add_scalar("charts/episodic_length", ep["l"], global_step)

        update_int_reward_rms(curiosity_rewards.cpu().numpy(), discounted_reward, reward_rms, args.int_reward_norm)

        curiosity_rewards /= np.sqrt(reward_rms.var)

        # bootstrap value if not done
        with torch.no_grad():
            next_value_ext, next_value_int = agent.get_value(next_obs)
            next_value_ext, next_value_int = next_value_ext.reshape(1, -1), next_value_int.reshape(1, -1)
            ext_advantages = torch.zeros_like(rewards, device=device)
            int_advantages = torch.zeros_like(curiosity_rewards, device=device)
            ext_lastgaelam = 0
            int_lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    ext_nextnonterminal = 1.0 - next_done
                    int_nextnonterminal = 1.0
                    ext_nextvalues = next_value_ext
                    int_nextvalues = next_value_int
                else:
                    ext_nextnonterminal = 1.0 - dones[t + 1]
                    int_nextnonterminal = 1.0
                    ext_nextvalues = ext_values[t + 1]
                    int_nextvalues = int_values[t + 1]
                ext_delta = rewards[t] + args.gamma * ext_nextvalues * ext_nextnonterminal - ext_values[t]
                int_delta = curiosity_rewards[t] + args.int_gamma * int_nextvalues * int_nextnonterminal - int_values[t]
                ext_advantages[t] = ext_lastgaelam = (
                    ext_delta + args.gamma * args.gae_lambda * ext_nextnonterminal * ext_lastgaelam
                )
                int_advantages[t] = int_lastgaelam = (
                    int_delta + args.int_gamma * args.gae_lambda * int_nextnonterminal * int_lastgaelam
                )
            ext_returns = ext_advantages + ext_values
            int_returns = int_advantages + int_values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_ext_advantages = ext_advantages.reshape(-1)
        b_int_advantages = int_advantages.reshape(-1)
        b_ext_returns = ext_returns.reshape(-1)
        b_int_returns = int_returns.reshape(-1)
        b_ext_values = ext_values.reshape(-1)

        b_advantages = b_int_advantages * args.int_coef + b_ext_advantages * args.ext_coef

        # PORT: float32 statistics of the uint8 frames, as the original's float32 buffer
        obs_rms.update(b_obs[:, 3, :, :].reshape(-1, 1, 84, 84).cpu().numpy().astype(np.float32))
        normalize_obs.refresh()

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)

        # PORT: the RND input is normalized per minibatch below (same statistics, same values)
        # instead of once for the whole batch, to save GPU memory.

        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                predict_next_state_feature, target_next_state_feature = rnd_model(normalize_obs(b_obs[mb_inds, 3]))
                forward_loss = F.mse_loss(
                    predict_next_state_feature, target_next_state_feature.detach(), reduction="none"
                ).mean(-1)

                mask = torch.rand(len(forward_loss), device=device)
                mask = (mask < args.update_proportion).float()  # PORT: was .type(torch.FloatTensor).to(device)
                forward_loss = (forward_loss * mask).sum() / torch.max(
                    mask.sum(), torch.tensor([1], device=device, dtype=torch.float32)
                )
                _, newlogprob, entropy, new_ext_values, new_int_values = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions.long()[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                new_ext_values, new_int_values = new_ext_values.view(-1), new_int_values.view(-1)
                if args.clip_vloss:
                    ext_v_loss_unclipped = (new_ext_values - b_ext_returns[mb_inds]) ** 2
                    ext_v_clipped = b_ext_values[mb_inds] + torch.clamp(
                        new_ext_values - b_ext_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    ext_v_loss_clipped = (ext_v_clipped - b_ext_returns[mb_inds]) ** 2
                    ext_v_loss_max = torch.max(ext_v_loss_unclipped, ext_v_loss_clipped)
                    ext_v_loss = 0.5 * ext_v_loss_max.mean()
                else:
                    ext_v_loss = 0.5 * ((new_ext_values - b_ext_returns[mb_inds]) ** 2).mean()

                int_v_loss = 0.5 * ((new_int_values - b_int_returns[mb_inds]) ** 2).mean()
                v_loss = ext_v_loss + int_v_loss
                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef + forward_loss

                optimizer.zero_grad()
                loss.backward()
                if args.max_grad_norm:
                    nn.utils.clip_grad_norm_(
                        combined_parameters,
                        args.max_grad_norm,
                    )
                optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
                    break

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/fwd_loss", forward_loss.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        # PORT: SPS of this process (identical to the original for a run that was not resumed)
        sps = int((global_step - start_global_step) / (time.time() - start_time))
        print("SPS:", sps)
        writer.add_scalar("charts/SPS", sps, global_step)

        # PORT: checkpointing
        stop = args.stop_after_iterations is not None and update - start_update + 1 >= args.stop_after_iterations
        if (args.checkpoint_every and update % args.checkpoint_every == 0) or update == num_updates or stop:
            save_checkpoint(
                checkpoint_path,
                {
                    "args": vars(args),
                    "run_name": run_name,
                    "update": update,
                    "global_step": global_step,
                    "agent": agent.state_dict(),
                    "rnd_model": rnd_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "obs_rms": rms_state(obs_rms),
                    "reward_rms": rms_state(reward_rms),
                    "reward_filter": discounted_reward.rewems,
                    "avg_returns": list(avg_returns),
                    "all_rooms": sorted(all_rooms),
                    "rng": rng_states(device),
                    "wandb_id": wandb.run.id if args.track else None,
                },
            )
            print(f"checkpoint saved: {checkpoint_path} (iteration {update})")
        if stop:
            print(f"stopping after {args.stop_after_iterations} iterations; resume with --resume {checkpoint_path}")
            break

    envs.close()
    writer.close()
