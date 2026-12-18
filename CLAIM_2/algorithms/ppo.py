import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from common.networks import encoder, orthogonal


def gae(rewards, values, next_values, masks, streams, gamma, lam):
    """Interleaved or partial rollouts; zero tail per stream, but bootstrap delta."""
    advantages = np.empty_like(values)
    carry = {}
    for t in range(len(values) - 1, -1, -1):
        discount = gamma * masks[t]
        delta = rewards[t] + discount * next_values[t] - values[t]
        carry[streams[t]] = delta + discount * lam * carry.get(streams[t], 0.)
        advantages[t] = carry[streams[t]]
    return advantages, advantages + values


def combine_advantages(e, i, w_e, w_i, normalize):
    result = w_e * e if i is None else w_e * e + w_i * i
    if normalize and result.numel() > 1:
        result = (result - result.mean()) / (result.std(unbiased=False) + 1e-8)
    return result


def clipped_policy_loss(new_logp, old_logp, advantages, clip):
    ratio = (new_logp - old_logp).exp()
    objective = torch.minimum(ratio * advantages,
                              ratio.clamp(1 - clip, 1 + clip) * advantages)
    return -objective.mean(), ratio


class PPO(nn.Module):
    def __init__(self, actions, cfg, device):
        super().__init__()
        self.cfg, self.device = cfg, device
        self.encoder = encoder().apply(orthogonal)
        self.actor = orthogonal(nn.Linear(512, actions), .01)
        self.ext = orthogonal(nn.Linear(512, 1), 1.)
        with torch.random.fork_rng(devices=[]):
            self.intr = orthogonal(nn.Linear(512, 1), 1.) if cfg.rnd else None
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=cfg.learning_rate, eps=1e-5)
        self.optimizers = {"ppo": self.optimizer}

    def forward(self, obs):
        h = self.encoder(obs.float() / 255.)
        return (self.actor(h), self.ext(h).squeeze(-1),
                self.intr(h).squeeze(-1) if self.intr is not None else None)

    @torch.no_grad()
    def act(self, obs, *, greedy=False, step=0, rng=None):
        logits, *_ = self(torch.as_tensor(obs, device=self.device))
        if greedy:
            return logits.argmax(-1).cpu().numpy(), None
        policy = Categorical(logits=logits)
        actions = policy.sample()
        return actions.cpu().numpy(), policy.log_prob(actions).cpu().numpy()

    @torch.no_grad()
    def values(self, observations):
        ext, intr = [], []
        for start in range(0, len(observations), self.cfg.batch_size):
            _, e, i = self(torch.as_tensor(observations[start:start + self.cfg.batch_size],
                                          device=self.device))
            ext.append(e.cpu().numpy())
            if i is not None:
                intr.append(i.cpu().numpy())
        return np.concatenate(ext), np.concatenate(intr) if intr else None

    def optimize(self, transitions, old_logp, bonuses, completed_before, rng):
        c = self.cfg
        obs = np.stack([t.obs for t in transitions])
        successors = np.stack([t.next_obs for t in transitions])
        streams = [t.stream for t in transitions]
        ve, vi = self.values(obs)
        ne, ni = self.values(successors)
        ae, re = gae([t.reward for t in transitions], ve, ne,
                     [t.mask_e for t in transitions], streams, c.gamma_e, c.gae_lambda)
        ai = ri = None
        if vi is not None:
            ai, ri = gae(bonuses, vi, ni, [t.mask_i for t in transitions],
                         streams, c.gamma_i, c.gae_lambda)

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(x, dtype=dtype, device=self.device)

        advantages = combine_advantages(tensor(ae), tensor(ai) if ai is not None else None,
                                        c.w_e, c.intrinsic_weight, c.normalize_advantage)
        re_t = tensor(re)
        ri_t = tensor(ri) if ri is not None else None
        actions = tensor([t.action for t in transitions], torch.long)
        old = tensor(old_logp)
        lr = c.learning_rate
        if c.anneal_lr:
            lr *= 1 - completed_before / (c.total_timesteps - c.warmup)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        diagnostics = {}
        updates = 0
        for _ in range(c.ppo_epochs):
            order = rng.permutation(len(obs))
            for start in range(0, len(obs), c.batch_size):
                pick = order[start:start + c.batch_size]
                index = tensor(pick, torch.long)
                logits, e, i = self(tensor(obs[pick], torch.uint8))
                policy = Categorical(logits=logits)
                new = policy.log_prob(actions[index])
                p_loss, ratio = clipped_policy_loss(new, old[index], advantages[index], c.clip)
                e_loss = F.mse_loss(e, re_t[index])
                i_loss = F.mse_loss(i, ri_t[index]) if i is not None else 0.
                entropy = policy.entropy().mean()
                loss = p_loss + c.value_coef * (e_loss + i_loss) - c.entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), c.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    logratio = new - old[index]
                    batch_stats = {
                        "loss": loss.item(), "policy_loss": p_loss.item(),
                        "entropy": entropy.item(), "approx_kl": ((ratio - 1) - logratio).mean().item(),
                        "clip_fraction": ((ratio - 1).abs() > c.clip).float().mean().item(),
                        "critic_loss/e": e_loss.item(), "value/e": e.abs().mean().item(),
                        "target/e": re_t[index].abs().mean().item(), "learning_rate": lr,
                    }
                    if i is not None:
                        batch_stats.update({"critic_loss/i": i_loss.item(), "value/i": i.abs().mean().item(),
                                            "target/i": ri_t[index].abs().mean().item()})
                    for key, value in batch_stats.items():
                        diagnostics[key] = diagnostics.get(key, 0.) + value
                updates += 1
        diagnostics = {k: v / updates for k, v in diagnostics.items()}
        for label, returns, values in (("e", re, ve), ("i", ri, vi)):
            if returns is not None and np.var(returns) > 1e-12:
                diagnostics[f"explained_variance/{label}"] = float(
                    1 - np.var(returns - values) / np.var(returns))
        return diagnostics, updates
