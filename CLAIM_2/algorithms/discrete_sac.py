from copy import deepcopy
from math import log

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from common.networks import (QNetwork, encoder, head_diagnostics, head_loss, kaiming,
                             update_target, validate_target_vectors, weighted)


@torch.no_grad()
def joint_targets(q1, q2, next_logp, reward_e, reward_i, mask_e, mask_i,
                  gamma_e, gamma_i, w_e, w_i, alpha):
    """Choose one whole twin per action, using its discounted masked contribution."""
    validate_target_vectors(q1, reward_e, reward_i, mask_e, mask_i)
    if (q2[0].shape != q1[0].shape or next_logp.shape != q1[0].shape
            or (q1[1] is None) != (q2[1] is None)
            or (q2[1] is not None and q2[1].shape != q2[0].shape)):
        raise ValueError("SAC twins and successor log probabilities must match [batch, action]")
    de = gamma_e * mask_e[:, None]
    e1, i1 = q1
    e2, i2 = q2
    b1, b2 = w_e * de * e1, w_e * de * e2
    if i1 is not None:
        di = gamma_i * mask_i[:, None]
        b1, b2 = b1 + w_i * di * i1, b2 + w_i * di * i2
    first = b1 <= b2
    p = next_logp.exp()
    ext = torch.where(first, e1, e2) - (alpha / w_e) * next_logp
    y_e = reward_e + de[:, 0] * (p * ext).sum(-1)
    if i1 is None:
        return y_e, None
    intr = torch.where(first, i1, i2)
    return y_e, reward_i + di[:, 0] * (p * intr).sum(-1)


def actor_loss(logp, score, alpha):
    return (logp.exp() * (alpha.detach() * logp - score.detach())).sum(-1).mean()


def temperature_loss(log_alpha, logp, target_entropy):
    with torch.no_grad():
        entropy = -(logp.exp() * logp).sum(-1).mean()
    # Gradient descent lowers alpha when entropy is above the target.
    return log_alpha.exp() * (entropy - target_entropy)


class DiscreteSAC(nn.Module):
    def __init__(self, actions, cfg, device):
        super().__init__()
        self.cfg, self.device = cfg, device
        self.actor = nn.Sequential(encoder(), nn.Linear(512, actions)).apply(kaiming)
        self.q1, self.q2 = QNetwork(actions, cfg.rnd, sac=True), QNetwork(actions, cfg.rnd, sac=True)
        self.target1 = deepcopy(self.q1).requires_grad_(False)
        self.target2 = deepcopy(self.q2).requires_grad_(False)
        initial = torch.tensor(log(cfg.alpha), dtype=torch.float32)
        if cfg.autotune:
            self.log_alpha = nn.Parameter(initial)
        else:
            self.register_buffer("log_alpha", initial)
        self.target_entropy = cfg.target_entropy_scale * log(actions)
        self.to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate, eps=1e-4)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()),
                                     lr=cfg.critic_lr, eps=1e-4)
        self.optimizers = {"actor": self.actor_opt, "critics": self.q_opt}
        if cfg.autotune:
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.critic_lr, eps=1e-4)
            self.optimizers["alpha"] = self.alpha_opt

    @property
    def alpha(self):
        return self.log_alpha.detach().exp()

    def logits(self, obs):
        return self.actor(obs.float() / 255.)

    @torch.no_grad()
    def act(self, obs, *, greedy=False, step=0, rng=None):
        logits = self.logits(torch.as_tensor(obs, device=self.device))
        actions = logits.argmax(-1) if greedy else Categorical(logits=logits).sample()
        return actions.cpu().numpy(), None

    def sync(self):
        update_target(self.target1, self.q1, self.cfg.tau)
        update_target(self.target2, self.q2, self.cfg.tau)

    @staticmethod
    def step_optimizer(optimizer, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Discrete SAC loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_((p for group in optimizer.param_groups for p in group["params"]),
                                 float("inf"), error_if_nonfinite=True)
        optimizer.step()

    def optimize(self, batch, bonus):
        c, alpha = self.cfg, self.alpha
        with torch.no_grad():
            targets = joint_targets(
                self.target1(batch.next_obs), self.target2(batch.next_obs),
                F.log_softmax(self.logits(batch.next_obs), dim=-1),
                batch.reward, bonus, batch.mask_e, batch.mask_i, c.gamma_e, c.gamma_i,
                c.w_e, c.intrinsic_weight, alpha)
        q1, q2 = self.q1(batch.obs), self.q2(batch.obs)
        loss1, heads1 = head_loss(q1, targets, batch.action)
        loss2, heads2 = head_loss(q2, targets, batch.action)
        self.step_optimizer(self.q_opt, loss1 + loss2)
        # Actor gets no critic or temperature gradients.
        with torch.no_grad():
            score = torch.minimum(weighted(self.q1(batch.obs), c.w_e, c.intrinsic_weight),
                                  weighted(self.q2(batch.obs), c.w_e, c.intrinsic_weight))
        logp = F.log_softmax(self.logits(batch.obs), dim=-1)
        policy_loss = actor_loss(logp, score, alpha)
        self.step_optimizer(self.actor_opt, policy_loss)
        stats = {"loss": (loss1 + loss2).item(), "actor_loss": policy_loss.item(),
                 "entropy": -(logp.detach().exp() * logp.detach()).sum(-1).mean().item(),
                 "joint_target": weighted(targets, c.w_e, c.intrinsic_weight).abs().mean().item()}
        diag1, diag2 = head_diagnostics(q1, targets, heads1), head_diagnostics(q2, targets, heads2)
        stats.update({key: (value + diag2[key]) / 2 for key, value in diag1.items()})
        stats.update({f"twin1/{key}": val for key, val in diag1.items() if key.startswith("critic_loss/")})
        stats.update({f"twin2/{key}": val for key, val in diag2.items() if key.startswith("critic_loss/")})
        if c.autotune:
            a_loss = temperature_loss(self.log_alpha, logp, self.target_entropy)
            self.step_optimizer(self.alpha_opt, a_loss)
            stats["alpha_loss"] = a_loss.item()
        stats["alpha"] = self.alpha.item()
        return stats, 2 + int(c.autotune)
