from copy import deepcopy

import numpy as np
import torch
from torch import nn

from common.networks import QNetwork, head_diagnostics, head_loss, update_target, validate_target_vectors, weighted


@torch.no_grad()
def bellman_targets(q, reward_e, reward_i, mask_e, mask_i, gamma_e, gamma_i, w_e, w_i):
    validate_target_vectors(q, reward_e, reward_i, mask_e, mask_i)
    a = weighted(q, w_e, w_i).argmax(dim=-1, keepdim=True)
    e, i = q
    y_e = reward_e + gamma_e * mask_e * e.gather(1, a).squeeze(1)
    y_i = None if i is None else reward_i + gamma_i * mask_i * i.gather(1, a).squeeze(1)
    return y_e, y_i


class DQN(nn.Module):
    def __init__(self, actions, cfg, device):
        super().__init__()
        self.cfg, self.device, self.actions = cfg, device, actions
        self.online = QNetwork(actions, cfg.rnd)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.to(device)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.learning_rate)
        self.optimizers = {"q": self.optimizer}

    def epsilon(self, step):
        c = self.cfg
        duration = c.epsilon_fraction * (c.total_timesteps - c.warmup)
        fraction = min(1., max(0., step / duration))
        return c.epsilon_start + fraction * (c.epsilon_end - c.epsilon_start)

    @torch.no_grad()
    def act(self, obs, *, greedy=False, step=0, rng=None):
        if greedy:
            explore = np.zeros(len(obs), dtype=bool)
        else:
            explore = rng.random(len(obs)) < self.epsilon(step)
        actions = np.empty(len(obs), dtype=np.int64)
        if explore.any():
            actions[explore] = rng.integers(self.actions, size=explore.sum())
        if (~explore).any():
            q = self.online(torch.as_tensor(obs[~explore], device=self.device))
            actions[~explore] = weighted(q, self.cfg.w_e,
                                         self.cfg.intrinsic_weight).argmax(-1).cpu().numpy()
        return actions, None

    @torch.no_grad()
    def sync(self):
        update_target(self.target, self.online)

    def optimize(self, batch, bonus):
        c = self.cfg
        with torch.no_grad():
            targets = bellman_targets(self.target(batch.next_obs), batch.reward, bonus,
                                      batch.mask_e, batch.mask_i, c.gamma_e, c.gamma_i,
                                      c.w_e, c.intrinsic_weight)
        q = self.online(batch.obs)
        loss, head_losses = head_loss(q, targets, batch.action)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite DQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), float("inf"), error_if_nonfinite=True)
        self.optimizer.step()
        return {"loss": loss.item(), **head_diagnostics(q, targets, head_losses)}, 1
