import torch
from torch import nn
from torch.nn import functional as F


def encoder():
    return nn.Sequential(
        nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
        nn.Conv2d(64, 64, 3), nn.ReLU(),
        nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(),
    )


def orthogonal(layer, gain=2 ** .5):
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return layer


def kaiming(layer):
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(layer.weight)
        nn.init.zeros_(layer.bias)


class QNetwork(nn.Module):
    def __init__(self, actions, rnd, *, sac=False):
        super().__init__()
        self.encoder = encoder()
        self.ext = nn.Linear(512, actions)
        if sac:
            self.encoder.apply(kaiming)
            kaiming(self.ext)
        # Optional head must not shift initialization of another actor/critic.
        with torch.random.fork_rng(devices=[]):
            self.intr = nn.Linear(512, actions) if rnd else None
            if self.intr is not None:
                # Advance a local draw independently of the following twin.
                if sac:
                    kaiming(self.intr)

    def forward(self, obs):
        x = self.encoder(obs.float() / 255.)
        return self.ext(x), self.intr(x) if self.intr is not None else None


def weighted(heads, w_e, w_i):
    e, i = heads
    return w_e * e if i is None else w_e * e + w_i * i


def validate_target_vectors(q, reward_e, reward_i, mask_e, mask_i):
    e, i = q
    if e.ndim != 2 or (i is not None and i.shape != e.shape):
        raise ValueError("Q heads must have the same [batch, action] shape")
    vectors = {"reward_e": reward_e, "mask_e": mask_e}
    if i is not None:
        vectors.update(reward_i=reward_i, mask_i=mask_i)
    for name, value in vectors.items():
        if value is None or value.shape != e.shape[:1]:
            raise ValueError(f"{name} must have shape [batch]")


def head_loss(q, targets, actions):
    if actions.shape != q[0].shape[:1]:
        raise ValueError("Replay actions must have shape [batch]")
    losses = {}
    for label, head, target in zip(("e", "i"), q, targets, strict=True):
        if head is not None:
            sampled = head.gather(1, actions[:, None]).squeeze(1)
            if target is None or target.shape != sampled.shape:
                raise ValueError(f"Bellman target {label} must match the sampled action values")
            losses[label] = F.mse_loss(sampled, target)
    return sum(losses.values()), losses


def head_diagnostics(q, targets, losses):
    return {f"{key}/{label}": tensor.detach().abs().mean().item()
            for label, value, target in zip(("e", "i"), q, targets, strict=True)
            if value is not None for key, tensor in
            (("value", value), ("target", target), ("critic_loss", losses[label]))}


@torch.no_grad()
def update_target(target, online, tau=1.):
    for to, source in zip(target.parameters(), online.parameters(), strict=True):
        to.lerp_(source, tau)
