"""The networks, pinned layer by layer, for every flag that changes them.

With all flags off the networks must be those of the reference script; --original-actor-head
and --rnd-leaky-slope 0.2 must give the original code's actor head and leaky-ReLU slope. Also
checks --original-code (the report configuration), which turns the flags on together.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from ppo_rnd import ORIGINAL_CODE_SETTINGS, Agent, Args, resolve_flags
from rnd import RNDModel

N_ACTIONS = 18
SQRT2 = float(np.sqrt(2))


def make_agent(**kwargs) -> Agent:
    torch.manual_seed(0)
    envs = SimpleNamespace(single_action_space=SimpleNamespace(n=N_ACTIONS))
    return Agent(envs, **kwargs)


def init_scale(layer) -> float:
    """Scale of an orthogonal initialization: the weight matrix (rows = outputs) times its
    transpose is scale^2 times the identity, on the smaller of its two sides."""
    w = layer.weight.detach().flatten(1).double()
    gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    scale2 = gram.diagonal().mean()
    torch.testing.assert_close(gram / scale2, torch.eye(len(gram), dtype=torch.double), atol=1e-4, rtol=0)
    assert not layer.bias.any()  # all biases start at 0
    return float(scale2.sqrt())


def conv_spec(conv):
    return conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride


def linear_spec(linear):
    return linear.in_features, linear.out_features


def check_layers(sequential, expected):
    """expected: one entry per layer: ("conv", spec, scale), ("linear", spec, scale), or a module class."""
    assert len(sequential) == len(expected)
    for layer, want in zip(sequential, expected):
        if isinstance(want, tuple):
            kind, spec, scale = want
            assert isinstance(layer, nn.Conv2d if kind == "conv" else nn.Linear)
            assert (conv_spec(layer) if kind == "conv" else linear_spec(layer)) == spec
            assert init_scale(layer) == pytest.approx(scale, rel=1e-4)
        else:
            assert type(layer) is want


def trunk(in_channels):
    """The three convolutions shared by the policy and the RND networks (activation not included)."""
    return [("conv", (in_channels, 32, (8, 8), (4, 4)), SQRT2),
            ("conv", (32, 64, (4, 4), (2, 2)), SQRT2),
            ("conv", (64, 64, (3, 3), (1, 1)), SQRT2)]


# ---------------------------------------------------------------- policy network
@pytest.mark.parametrize("original_head", [False, True])
def test_policy_trunk_and_critic_are_the_same_for_both_heads(original_head):
    agent = make_agent(original_actor_head=original_head)
    c1, c2, c3 = trunk(4)
    check_layers(agent.network, [c1, nn.ReLU, c2, nn.ReLU, c3, nn.ReLU, nn.Flatten,
                                 ("linear", (64 * 7 * 7, 256), SQRT2), nn.ReLU,
                                 ("linear", (256, 448), SQRT2), nn.ReLU])
    check_layers(agent.extra_layer, [("linear", (448, 448), 0.1), nn.ReLU])
    for critic in (agent.critic_ext, agent.critic_int):
        assert linear_spec(critic) == (448, 1) and init_scale(critic) == pytest.approx(0.01, rel=1e-4)

    x = torch.randint(0, 256, (3, 4, 84, 84), dtype=torch.uint8)
    hidden = agent.network(x / 255.0)
    value_ext, value_int = agent.get_value(x)
    features = hidden + agent.extra_layer(hidden)  # the critic's skip connection
    torch.testing.assert_close(value_ext, agent.critic_ext(features))
    torch.testing.assert_close(value_int, agent.critic_int(features))


def test_default_actor_head_is_the_reference_head():
    agent = make_agent()
    assert not hasattr(agent, "actor_extra")
    check_layers(agent.actor, [("linear", (448, 448), 0.01), nn.ReLU, ("linear", (448, N_ACTIONS), 0.01)])
    hidden = torch.randn(5, 448)
    torch.testing.assert_close(agent.actor_logits(hidden), agent.actor(hidden))  # no skip connection


def test_original_actor_head_has_skip_connection_and_original_scales():
    agent = make_agent(original_actor_head=True)
    check_layers(agent.actor_extra, [("linear", (448, 448), 0.1), nn.ReLU])
    assert linear_spec(agent.actor) == (448, N_ACTIONS) and init_scale(agent.actor) == pytest.approx(0.01, rel=1e-4)
    hidden = torch.randn(5, 448)
    torch.testing.assert_close(agent.actor_logits(hidden), agent.actor(hidden + agent.actor_extra(hidden)))


@pytest.mark.parametrize("original_head", [False, True])
def test_action_logits_come_from_the_selected_head(original_head):
    agent = make_agent(original_actor_head=original_head)
    x = torch.randint(0, 256, (3, 4, 84, 84), dtype=torch.uint8)
    actions = torch.tensor([0, 5, 17])
    _, logprob, entropy, _, _ = agent.get_action_and_value(x, actions)
    dist = torch.distributions.Categorical(logits=agent.actor_logits(agent.network(x / 255.0)))
    torch.testing.assert_close(logprob, dist.log_prob(actions))
    torch.testing.assert_close(entropy, dist.entropy())


def test_default_agent_draws_the_same_initial_weights_as_before_the_flag():
    """The default path must create its layers in the reference's order, so a fixed seed gives
    the same initial weights as the reference layout built by hand here."""
    from rnd import layer_init

    agent = make_agent()
    torch.manual_seed(0)
    reference = nn.ModuleDict({
        "network": nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(), nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, 448)), nn.ReLU()),
        "extra_layer": nn.Sequential(layer_init(nn.Linear(448, 448), std=0.1), nn.ReLU()),
        "actor": nn.Sequential(layer_init(nn.Linear(448, 448), std=0.01), nn.ReLU(),
                               layer_init(nn.Linear(448, N_ACTIONS), std=0.01)),
        "critic_ext": layer_init(nn.Linear(448, 1), std=0.01),
        "critic_int": layer_init(nn.Linear(448, 1), std=0.01),
    })
    ours, theirs = agent.state_dict(), reference.state_dict()
    assert list(ours) == list(theirs)  # same parameters in the same order (the optimizer's order)
    for key in ours:
        assert torch.equal(ours[key], theirs[key]), key


# ---------------------------------------------------------------- RND networks
@pytest.mark.parametrize("kwargs, slope", [({}, 0.01), ({"leaky_slope": 0.2}, 0.2)])
def test_rnd_networks(kwargs, slope):
    torch.manual_seed(0)
    model = RNDModel(4, N_ACTIONS, **kwargs)
    c1, c2, c3 = trunk(1)  # RND sees one frame, not the stack of four
    encoder = [c1, nn.LeakyReLU, c2, nn.LeakyReLU, c3, nn.LeakyReLU, nn.Flatten, ("linear", (64 * 7 * 7, 512), SQRT2)]
    check_layers(model.target, encoder)
    check_layers(model.predictor, encoder + [nn.ReLU, ("linear", (512, 512), SQRT2), nn.ReLU,
                                             ("linear", (512, 512), SQRT2)])
    leaky = [m for m in model.modules() if isinstance(m, nn.LeakyReLU)]
    assert len(leaky) == 6 and all(m.negative_slope == slope for m in leaky)
    assert not any(p.requires_grad for p in model.target.parameters())
    assert all(p.requires_grad for p in model.predictor.parameters())


def test_leaky_slope_does_not_change_the_initial_weights():
    torch.manual_seed(0)
    a = RNDModel(4, N_ACTIONS)
    torch.manual_seed(0)
    b = RNDModel(4, N_ACTIONS, leaky_slope=0.2)
    for (key, wa), wb in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(wa, wb), key
    x = -torch.ones(1, 1, 84, 84)
    assert not torch.equal(a.target(x), b.target(x))  # but the slope changes the output


# ---------------------------------------------------------------- flags
def test_all_new_flags_are_off_by_default():
    args = Args()
    resolve_flags(args)
    assert not args.rnd_score_reset_frame and not args.rnd_train_on_scored
    assert not args.original_actor_head and not args.original_code and not args.drop_int_value_loss
    assert args.rnd_leaky_slope == 0.01 == nn.LeakyReLU().negative_slope  # PyTorch's default
    assert args.debug_dump_dir is None


def test_original_code_turns_on_everything_that_follows_the_original():
    args = Args(original_code=True)
    resolve_flags(args)
    assert ORIGINAL_CODE_SETTINGS == {"rnd_score_reset_frame": True, "rnd_train_on_scored": True,
                                      "original_actor_head": True, "rnd_leaky_slope": 0.2}
    assert all(getattr(args, key) == value for key, value in ORIGINAL_CODE_SETTINGS.items())
    resolve_flags(Args(original_code=True, rnd_leaky_slope=0.2))  # giving the same value is fine
    with pytest.raises(SystemExit):
        resolve_flags(Args(original_code=True, rnd_leaky_slope=0.1))  # a contradicting value is not


def test_drop_int_value_loss_only_without_intrinsic_reward():
    resolve_flags(Args(drop_int_value_loss=True, int_coef=0.0))
    with pytest.raises(SystemExit):
        resolve_flags(Args(drop_int_value_loss=True))  # int_coef 1.0: the head is needed
