"""Tests for RoomChain's variations (door rewards, keys, detours) and for experiments.py."""

from collections import deque

import numpy as np
import pytest
import tyro
from minigrid.core.actions import Actions

import experiments
from minigrid_env import make_config, make_env, make_vector_env, room_numbers
from minigrid_logging import MiniGridLogger
from ppo_rnd import Args, check_env_flags
from room_chain import ROOMCHAIN_ID, RoomChainEnv, detour_door_pos
from test_minigrid_env import shortest_actions
from test_room_chain import scripted_path

F, TOGGLE = Actions.forward, Actions.toggle


def config(**overrides):
    return make_config(ROOMCHAIN_ID, sticky_prob=0.0, **overrides)


def play(actions, **overrides):
    """Rewards, last info and env after these actions from the start of an episode."""
    env = make_env(ROOMCHAIN_ID, config(**overrides))
    env.reset(seed=0)
    rewards = []
    for a in actions:
        _, reward, _, _, info = env.step(int(a))
        rewards.append(reward)
    return rewards, info, env


def reachable_cells(env) -> set:
    """Cells the agent can reach if every door is open."""
    base = env.unwrapped
    start = tuple(int(v) for v in base.agent_pos)
    seen, queue = {start}, deque([start])
    while queue:
        x, y = queue.popleft()
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            obj = base.grid.get(*n)
            if n not in seen and (obj is None or obj.type != "wall"):
                seen.add(n)
                queue.append(n)
    return seen


# ---------------------------------------------------------------- door rewards
@pytest.mark.parametrize("every, paid_doors", [(0, []), (1, [1, 2, 3]), (2, [2]), (3, [3])])
def test_door_rewards(every, paid_doors):
    path = scripted_path(4)
    toggles = [i for i, a in enumerate(path) if a == TOGGLE]  # the steps that open doors 1, 2, 3
    rewards, info, env = play(path, num_rooms=4, reward_every=every)
    expected = np.zeros(len(path))
    expected[[toggles[k - 1] for k in paid_doors]] = 0.5
    expected[-1] = 1.0
    assert np.allclose(rewards, expected)
    assert info["episode"]["r"] == pytest.approx(env.unwrapped.max_return())
    assert info["episode"]["success"] == 1


def test_door_pays_once_per_episode_and_again_in_the_next():
    to_door = scripted_path(2)[:9]  # ends with opening door 1
    rewards, _, env = play(to_door + [TOGGLE, F, TOGGLE], num_rooms=2, reward_every=1, subgoal_reward=0.25)
    assert sum(rewards) == pytest.approx(0.25)
    env.reset(seed=0)
    assert sum(env.step(a)[1] for a in to_door) == pytest.approx(0.25)


# ---------------------------------------------------------------- keys
@pytest.mark.parametrize("key_rewards, total", [(False, 2.0), (True, 3.0)])
def test_keys_open_the_doors_and_pay_once(key_rewards, total):
    cfg = dict(num_rooms=3, keys=True, reward_every=1, key_rewards=key_rewards)
    env = RoomChainEnv(**cfg)
    env.reset(seed=0)
    path = shortest_actions(env)
    assert path.count(Actions.pickup) == path.count(TOGGLE) == 2
    rewards, info, full = play(path, **cfg)
    assert sum(rewards) == pytest.approx(total) == full.unwrapped.max_return()
    i = path.index(Actions.pickup)  # drop the first key and pick it up again: no second reward
    again, *_ = play(path[: i + 1] + [Actions.drop, Actions.pickup], **cfg)
    assert sum(again) == pytest.approx(0.5 if key_rewards else 0.0)


def test_locked_door_stays_shut_without_its_key():
    _, _, env = play(scripted_path(2)[:10], num_rooms=2, keys=True)
    assert int(env.unwrapped.agent_pos[0]) == 5  # still in front of the door


# ---------------------------------------------------------------- detours
@pytest.mark.parametrize("detours, depth", [(1, 1), (2, 1), (4, 1), (4, 2), (4, 3)])
def test_detours_are_reachable_and_leave_the_chain_alone(detours, depth):
    cfg = dict(num_rooms=4, detours=detours, detour_depth=depth)
    env = make_env(ROOMCHAIN_ID, config(**cfg))
    env.reset(seed=0)
    base, rooms = env.unwrapped, room_numbers(env)
    assert reachable_cells(env) == {(int(x), int(y)) for x, y in np.argwhere(rooms > 0)}
    assert set(np.unique(rooms)) == set(range(4 + detours * depth + 1))
    assert base.max_steps == 160 and base.max_return() == 1.0  # both as without detours
    plain = RoomChainEnv(num_rooms=4)
    plain.reset(seed=0)
    for x in range(plain.width):
        for y in range(plain.height):
            if (x, y) not in [detour_door_pos(k, 1) for k in range(1, detours + 1)]:
                a, b = base.grid.get(x, y), plain.grid.get(x, y)
                assert (a and a.encode()) == (b and b.encode())
    _, info, _ = play(scripted_path(4), **cfg)  # the chain's path still works
    assert info["episode"]["success"] == 1 and info["episode"]["detour_steps"] == 0


def test_visiting_a_detour():
    """Into the detour below room 1 (door at x = 3 in the bottom wall; start (1, 4) facing right)."""
    path = [F, F, Actions.right, F, TOGGLE, F, F]
    rewards, _, env = play(path, num_rooms=3, detours=2, reward_every=1)
    base = env.unwrapped
    assert tuple(int(v) for v in base.agent_pos) == (3, 7) and sum(rewards) == 0  # its door pays nothing
    assert env._detour_steps == 1 and env._furthest_room == 1  # not progress along the chain
    assert base.room_view().shape == (84, 84, 3)
    views = []
    for y in (2, 8):  # the same place in room 1 and in the detour: they look different
        base.agent_pos = (3, y)
        views.append(base.room_view())
    assert (views[0] != views[1]).any(axis=-1).sum() >= 4 * 144  # at least 4 cells
    base.agent_pos = (3, 6)  # on the door: room 1's view, agent in the bottom wall
    frame = base.room_view()
    assert np.array_equal(frame[12:72, 12:24], views[0][12:72, 12:24])


def test_logger_counts_detours():
    class Writer(list):
        def add_scalar(self, tag, value, step):
            self.append((tag, float(value)))

    cfg = config(num_rooms=2, detours=1, steps_per_room=5)  # 10-step episodes
    envs = make_vector_env(ROOMCHAIN_ID, 1, 1, cfg, "sync")
    logger, writer = MiniGridLogger(ROOMCHAIN_ID, cfg), Writer()
    envs.reset(seed=1)
    for a in [F, F, Actions.right, F, TOGGLE, F, F, F, F, F]:  # steps 7-10 end in the detour room
        *_, infos = envs.step(np.array([int(a)]))
        logger.on_step(infos, np.ones(1), writer, 1)
    assert ("minigrid/episode_detour_share", 0.4) in writer
    assert ("minigrid/episode_furthest_room", 1.0) in writer
    assert logger.rooms_visited == {1, 3}  # the detour is room 3
    envs.close()


# ---------------------------------------------------------------- settings and experiments.py
@pytest.mark.parametrize("bad", [dict(reward_every=-1), dict(key_rewards=True), dict(detours=7),
                                 dict(detours=1, detour_depth=0), dict(num_rooms=20, detours=4)])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        RoomChainEnv(**bad)


def test_every_experiment_is_a_valid_command():
    jobs = experiments.make_jobs(list(experiments.SUITES), ["rnd", "ppo"], [1, 2])
    assert len(jobs) == len(set(jobs)) == len(experiments.CONFIGS) * 2 * 2
    for name, algo, seed in jobs:
        settings = experiments.CONFIGS[name]
        args = tyro.cli(Args, args=experiments.command(name, algo, seed, 4096)[1:])
        check_env_flags(args, True)
        assert args.original_code and args.int_coef == (0 if algo == "ppo" else 1)
        for field, value in settings.items():
            assert getattr(args, "mg_" + field) == value
    for name, settings in experiments.CONFIGS.items():
        make_env(ROOMCHAIN_ID, config(**settings)).reset(seed=0)


def test_configurations_with_one_name_are_the_same_environment():
    for _, levels in experiments.SUITES.values():
        assert len({experiments.config_name(s) for _, s in levels}) == len(levels)
        for _, s in levels:
            kept = experiments.CONFIGS[experiments.config_name(s)]
            envs = []
            for settings in (s, kept):
                env = RoomChainEnv(**settings)
                env.reset(seed=0)
                envs.append(env)
            assert np.array_equal(envs[0].grid.encode(), envs[1].grid.encode())
            assert envs[0].max_return() == envs[1].max_return()
