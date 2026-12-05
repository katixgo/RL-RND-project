"""Tests for room_chain.py (RoomChain-v0, stage 2). Run with: uv run pytest -q -s tests/test_room_chain.py

-s shows the printed numbers: shortest path per room, the maximum N, and the room-distinctness
matrices as RND sees them.

They cover the layout, the tile layouts and their limits, one-way doors, the episode limit,
the scripted shortest path, the current-room view (a function of position, direction and the
current room's doors; switching at the door) and that rooms differ after RND's normalisation.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np
import pytest
import torch
from minigrid.core.actions import Actions
from minigrid.core.constants import COLORS

from minigrid_env import MiniGridConfig, describe, make_config, make_env, room_map
from rnd import ObsNormalizer, RunningMeanStd
from room_chain import (
    DEFAULTS,
    ROOMCHAIN_ID,
    TILE_GRAY,
    TILE_PIXELS,
    OneWayDoor,
    RoomChainEnv,
    Tile,
    all_tile_layouts,
    door_pos,
    door_row,
    goal_pos,
    max_rooms,
    room_left,
    room_of,
    start_pos,
    tile_cells,
    tile_layouts,
)
from test_minigrid_env import DOORKEY, gray, shortest_actions

F = Actions.forward
AGENT_GRAY = gray(COLORS["red"])  # 76
CELL_PIXELS = TILE_PIXELS**2  # 144 pixels per cell in the 84 x 84 view
DISTINCT_PIXELS = 4 * CELL_PIXELS  # two rooms must differ in at least 4 cells' worth of pixels


def config(**overrides) -> MiniGridConfig:
    return make_config(ROOMCHAIN_ID, sticky_prob=0.0, **overrides)


def fresh_env(num_rooms: int = 3) -> RoomChainEnv:
    env = RoomChainEnv(num_rooms=num_rooms)
    env.reset(seed=0)
    return env


def gray_view(env: RoomChainEnv) -> np.ndarray:
    """The frame the agent sees (same pipeline as PixelObs; the resize to 84 x 84 changes nothing)."""
    return cv2.cvtColor(env.room_view(), cv2.COLOR_RGB2GRAY)


def place(env: RoomChainEnv, room: int, x: int, y: int, direction: int, exit_open: bool = False):
    """Put the agent on local cell (x, y) of `room`. The entry door is open (it always is once the
    agent is inside); the exit door is set to `exit_open` (always open if the agent stands on it)."""
    env.agent_pos = (room_left(room) + x, y)
    env.agent_dir = direction
    entry, exit_ = env.room_doors(room)
    if entry is not None:
        entry.is_open = True
    if exit_ is not None:
        exit_.is_open = exit_open or x == 6


def scripted_path(num_rooms: int) -> list[int]:
    """Hand-written shortest path. In every room the agent starts on x = 1 of the entry row facing
    right. Room with a door: turn towards the exit row, 2 steps, turn back, 4 steps to x = 5, open
    the door, step onto it and into the next room (11 actions; a door must be entered from the
    side, so two turns). Last room: 4 steps to x = 5, turn, 2 steps onto the goal (7 actions; the
    goal can be entered from any side, so one turn)."""
    path = []
    for room in range(1, num_rooms + 1):
        up = door_row(room) < door_row(room - 1)
        turn, back = (Actions.left, Actions.right) if up else (Actions.right, Actions.left)
        if room < num_rooms:
            path += [turn, F, F, back, F, F, F, F, Actions.toggle, F, F]
        else:
            path += [F, F, F, F, turn, F, F]
    return [int(a) for a in path]


def agent_column(frame: np.ndarray) -> int:
    """Column (0..6) of the cell in the view where the agent is drawn (most pixels of its gray)."""
    return int(np.argmax((frame == AGENT_GRAY).reshape(84, 7, TILE_PIXELS).sum(axis=(0, 2))))


def johnson_bound(cells: int, tiles: int, t: int) -> int:
    """Upper bound on how many sets of `tiles` cells can be chosen so that no t cells lie in two
    sets (Johnson bound). Sharing at most s cells means t = s + 1."""
    bound = 1
    for i in reversed(range(t)):
        bound = (cells - i) * bound // (tiles - i)
    return bound


# ---------------------------------------------------------------- layout
@pytest.mark.parametrize("n", [1, 2, 6])
def test_layout(n):
    env = fresh_env(n)
    grid = env.grid
    assert (env.width, env.height) == (6 * n + 1, 7)
    assert tuple(env.agent_pos) == start_pos() == (1, 4) and env.agent_dir == 0
    assert grid.get(*goal_pos(n)).type == "goal"
    for k in range(n + 1):  # outer and shared walls: wall everywhere except the door
        for y in range(7):
            obj = grid.get(6 * k, y)
            if 0 < k < n and (6 * k, y) == door_pos(k):
                assert isinstance(obj, OneWayDoor) and not obj.is_open and not obj.is_locked
            else:
                assert obj.type == "wall"
    assert [door_row(k) for k in range(1, n)] == [2 if k % 2 else 4 for k in range(1, n)]
    rooms = room_map(grid)
    for x in range(env.width):
        for y in range(env.height):
            if rooms[x, y]:
                assert rooms[x, y] == room_of(x)  # door cells belong to the room on their left


def test_defaults_and_config():
    cfg = make_config(ROOMCHAIN_ID)
    assert {k: getattr(cfg, k) for k in DEFAULTS} == DEFAULTS
    assert "num_rooms=6" in describe(cfg)
    assert "num_rooms" not in describe(make_config(DOORKEY))  # other envs list no room settings
    with pytest.raises(ValueError):
        make_config(DOORKEY, num_rooms=3)
    with pytest.raises(ValueError):
        make_env(DOORKEY, MiniGridConfig(num_rooms=3))
    env = make_env(ROOMCHAIN_ID, cfg).unwrapped
    assert env.num_rooms == 6 and env.max_steps == 6 * 40


# ---------------------------------------------------------------- tiles
@pytest.mark.parametrize("tiles, max_shared", [(6, 2), (4, 1), (6, 0), (5, 2)])
def test_tile_layouts_respect_parameters(tiles, max_shared):
    allowed = set(tile_cells())
    assert len(allowed) == 21
    assert {(1, 4), (5, 2), (5, 4), (1, 2)}.isdisjoint(allowed)  # start, goal and door-front cells
    layouts = all_tile_layouts(tiles, max_shared)
    for cells in layouts:
        assert len(set(cells)) == tiles and set(cells) <= allowed
    for a, b in combinations(layouts, 2):
        assert len(set(a) & set(b)) <= max_shared
    assert len(layouts) == max_rooms(tiles, max_shared) <= johnson_bound(21, tiles, max_shared + 1)
    print(f"\n{tiles} tiles per room, at most {max_shared} shared: N <= {len(layouts)} "
          f"(Johnson bound {johnson_bound(21, tiles, max_shared + 1)})")


def test_too_many_rooms_or_bad_tile_parameters_are_refused():
    limit = max_rooms()
    assert len(tile_layouts(limit, 6, 2)) == limit
    with pytest.raises(ValueError, match=f"at most {limit} rooms"):
        RoomChainEnv(num_rooms=limit + 1)
    with pytest.raises(ValueError):
        tile_layouts(3, 2, 2)  # max_shared must be below the number of tiles
    with pytest.raises(ValueError):
        tile_layouts(3, 22, 2)  # only 21 cells allowed


def test_tiles_in_the_grid_match_the_layouts():
    env = fresh_env(6)
    for room, cells in enumerate(env.tile_layouts, start=1):
        found = {(x - room_left(room), y) for x in range(room_left(room) + 1, room_left(room) + 6)
                 for y in range(1, 6) if isinstance(env.grid.get(x, y), Tile)}
        assert found == set(cells)


def test_gray_levels_of_the_view():
    env = fresh_env(2)
    place(env, 2, 3, 3, 0)
    values = set(np.unique(gray_view(env)).tolist())
    # Doors are drawn with thin lines, which blend with black at 12 px per cell, so the door's
    # own gray is only checked to differ from the others.
    assert {0, 100, AGENT_GRAY, TILE_GRAY, gray(COLORS["green"])} <= values  # floor, walls, agent, tiles, goal
    levels = [0, 100, AGENT_GRAY, TILE_GRAY, gray(COLORS["green"]), gray(COLORS["yellow"])]
    assert len(set(levels)) == len(levels)  # all different (door: yellow)
    assert TILE_GRAY == gray((TILE_GRAY,) * 3) == 180


# ---------------------------------------------------------------- dynamics
def test_observation_is_the_room_view():
    env = make_env(ROOMCHAIN_ID, config(num_rooms=3))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4, 84, 84) and np.array_equal(obs[3], gray_view(env.unwrapped))
    for a in scripted_path(3)[:12]:
        obs, *_ = env.step(a)
        assert np.array_equal(obs[3], gray_view(env.unwrapped))


def test_doors_are_one_way():
    env = make_env(ROOMCHAIN_ID, config(num_rooms=2))
    env.reset(seed=0)
    base = env.unwrapped
    for a in scripted_path(2)[:8]:  # to the cell in front of the door
        env.step(a)
    door = base.grid.get(*door_pos(1))
    assert tuple(int(v) for v in base.front_pos) == door_pos(1) and not door.is_open
    env.step(F)
    assert tuple(base.agent_pos) != door_pos(1)  # closed: can't walk through
    env.step(Actions.toggle)
    assert door.is_open
    env.step(Actions.toggle)
    assert door.is_open  # a second toggle doesn't close it
    env.step(F)
    assert tuple(int(v) for v in base.agent_pos) == door_pos(1)


def test_truncation_at_steps_per_room_times_rooms():
    env = make_env(ROOMCHAIN_ID, config(num_rooms=2, steps_per_room=5))
    env.reset(seed=0)
    for t in range(1, 11):
        _, reward, terminated, truncated, info = env.step(Actions.left)
        assert reward == 0.0 and not terminated
        assert truncated == (t == 10)
    assert info["episode"]["l"] == 10 and info["episode"]["success"] == 0


@pytest.mark.parametrize("num_rooms, per_room", [(1, [7]), (3, [11, 11, 7])])
def test_scripted_shortest_path_solves_the_chain(num_rooms, per_room):
    env = make_env(ROOMCHAIN_ID, config(num_rooms=num_rooms))
    env.reset(seed=0)
    base = env.unwrapped
    path = scripted_path(num_rooms)
    rooms_before = []
    for i, action in enumerate(path):
        rooms_before.append(base.current_room())  # the room the action is taken in
        _, reward, terminated, truncated, info = env.step(action)
        assert terminated == (i == len(path) - 1) and not truncated
    assert reward == 1.0
    assert info["episode"]["success"] == 1 and info["episode"]["furthest_room"] == num_rooms
    counts = Counter(rooms_before)
    lengths = [counts[room] for room in range(1, num_rooms + 1)]
    print(f"\nN={num_rooms}: shortest path {len(path)} actions, per room {lengths}")
    assert lengths == per_room
    assert len(shortest_actions(fresh_env(num_rooms))) == len(path)  # breadth-first search: none shorter


# ---------------------------------------------------------------- the current-room view
def door_states(env: RoomChainEnv) -> list[bool]:
    return [env.grid.get(*door_pos(k)).is_open for k in range(1, env.num_rooms)]


def test_view_depends_only_on_position_direction_and_room_doors():
    """Every frame along the scripted path through all rooms equals the frame of a fresh env (no
    history) with the same position, direction and current-room doors, and with every other door
    in the OPPOSITE state."""
    n = 3
    env = make_env(ROOMCHAIN_ID, config(num_rooms=n))
    obs, _ = env.reset(seed=0)
    walked = env.unwrapped
    for action in [None] + scripted_path(n):
        if action is not None:
            obs, *_ = env.step(action)
        fresh = fresh_env(n)
        for k, is_open in enumerate(door_states(walked), start=1):
            fresh.grid.get(*door_pos(k)).is_open = not is_open
        fresh.agent_pos, fresh.agent_dir = tuple(walked.agent_pos), walked.agent_dir
        room = walked.current_room()
        for mine, theirs in zip(fresh.room_doors(room), walked.room_doors(room)):
            if mine is not None:
                mine.is_open = theirs.is_open
        assert np.array_equal(obs[3], gray_view(fresh))


def test_view_ignores_doors_of_other_rooms_everywhere():
    """For every walkable cell, direction and state of the current room's doors: the frame is the
    same whether all other doors are open or closed."""
    n = 3
    envs = [fresh_env(n), fresh_env(n)]
    for k in range(1, n):
        envs[0].grid.get(*door_pos(k)).is_open = True  # envs[1]: all closed
    for room in range(1, n + 1):
        cells = [(x, y) for x in range(1, 6) for y in range(1, 6)]
        if room < n:
            cells.append((6, door_row(room)))  # the exit door cell belongs to this room
        for x, y in cells:
            for direction in range(4):
                for entry_open in (False, True):
                    for exit_open in (False, True):
                        frames = []
                        for env in envs:
                            env.agent_pos, env.agent_dir = (room_left(room) + x, y), direction
                            entry, exit_ = env.room_doors(room)
                            if entry is not None:
                                entry.is_open = entry_open
                            if exit_ is not None:
                                exit_.is_open = exit_open
                            frames.append(gray_view(env))
                        assert np.array_equal(*frames)
        for k in range(1, n):  # restore before the next room
            envs[0].grid.get(*door_pos(k)).is_open = True
            envs[1].grid.get(*door_pos(k)).is_open = False


def test_view_switches_rooms_at_the_door():
    env = fresh_env(3)
    for action in scripted_path(3)[:10]:  # room 1, ending on the door to room 2
        env.step(action)
    assert tuple(int(v) for v in env.agent_pos) == door_pos(1) and env.current_room() == 1
    on_door = gray_view(env)
    assert agent_column(on_door) == 6  # still room 1's view: agent on its right wall
    env.step(F)
    assert env.current_room() == 2
    inside = gray_view(env)
    assert agent_column(inside) == 1  # room 2's view, agent right behind its left wall
    place(env, 1, 6, door_row(1), 0)  # back on the door cell: room 1's view again
    assert np.array_equal(gray_view(env), on_door)


# ---------------------------------------------------------------- rooms as RND sees them
WARMUP_STEPS = 16_384  # training's warm-up has 50 * 128 * 32 = 204,800 random steps; fewer here, same idea
ROOM_SAMPLES = 2_048


def update_rms(rms: RunningMeanStd, frames: list[np.ndarray]):
    rms.update(np.stack(frames)[:, None].astype(np.float64))  # (n, 1, 84, 84), as in ppo_rnd.py


@lru_cache(maxsize=None)
def warmup_stats(n: int) -> RunningMeanStd:
    """Early training: as ppo_rnd.py's observation-normalisation phase, random actions with the
    default sticky actions. In practice room 1 only (sometimes room 2)."""
    env = make_env(ROOMCHAIN_ID, make_config(ROOMCHAIN_ID, num_rooms=n), seed=1)
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    rms, frames = RunningMeanStd(shape=(1, 1, 84, 84)), []
    for _ in range(WARMUP_STEPS):
        obs, _, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        frames.append(obs[3])
        if terminated or truncated:
            env.reset()
        if len(frames) == 1024:
            update_rms(rms, frames)
            frames = []
    return rms


@lru_cache(maxsize=None)
def room_stats(n: int, frontier: bool) -> RunningMeanStd:
    """Frames at random poses. frontier: room k with probability ~ 0.5 ** (k - 1) (the agent is
    pushing into new rooms); otherwise every room equally often (late training)."""
    rng = np.random.default_rng(2)
    weights = 0.5 ** np.arange(n) if frontier else np.ones(n)
    env = fresh_env(n)
    rms, frames = RunningMeanStd(shape=(1, 1, 84, 84)), []
    for _ in range(ROOM_SAMPLES):
        room = int(rng.choice(n, p=weights / weights.sum())) + 1
        cells = [(x, y) for x in range(1, 6) for y in range(1, 6)]
        if room < n:
            cells.append((6, door_row(room)))
        x, y = cells[rng.integers(len(cells))]
        place(env, room, x, y, int(rng.integers(4)), exit_open=bool(rng.random() < 0.5))
        frames.append(gray_view(env))
        if len(frames) == 512:
            update_rms(rms, frames)
            frames = []
    return rms


STATS = {
    "warmup": warmup_stats,
    "frontier": lambda n: room_stats(n, True),
    "uniform": lambda n: room_stats(n, False),
}


def rnd_input(rms: RunningMeanStd, frames: np.ndarray) -> np.ndarray:
    """What RND's networks get: rnd.ObsNormalizer ((x - mean) / std, clipped to +-5). (k, 84, 84)."""
    return ObsNormalizer(rms, torch.device("cpu"))(torch.from_numpy(frames)).numpy()[:, 0]


def differing_pixels(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pixels whose normalised values differ by at least 1 (one standard deviation), per frame."""
    return (np.abs(a - b) >= 1.0).sum(axis=(-2, -1))


@pytest.mark.parametrize("stats", list(STATS))
def test_rooms_differ_as_rnd_sees_them(stats):
    """For every pair of rooms, at the same agent pose and the same door states: the normalised,
    clipped frames differ in at least 4 cells' worth of pixels (at the worst pose), and by at least
    twice as much as moving the agent one cell within a room."""
    n = 6
    rms = STATS[stats](n)
    env = fresh_env(n)
    poses = [(x, y, d) for x in range(1, 6) for y in range(1, 6) for d in range(4)]
    index = {p: i for i, p in enumerate(poses)}
    moves = [(index[(x, y, d)], index[(x + dx, y + dy, d)])
             for (x, y, d) in poses for dx, dy in ((1, 0), (0, 1)) if (x + dx, y + dy, d) in index]
    for exit_open in (False, True):  # room N has no exit door
        views = {}
        for room in range(1, n + 1):
            frames = []
            for x, y, d in poses:
                place(env, room, x, y, d, exit_open)
                frames.append(gray_view(env))
            views[room] = rnd_input(rms, np.stack(frames))
        pair = np.zeros((n, n), dtype=int)
        for a, b in combinations(range(1, n + 1), 2):
            pair[a - 1, b - 1] = pair[b - 1, a - 1] = differing_pixels(views[a], views[b]).min()
        move = max(differing_pixels(views[r][[i for i, _ in moves]], views[r][[j for _, j in moves]]).max()
                   for r in views)
        closest = pair[np.triu_indices(n, 1)].min()
        print(f"\n[{stats}, exit doors {'open' if exit_open else 'closed'}] fewest differing pixels per "
              f"room pair (worst pose; 1 cell = {CELL_PIXELS} px):\n{pair}\n"
              f"closest pair {closest} px, largest one-cell agent move {move} px")
        assert closest >= DISTINCT_PIXELS
        assert closest >= 2 * move


def test_brightness_only_difference_vanishes_for_rnd():
    """Control: room N with its tiles in another gray (120 instead of 180) differs clearly in raw
    grayscale, but RND, normalised with early statistics (room N never seen), sees almost nothing:
    both versions saturate at +5. This is why rooms differ in tile POSITIONS."""
    n = 6
    env = fresh_env(n)
    place(env, n, 3, 3, 0)
    frame = gray_view(env)
    darker = np.where(frame == TILE_GRAY, 120, frame).astype(np.uint8)
    raw = int((frame != darker).sum())
    seen = int(differing_pixels(*rnd_input(warmup_stats(n), np.stack([frame, darker]))))
    print(f"\nbrightness-only change: raw {raw} px differ, after normalisation {seen} px")
    assert raw >= DISTINCT_PIXELS
    assert seen < DISTINCT_PIXELS
