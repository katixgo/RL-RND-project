"""RoomChain-v0: N rooms in a row (stage 2 of the MiniGrid study). Registered with gymnasium on import.

Layout
  N rooms of 7x7 cells (walls included) in a straight line; neighbours share a wall, so the map
  is (6N + 1) x 7 cells. Between room i and i+1 there is one closed, unlocked door; door rows
  alternate between the 2nd and 4th interior row (y = 2 and y = 4), so every room needs two turns.
  Start: room 1, x = 1, on the row of the (non-existent) door before room 1, facing right.
  Goal: room N, x = 6N - 1, on the row of the (non-existent) door after room N.
  The shortest path is then 11 actions in every room with a door (a door must be entered from the
  side: two turns) and 7 in the last room (the goal can be entered from any side: one turn).
  Episode limit: steps_per_room * N agent steps.

Doors are one-way: toggling opens a closed door, but an open door can't be closed again.

Appearance (see the README for the reasoning)
  Every room has `room_tiles` walkable floor tiles of one fixed gray (TILE_GRAY); rooms differ
  only in WHERE their tiles are: any two rooms share at most `room_max_shared` tile cells.
  RND normalises each pixel and clips it at +-5, so for rarely seen rooms only the position of a
  pattern survives, not its brightness. Tiles don't block anything, so they don't change the
  difficulty. Tiles never lie on the four cells in front of a door position (this includes the
  start and goal cells).

Observation
  get_frame renders only the agent's current room (7 x 7 cells, 12 px each = 84 x 84 px, no
  resize). The current room depends only on the agent's x: the door cell between room i and
  i+1 belongs to room i. The frame is therefore a function of the agent's position, its
  direction and the open/closed state of the doors in the current room.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import gymnasium as gym
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Floor, Goal
from minigrid.minigrid_env import MiniGridEnv
from minigrid.utils.rendering import fill_coords, point_in_rect

ROOMCHAIN_ID = "RoomChain-v0"

ROOM_SIZE = 7  # cells per room side, walls included
ROOM_STRIDE = ROOM_SIZE - 1  # neighbouring rooms share a wall
TILE_PIXELS = 12  # 7 cells * 12 px = 84 px: the room view needs no resize
TILE_GRAY = 180  # floor 0, agent 76, walls 100, goal 150, door 226
UPPER_ROW, LOWER_ROW = 2, 4  # the 2nd and 4th interior rows

DEFAULTS = {
    "num_rooms": 6,
    "steps_per_room": 40,  # placeholder
    "room_tiles": 6,
    "room_max_shared": 2,
}


# ---------------------------------------------------------------- geometry (global cell coordinates)
def door_row(k: int) -> int:
    """Row of door k, the door after room k. Door 0 (before room 1) and door N (after room N) don't
    exist; their rows define the start and goal rows."""
    return LOWER_ROW if k % 2 == 0 else UPPER_ROW


def room_left(room: int) -> int:
    """x of the left wall of room `room` (1-based)."""
    return ROOM_STRIDE * (room - 1)


def room_of(x: int) -> int:
    """Room (1-based) of a walkable cell in column x; the door cell between room i and i+1 gives i."""
    return (x - 1) // ROOM_STRIDE + 1


def door_pos(k: int) -> tuple[int, int]:
    """Cell of the door between room k and k + 1."""
    return ROOM_STRIDE * k, door_row(k)


def start_pos() -> tuple[int, int]:
    return 1, door_row(0)


def goal_pos(num_rooms: int) -> tuple[int, int]:
    return room_left(num_rooms) + ROOM_SIZE - 2, door_row(num_rooms)


# ---------------------------------------------------------------- tile layouts (local room coordinates)
DOOR_FRONT_CELLS = {(1, UPPER_ROW), (1, LOWER_ROW), (ROOM_SIZE - 2, UPPER_ROW), (ROOM_SIZE - 2, LOWER_ROW)}


def tile_cells() -> list[tuple[int, int]]:
    """Interior cells (x, y in 1..5, inside a room) that may hold a tile, row by row: all 25 except
    the 4 cells in front of a door position (start and goal are among them). 21 cells."""
    inner = range(1, ROOM_SIZE - 1)
    return [(x, y) for y in inner for x in inner if (x, y) not in DOOR_FRONT_CELLS]


@lru_cache(maxsize=None)
def all_tile_layouts(tiles: int, max_shared: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Every room's tile cells, for as many rooms as the two parameters allow.

    Deterministic greedy choice: the next room takes the set of `tiles` cells whose largest
    overlap with the rooms chosen so far is smallest, then whose summed overlap is smallest (the
    cells get used evenly), then the first in reading order. It stops when every remaining set
    shares more than `max_shared` cells with some chosen room. So the first rooms overlap as
    little as possible, and the first k rooms are the same whatever N is.
    """
    cells = tile_cells()
    if not 0 <= max_shared < tiles <= len(cells):
        raise ValueError(
            f"need 0 <= room_max_shared < room_tiles <= {len(cells)}, got room_tiles={tiles}, "
            f"room_max_shared={max_shared}"
        )
    candidates = np.array(list(combinations(range(len(cells)), tiles)))  # every possible tile set
    member = np.zeros((len(candidates), len(cells)), dtype=np.int8)  # member[c, j] = 1 if set c uses cell j
    np.put_along_axis(member, candidates, 1, axis=1)
    worst = np.zeros(len(candidates), dtype=np.int32)  # largest overlap with a chosen room
    total = np.zeros(len(candidates), dtype=np.int32)  # summed overlap with all chosen rooms
    layouts = []
    while (best := worst.min()) <= max_shared:
        pick = int(np.argmin(np.where(worst == best, total, np.iinfo(np.int32).max)))  # argmin: first of ties
        layouts.append(tuple(cells[j] for j in candidates[pick]))
        overlap = (member @ member[pick]).astype(np.int32)  # shared cells with the new room
        worst = np.maximum(worst, overlap)  # the new room itself gets `tiles` > max_shared: never again
        total += overlap
    return tuple(layouts)


def max_rooms(tiles: int = DEFAULTS["room_tiles"], max_shared: int = DEFAULTS["room_max_shared"]) -> int:
    """Largest N the tile parameters allow."""
    return len(all_tile_layouts(tiles, max_shared))


def tile_layouts(num_rooms: int, tiles: int, max_shared: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Tile cells of rooms 1..num_rooms (local coordinates)."""
    layouts = all_tile_layouts(tiles, max_shared)
    if num_rooms > len(layouts):
        raise ValueError(
            f"room_tiles={tiles} with room_max_shared={max_shared} allow at most {len(layouts)} rooms, "
            f"got num_rooms={num_rooms}"
        )
    return layouts[:num_rooms]


# ---------------------------------------------------------------- objects
class Tile(Floor):
    """Walkable floor tile in plain gray TILE_GRAY (not a MiniGrid colour: MiniGrid's Floor draws
    half its colour, and green / 2 would look like the agent)."""

    def __init__(self):
        super().__init__("grey")

    def render(self, img):
        fill_coords(img, point_in_rect(0.031, 1, 0.031, 1), (TILE_GRAY, TILE_GRAY, TILE_GRAY))  # as Floor

    def encode(self):
        # MiniGrid caches rendered tiles by encode(). A real grey Floor encodes state 0; state 1
        # keeps this tile's look apart from it in the cache.
        return OBJECT_TO_IDX["floor"], COLOR_TO_IDX["grey"], 1


class OneWayDoor(Door):
    """Unlocked door: toggling opens it when closed and does nothing when open. Looks like a MiniGrid door."""

    def __init__(self, color: str = "yellow"):
        super().__init__(color, is_open=False, is_locked=False)

    def toggle(self, env, pos):
        if self.is_open:
            return False
        self.is_open = True
        return True


# ---------------------------------------------------------------- env
class RoomChainEnv(MiniGridEnv):
    def __init__(
        self,
        num_rooms: int = DEFAULTS["num_rooms"],
        steps_per_room: int = DEFAULTS["steps_per_room"],
        room_tiles: int = DEFAULTS["room_tiles"],
        room_max_shared: int = DEFAULTS["room_max_shared"],
        **kwargs,
    ):
        if num_rooms < 1:
            raise ValueError(f"num_rooms must be at least 1, got {num_rooms}")
        if steps_per_room < 1:
            raise ValueError(f"steps_per_room must be at least 1, got {steps_per_room}")
        self.num_rooms = num_rooms
        self.tile_layouts = tile_layouts(num_rooms, room_tiles, room_max_shared)
        super().__init__(
            mission_space=MissionSpace(mission_func=self._gen_mission),
            width=ROOM_STRIDE * num_rooms + 1,
            height=ROOM_SIZE,
            max_steps=steps_per_room * num_rooms,
            # Only affects MiniGrid's own symbolic observation, which nothing here uses;
            # True skips its visibility computation at every step.
            see_through_walls=True,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "reach the goal in the last room"

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        for k in range(1, self.num_rooms):
            self.grid.vert_wall(ROOM_STRIDE * k, 0, height)
            self.grid.set(*door_pos(k), OneWayDoor())
        for room, cells in enumerate(self.tile_layouts, start=1):
            for x, y in cells:
                self.grid.set(room_left(room) + x, y, Tile())
        self.put_obj(Goal(), *goal_pos(self.num_rooms))
        self.agent_pos = start_pos()
        self.agent_dir = 0  # facing right
        self.mission = self._gen_mission()

    # ---- the current room
    def current_room(self) -> int:
        return room_of(int(self.agent_pos[0]))

    def room_doors(self, room: int) -> tuple[Door | None, Door | None]:
        """Entry door (left wall) and exit door (right wall) of a room; None where there is none."""
        entry = self.grid.get(*door_pos(room - 1)) if room > 1 else None
        exit_ = self.grid.get(*door_pos(room)) if room < self.num_rooms else None
        return entry, exit_

    def room_view(self, tile_size: int = TILE_PIXELS) -> np.ndarray:
        """RGB image of the agent's current room only, (7 * tile_size) x (7 * tile_size)."""
        left = room_left(self.current_room())
        room = self.grid.slice(left, 0, ROOM_SIZE, ROOM_SIZE)
        x, y = self.agent_pos
        return room.render(tile_size, (int(x) - left, int(y)), self.agent_dir)

    def get_frame(self, highlight: bool = True, tile_size: int = TILE_PIXELS, agent_pov: bool = False):
        """The current room (used by PixelObs and render()). highlight is ignored: no view cone is drawn."""
        if agent_pov:
            return super().get_frame(highlight, tile_size, agent_pov)
        return self.room_view(tile_size)

    def full_map(self, tile_size: int = TILE_PIXELS) -> np.ndarray:
        """RGB image of the whole chain, for people only (the agent never sees it)."""
        return self.grid.render(tile_size, self.agent_pos, self.agent_dir)


if ROOMCHAIN_ID not in gym.registry:
    gym.register(id=ROOMCHAIN_ID, entry_point="room_chain:RoomChainEnv")
