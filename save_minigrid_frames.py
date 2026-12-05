"""Save sample frames to results/minigrid_frames/ as PNG.

    uv run python save_minigrid_frames.py

All files except *_full_map.png are exactly what the agent sees (the newest 84 x 84 grayscale
frame of the observation):
  doorkey_8x8.png                  DoorKey-8x8 after reset
  roomchain_n6_room<k>.png         RoomChain-v0 with N = 6, room k, agent where it enters the room
                                   (x = 1 on the entry row, facing right), exit door closed
  roomchain_n6_room3_exit_open.png room 3 after the agent opened its exit door, agent in front of it
  roomchain_n6_full_map.png        the whole chain at reset, for people (the agent never sees it)
"""

import os

import cv2
import numpy as np

from minigrid_env import make_config, make_env
from room_chain import ROOMCHAIN_ID, door_row, room_left

OUT = os.path.join("results", "minigrid_frames")
DOORKEY = "MiniGrid-DoorKey-8x8-v0"
N = 6


def save(name, frame):
    path = os.path.join(OUT, name)
    cv2.imwrite(path, frame)
    print(f"saved {path} ({frame.shape[1]} x {frame.shape[0]})")


def agent_view(env) -> np.ndarray:
    """Same pipeline as PixelObs for RoomChain (the resize to 84 x 84 would change nothing)."""
    return cv2.cvtColor(env.get_frame(highlight=False), cv2.COLOR_RGB2GRAY)


def main():
    os.makedirs(OUT, exist_ok=True)

    env = make_env(DOORKEY, make_config(DOORKEY))
    obs, _ = env.reset(seed=0)
    save("doorkey_8x8.png", obs[3])

    env = make_env(ROOMCHAIN_ID, make_config(ROOMCHAIN_ID, num_rooms=N))
    obs, _ = env.reset(seed=0)
    base = env.unwrapped
    save(f"roomchain_n{N}_full_map.png", cv2.cvtColor(base.full_map(), cv2.COLOR_RGB2GRAY))
    assert (obs[3] == agent_view(base)).all()  # the observation is the room view

    # The view depends only on position, direction and the current room's doors, so placing the
    # agent gives the same frame as walking there.
    for room in range(1, N + 1):
        base.agent_pos, base.agent_dir = (room_left(room) + 1, door_row(room - 1)), 0
        entry, exit_ = base.room_doors(room)
        if entry is not None:
            entry.is_open = True  # always open once the agent is inside
        if exit_ is not None:
            exit_.is_open = False
        save(f"roomchain_n{N}_room{room}.png", agent_view(base))

    room = 3
    base.agent_pos, base.agent_dir = (room_left(room) + 5, door_row(room)), 0
    base.room_doors(room)[1].is_open = True
    save(f"roomchain_n{N}_room{room}_exit_open.png", agent_view(base))


if __name__ == "__main__":
    main()
