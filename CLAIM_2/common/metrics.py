from collections import defaultdict
from math import isfinite


def coverage_auc(events, horizon):
    """Right-continuous step curve: C(t) applies on [t, next event)."""
    if horizon <= 0:
        raise ValueError("Coverage horizon must be positive")
    previous = value = area = 0
    for step, count in events:
        if step > horizon:
            break
        area += (step - previous) * value
        value, previous = count, step
    return (area + (horizon - previous) * value) / horizon


class Coverage:
    def __init__(self, initial_rooms):
        self.rooms = {r for r in initial_rooms if r is not None}
        self.events = [(0, len(self.rooms))]
        self.first_new_room = None

    def observe(self, step, *rooms):
        new = {r for r in rooms if r is not None} - self.rooms
        if not new:
            return False
        self.rooms.update(new)
        if self.first_new_room is None and step > 0:
            self.first_new_room = step
        if self.events[-1][0] == step:
            self.events[-1] = (step, len(self.rooms))
        else:
            self.events.append((step, len(self.rooms)))
        return True


class TrainingMetrics:
    def __init__(self, initial_rooms, streams):
        self.coverage = Coverage(initial_rooms)
        self.returns, self.lengths = [0.] * streams, [0] * streams
        self.stream_transitions = [0] * streams
        self.episodes = 0
        self.episode_sum, self.episode_max = 0., None
        self.first_positive = None
        self.first_positive_warmup = None
        self.frames = 0

    def observe(self, step, t, warmup):
        self.frames += t.frames
        self.stream_transitions[t.stream] += 1
        self.coverage.observe(step, t.room, t.reset_room)
        if t.raw_reward > 0 and self.first_positive is None:
            self.first_positive, self.first_positive_warmup = step, warmup
        self.returns[t.stream] += t.raw_reward
        self.lengths[t.stream] += 1
        if not (t.terminated or t.truncated):
            return None
        score, length = self.returns[t.stream], self.lengths[t.stream]
        self.returns[t.stream], self.lengths[t.stream] = 0., 0
        self.episodes += 1
        self.episode_sum += score
        self.episode_max = score if self.episode_max is None else max(score, self.episode_max)
        return dict(step=step, stream=t.stream, raw_return=score, length=length,
                    terminated=t.terminated, truncated=t.truncated)

    def summary(self):
        return dict(unique_rooms=len(self.coverage.rooms), emulator_frames=self.frames,
                    stream_transitions=self.stream_transitions,
                    episodes=self.episodes, max_return=self.episode_max,
                    mean_return=self.episode_sum / self.episodes if self.episodes else None,
                    first_positive_reward=self.first_positive,
                    first_positive_reward_warmup=self.first_positive_warmup,
                    first_new_room=self.coverage.first_new_room)

    def state_dict(self):
        return vars(self) | {"coverage": vars(self.coverage)}

    def load_state_dict(self, state):
        coverage = self.coverage
        vars(self).update(state)
        self.coverage = coverage
        vars(coverage).update(state["coverage"])
        self.returns = [0.] * len(self.returns)
        self.lengths = [0] * len(self.lengths)


class Diagnostics:
    """Bounded aggregation of interval diagnostics, not a last-minibatch snapshot."""
    def __init__(self):
        self.total, self.count = defaultdict(float), defaultdict(int)

    def add(self, values, weight=1):
        for key, value in values.items():
            if not isfinite(value):
                raise FloatingPointError(f"Non-finite diagnostic {key}: {value}")
            self.total[key] += value * weight
            self.count[key] += weight

    def flush(self):
        result = {key: value / self.count[key] for key, value in self.total.items()}
        self.total.clear()
        self.count.clear()
        return result
