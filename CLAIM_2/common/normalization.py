import numpy as np


class Moments:
    """Parallel Welford merge, with float64 CPU accumulators."""
    def __init__(self, shape=()):
        self.count = 0
        self.mean = np.zeros(shape, np.float64)
        self.m2 = np.zeros(shape, np.float64)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != self.mean.ndim + 1 or x.shape[1:] != self.mean.shape:
            raise ValueError(f"Unexpected statistics shape: {x.shape}")
        if len(x) == 0:
            return
        if not np.isfinite(x).all():
            raise FloatingPointError("Non-finite running-statistics input")
        n = len(x)
        mean = x.mean(axis=0)
        delta = mean - self.mean
        total = self.count + n
        self.m2 += np.sum((x - mean) ** 2, axis=0) + delta**2 * (n * self.count / total)
        self.mean += delta * (n / total)
        self.count = total

    @property
    def variance(self):
        return self.m2 / self.count if self.count else np.ones_like(self.mean)

    def state_dict(self):
        return {"count": self.count, "mean": np.array(self.mean), "m2": np.array(self.m2)}

    def load_state_dict(self, state):
        self.count = int(state["count"])
        self.mean[...] = state["mean"]
        self.m2[...] = state["m2"]


class IntrinsicScale:
    def __init__(self, streams, gamma, floor):
        self.traces = np.zeros(streams, np.float64)
        self.moments = Moments()
        self.gamma, self.floor = gamma, floor

    @property
    def scale(self):
        return max(self.floor, float(np.sqrt(max(0., self.moments.variance))))

    def observe(self, raw, streams):
        raw = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(raw).all():
            raise FloatingPointError("Non-finite intrinsic prediction error")
        # Scalar Welford updates give each transition the scale from its exact
        # prefix, independent of how the collector batches those transitions.
        scales = np.empty(len(raw), dtype=np.float64)
        m = self.moments
        mean, m2, count = float(m.mean), float(m.m2), m.count
        for index, (value, stream) in enumerate(zip(raw, streams, strict=True)):
            self.traces[stream] = self.gamma * self.traces[stream] + value
            trace = self.traces[stream]
            count += 1
            delta = trace - mean
            mean += delta / count
            m2 += delta * (trace - mean)
            scales[index] = max(self.floor, np.sqrt(max(0., m2 / count)))
        m.count, m.mean[...], m.m2[...] = count, mean, m2
        return scales
