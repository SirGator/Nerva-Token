"""Bootstrap means by paired independent start. Never resample questions or worlds."""
from functools import lru_cache

import numpy as np

DRAWS = 99_999
RANDOM = 20261230


@lru_cache(maxsize=8)
def resamples(n, draws=DRAWS, random=RANDOM):
    """Reuse the same draws across contrasts with the same ordered set of starts."""
    if n < 2 or draws < 1:
        raise ValueError("need repeated draws and independent starts")
    indices = np.random.default_rng(random).integers(n, size=(draws, n))
    # Draw using NumPy's default integer type, then compress the indices.
    indices = indices.astype(np.min_scalar_type(n - 1))
    indices.setflags(write=False)
    return indices


def estimate(per_start, *, coverage=0.95):
    """Empty risk sets stay undefined. Singletons have a mean but no interval."""
    if not 0 < coverage < 1 or any(type(s) is not int for s in per_start):
        raise ValueError("invalid level or start")
    seeds = [s for s in sorted(per_start) if per_start[s] is not None]
    x = np.asarray([per_start[s] for s in seeds], dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("one finite effect per start required")
    result = dict(n=len(x), missing=len(per_start)-len(x), mean=None, interval=None,
                  coverage=coverage, positive=int((x > 0).sum()), negative=int((x < 0).sum()))
    if len(x):
        result["mean"] = float(x.mean())
    if len(x) > 1:
        tail = (1-coverage) / 2
        means = x[resamples(len(x))].mean(axis=1)
        result["interval"] = np.quantile(means, [tail, 1-tail], method="linear").tolist()
    return result


def decide(interval, bound):
    """Direction relative to zero and practical size are separate decisions."""
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("need a positive threshold")
    if interval is None:
        return dict(direction=None, relevance=None)
    lo, hi = interval
    if not np.isfinite([lo, hi]).all() or lo > hi:
        raise ValueError("invalid interval")
    direction = "positive" if lo > 0 else "negative" if hi < 0 else "uncertain"
    if lo > bound:
        size = "positive"
    elif hi < -bound:
        size = "negative"
    elif -bound < lo and hi < bound:
        size = "within"
    else:
        size = "uncertain"
    return dict(direction=direction, relevance=size)
