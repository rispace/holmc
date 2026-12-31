"""Shared checks for scalars and data batches."""

from numbers import Integral, Real

import numpy as np


def positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def count(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def position(x, d):
    x = np.asarray(x, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] != d:
        raise ValueError(f"x must have shape ({d},) or (n_points, {d}).")
    return x


def rows(indices, n):
    idx = np.asarray(indices)
    if (
        idx.ndim != 1
        or not idx.size
        or idx.dtype.kind not in "iu"
        or np.any((idx < 0) | (idx >= n))
    ):
        raise ValueError("indices must be a nonempty vector of valid row indices.")
    return idx


def dynamics(order, friction):
    """Validate the order and resolve the default velocity friction."""
    order = count(order, "order")
    if order > 4:
        raise ValueError("order must be an integer from 1 through 4.")
    if friction is not None and order == 1:
        raise ValueError("ULA has no friction. Omit friction for order 1.")
    if friction is None and order > 1:
        friction = 2.0 if order == 2 else 1.0
    friction = None if friction is None else positive(friction, "friction")
    return order, friction
