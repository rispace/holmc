"""Shared checks for scalars, positions and row indices.

Every helper returns the validated value in a standard type or raises a
`ValueError` whose message names the offending argument.
"""

from numbers import Integral, Real

import numpy as np


def positive(value, name):
    """Validate a positive, finite real number.

    Parameters
    ----------
    value : float
        Number to check. Booleans are rejected.
    name : str
        Argument name used in the error message.

    Returns
    -------
    float
        The value converted to `float`.

    Raises
    ------
    ValueError
        If `value` is not a real number, is not finite or is not positive.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def count(value, name, minimum=1):
    """Validate an integer with a lower bound.

    Parameters
    ----------
    value : int
        Number to check. Booleans and integer-valued floats are rejected.
    name : str
        Argument name used in the error message.
    minimum : int, default 1
        Smallest accepted value.

    Returns
    -------
    int
        The value converted to `int`.

    Raises
    ------
    ValueError
        If `value` is not an integer or is smaller than `minimum`.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def position(x, d):
    """Validate one position or a batch of position rows.

    Parameters
    ----------
    x : array_like
        Vector of shape `(d,)` or matrix of shape `(n_points, d)`.
    d : int
        Required length of the last axis.

    Returns
    -------
    numpy.ndarray
        Floating-point array with the input shape.

    Raises
    ------
    ValueError
        If `x` has the wrong number of axes or the wrong last axis.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] != d:
        raise ValueError(f"x must have shape ({d},) or (n_points, {d}).")
    return x


def rows(indices, n):
    """Validate a nonempty vector of row indices.

    Parameters
    ----------
    indices : array_like of int
        Row indices. Repeated indices are accepted, negative ones are not.
    n : int
        Number of available rows.

    Returns
    -------
    numpy.ndarray
        One-dimensional integer array.

    Raises
    ------
    ValueError
        If the input is empty, is not a vector of integers or contains an index
        outside `0, ..., n - 1`.
    """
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
    """Validate the order and resolve the default velocity friction.

    Parameters
    ----------
    order : int
        Order of the Langevin dynamics, from 1 to 4.
    friction : float or None
        Positive friction. `None` selects 2 for order 2 and 1 for orders 3 and 4.
        It must be `None` for order 1, which has no velocity.

    Returns
    -------
    order : int
        The validated order.
    friction : float or None
        The resolved friction, or `None` for order 1.

    Raises
    ------
    ValueError
        If the order is outside 1 to 4, the friction is not positive and finite,
        or a friction is given for order 1.
    """
    order = count(order, "order")
    if order > 4:
        raise ValueError("order must be an integer from 1 through 4.")
    if friction is not None and order == 1:
        raise ValueError("ULA has no friction. Omit friction for order 1.")
    if friction is None and order > 1:
        friction = 2.0 if order == 2 else 1.0
    friction = None if friction is None else positive(friction, "friction")
    return order, friction
