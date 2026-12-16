"""Module with utilities for the mixture model package."""

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.special import factorial, softmax

from collections.abc import Mapping, Sequence

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
logger = logging.getLogger(__name__)

RESP_COLS = ("_mixture", "responsibility")

def binom_pmf(k: np.ndarray, n: int, p: float) -> np.ndarray:
    """Compute binomial PMF fast."""
    if p > 1.0 or p < 0.0:
        msg = "Binomial prob must be btw. 0 and 1"
        raise ValueError(msg)
    q = 1.0 - p
    binom_coeff = factorial(n) / (factorial(k) * factorial(n - k))
    return binom_coeff * p**k * q ** (n - k)


def late_binomial(support: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Parametrized binomial distribution."""
    return binom_pmf(k=support, n=support[-1], p=p)


def map_to_simplex(from_real: np.ndarray | list[float]) -> np.ndarray:
    """Map from real numbers to simplex.

    The result has one entry more than ``values``.
    The method creates a simplex by adding a dimension which is fixed to zero
    Then the values are run through a softmax function to normalize them.

    >>> real = [4, 3.5]
    >>> map_to_simplex(real)
    array([0.01127223, 0.61544283, 0.37328494])
    """
    non_normalized = np.array([0.0, *from_real])
    return softmax(non_normalized, axis=0)


def map_to_real(from_simplex: np.ndarray | list[float]) -> np.ndarray:
    """Map from simplex to real numbers.

    >>> simplex = [0.01127223, 0.61544283, 0.37328494]
    >>> np.allclose(map_to_real(simplex), [4, 3.5])
    True
    """
    from_simplex = np.array(from_simplex)
    normalizer = 1 / from_simplex[0]
    return np.log(from_simplex[1:] * normalizer)


def normalize(
    values: np.ndarray,
    axis: int,
    **isclose_kwargs: float | bool,
) -> np.ndarray:
    """Normalize ``values`` to sum to 1 along ``axis``.

    Beyond normalizing, this function also sets values that are close to zero to the
    exact value of zero. For this, it passes all extra keyword arguments to numpy's
    ``isclose`` function.

    >>> normalize(np.array([0.1, 0.2, 0.7]), axis=0)    # doctest: +NORMALIZE_WHITESPACE
    array([0.1, 0.2, 0.7])
    >>> normalize(np.array([1e-20, 0.3, 0.7]), axis=0)  # doctest: +NORMALIZE_WHITESPACE
    array([0. , 0.3, 0.7])
    >>> normalize(np.array([1e-20, 0.3, 0.3]), axis=0)  # doctest: +NORMALIZE_WHITESPACE
    array([0. , 0.5, 0.5])
    """
    normalized = values / np.sum(values, axis=axis)
    small_idx = np.isclose(normalized, 0.0, **isclose_kwargs)
    normalized[small_idx] = 0.0
    return normalized / np.sum(normalized, axis=axis)


def log_normalize(
    log_values: np.ndarray,
    axis: int,
) -> np.ndarray:
    """Log-normalize ``log_values`` to sum to 1 along ``axis``.

    >>> log_norm = log_normalize(np.log([0.1, 0.2, 0.7]), axis=0)
    >>> np.exp(np.logaddexp.reduce(log_norm, axis=0))   # doctest: +NORMALIZE_WHITESPACE
    np.float64(1.0)
    """
    return log_values - np.logaddexp.reduce(log_values, axis=axis)


def harden(values: np.ndarray, axis: int) -> np.ndarray:
    """Harden ``values`` to become a one-hot-encoding along the given ``axis``.

    >>> values = np.array(
    ...     [[0.1, 0.2, 0.7],
    ...      [0.3, 0.4, 0.3]]
    ... )
    >>> harden(values, axis=1)   # doctest: +NORMALIZE_WHITESPACE
    array([[0, 0, 1],
           [0, 1, 0]])
    >>> arr = np.array([[[0.84, 0.64, 0.3 , 0.23],
    ...                  [0.18, 0.31, 0.23, 0.54],
    ...                  [0.08, 0.05, 0.72, 0.09]],
    ...                 [[0.33, 0.43, 0.28, 0.54],
    ...                  [0.26, 0.48, 0.8 , 0.01],
    ...                  [0.45, 0.09, 0.64, 0.11]]])
    >>> harden(arr, axis=2)      # doctest: +NORMALIZE_WHITESPACE
    array([[[1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0]],
           [[0, 0, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 1, 0]]])
    >>> harden(np.array([0.1, 0.2, 0.3, 0.1]), axis=0)
    array([0, 0, 1, 0])
    """
    maxdim = len(values.shape) - 1
    idx = np.argmax(values, axis=axis)  # one dim less than `values`
    one_hot = np.eye(values.shape[axis], dtype=int)[idx]  # right dim, but wrong order
    dim_sort = (*range(axis), maxdim, *range(axis, maxdim))
    return one_hot.transpose(*dim_sort)  # right order


def join_with_resps(
    patient_data: pd.DataFrame,
    num_components: int,
    resps: np.ndarray | None = None,
) -> pd.DataFrame:
    """Join patient data with empty responsibilities (and reset index)."""
    mixture_columns = pd.MultiIndex.from_tuples(
        [(*RESP_COLS, i) for i in range(num_components)],
    )

    if resps is None:
        resps = np.empty(shape=(len(patient_data), num_components))
        resps.fill(np.nan)
        resps = pd.DataFrame(resps, columns=mixture_columns)

    if RESP_COLS in patient_data:
        patient_data = patient_data.drop(columns=RESP_COLS)

    return patient_data.join(resps).reset_index(drop=True)


def one_slice(idx: int) -> slice:
    """Return a slice that selects only one element at the given index.

    Helpful if one wants to select one element, but return it as a list.

    >>> l = [1, 2, 3, 4, 5]
    >>> l[one_slice(2)]
    [3]
    """
    return slice(idx, idx + 1)

def parse_mixture_bounds(
    bounds: Mapping[str, Mapping[int, Sequence[float]]],
    *,
    subgroups: Sequence[str],
    components: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert named bounds to arrays ordered as components x subgroups.
    Input is expected to be a dictionary of dictionaries, where the outer keys are subgroup names.
    Example: {
    "C01": {
        1: [0.8, 1.0],
    }}
    """
    lower = np.zeros((len(components), len(subgroups)), dtype=float)
    upper = np.ones_like(lower)

    subgroup_indices = {name: i for i, name in enumerate(subgroups)}
    component_indices = {name: i for i, name in enumerate(components)}

    for subgroup, component_bounds in bounds.items():
        if subgroup not in subgroup_indices:
            raise ValueError(f"Unknown subgroup: {subgroup!r}")

        s = subgroup_indices[subgroup]

        for component, pair in component_bounds.items():
            if component not in component_indices:
                raise ValueError(f"Unknown component: {component!r}")

            pair = np.asarray(pair, dtype=float)

            if pair.shape != (2,):
                raise ValueError(
                    f"Expected [lower, upper] for {subgroup!r}, "
                    f"component {component!r}."
                )

            lo, hi = pair

            if not np.all(np.isfinite(pair)) or not 0 <= lo <= hi <= 1:
                raise ValueError(
                    f"Invalid bounds for {subgroup!r}, "
                    f"component {component!r}: {pair}."
                )

            m = component_indices[component]
            lower[m, s], upper[m, s] = lo, hi

    for subgroup, s in subgroup_indices.items():
        if lower[:, s].sum() > 1 or upper[:, s].sum() < 1:
            raise ValueError(
                f"Infeasible mixture bounds for {subgroup!r}."
            )

    return lower, upper

def bounded_weights(
    p: np.ndarray, # These are the ordinary EM weights with bounds of [0,1]
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Maximize sum(p * log(w)) with bounds and sum(w) = 1."""
    
    #Some input checks
    p = np.asarray(p, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if (
        p.ndim != 1
        or p.size == 0
        or lower.shape != p.shape
        or upper.shape != p.shape
    ):
        raise ValueError(
            "Expected matching, nonempty one-dimensional arrays."
        )

    if (
        not np.all(np.isfinite([p, lower, upper]))
        or np.any(p < 0)
        or np.any(lower < 0)
        or np.any(upper > 1)
        or np.any(lower > upper)
        or lower.sum() > 1
        or upper.sum() < 1
    ):
        raise ValueError("Invalid weights or infeasible mixture bounds.")

    positive = p > 0
    # A positive expected count forced to zero weight makes the objective
    # -inf for every feasible weight vector. Reject this case.
    if np.any(positive & (upper == 0)):
        raise ValueError(
            "Positive expected count has upper bound zero."
        )

    #Case where the lower and upper bounds are already normalized to sum to 1, we can return them directly
    if lower.sum() == 1:
        return lower.copy()

    if upper.sum() == 1:
        return upper.copy()

    # Case 1: positive-count components can all reach their upper bounds. Note: this seems strange since zero counts absorb probability mass, which
    # might seem counterintuitive, but it is a valid solution to the optimization problem. The remaining mass is distributed among the zero-count components.
    # This does not happen if the boundary conditions are such that the positive-count components cannot reach their upper bounds, in which case we need to find a normalization multiplier.
    w = np.where(positive, upper, lower)
    remaining = 1 - w.sum()

    if remaining >= 0:
        if remaining > 0:
            capacity = np.where(positive, 0.0, upper - lower)
            w += remaining * capacity / capacity.sum()
        return w

    # Case 2: determine the normalization multiplier using breakpoints. This is the most common case
    movable = positive & (lower < upper) # Some components are fixed to a specific value.
    positive_lower = movable & (lower > 0) # we only need to check non zero lower bounds.

    # Build sorted, unique breakpoints in eta. Between consecutive breakpoints,
    # each component remains at its lower bound, at its upper bound, or free.
    breaks = np.unique(np.r_[ # here we build the sorted list of multipliers that we will check to find the correct normalization multiplier. We only need to check the breakpoints where a component hits its lower or upper bound.
        0.0,
        p[movable] / upper[movable], # Compute eta through eta = p / w. This is the multiplier that would make the component hit its upper bound.
        p[positive_lower] / lower[positive_lower], # Compute eta through eta = p / w. This is the multiplier that would make the component hit its lower bound.
        np.inf,
    ])
    # Examine each interval of constant bound status.
    for left, right in zip(breaks[:-1], breaks[1:]):
        # Choose an interior point only to identify the bound configuration.
        # For the final interval, choose a finite value greater than left.
        eta = (
            left + (right - left) / 2
            if np.isfinite(right)
            else max(1.0, 2 * left)
        )
        # Unclipped weights at the trial multiplier; these need not sum to one.
        trial = p / eta
        # Free components lie strictly between their bounds.
        free = movable & (trial > lower) & (trial < upper)

        # Assign the bounds to nonfree components. Zero-count components
        # remain at their lower bounds; fixed components retain their value.
        w = np.clip(trial, lower, upper)

        # Probability mass that the free components must share:
        # R = 1 - sum(lower-bound weights) - sum(upper-bound weights),
        # with fixed components included exactly once.
        remaining = 1 - w[~free].sum()

        if not np.any(free):
            # With no free components, the bound vector must already sum to one.
            # Otherwise, continue to the next interval.
            if np.isclose(w.sum(), 1, rtol=0, atol=1e-12):
                return w

        elif remaining > 0:
            # Solve normalization analytically:
            # sum(p[free] / eta) = remaining
            # => eta = sum(p[free]) / remaining.
            candidate = p[free].sum() / remaining
            # Accept only if the calculated multiplier is consistent with
            # this interval's bound configuration. Endpoints are allowed.
            # Otherwise, continue to the next interval.
            if left <= candidate <= right:
                return np.clip(p / candidate, lower, upper)
        # If free components exist but remaining <= 0, this configuration
        # cannot provide positive weights for them; examine the next interval.
    raise RuntimeError("Could not solve bounded mixture update.")