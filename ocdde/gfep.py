"""Fixed eight-state occupancy ratios for paired ensembles."""

import numpy as np
from scipy.stats import rankdata

from ._validation import coordinates, finite, positions


def operator(*, chain=False):
    """Mix the identity and a column-normalized unit-decay kernel at eta=1/8."""
    if chain:
        i = np.arange(8)
        distance = np.abs(i[:, None] - i)
    else:
        distance = np.array([[(i ^ j).bit_count() for j in range(8)] for i in range(8)])
    kernel = np.exp(-distance)
    normalization = kernel.sum(axis=0) if chain else (1 + np.exp(-1.0)) ** 3
    return (7 * np.eye(8) + kernel / normalization) / 8


CUBE = operator()
CHAIN = operator(chain=True)


def descending_ranks(scores, *, method):
    """Ignore roundoff in equal occupancy scores without changing the scores."""
    return rankdata(-np.round(scores, decimals=12), method=method)


def occupancy(bits):
    values = np.asarray(bits)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or values.dtype.kind != "b":
        raise ValueError("Supply a nonempty (frames, 3) boolean array")
    return np.bincount(values @ np.array([4, 2, 1]), minlength=8) / len(values)


def relative_shift(reference, query, *, chain=False):
    """Normalize two count vectors and smooth both before taking ratios."""
    p, q = finite(reference, 1, "reference"), finite(query, 1, "query")
    for x in (p, q):
        if len(x) != 8 or np.any(x < 0) or x.sum() <= 0:
            raise ValueError("Expected eight nonnegative counts of positive total")
    op = CHAIN if chain else CUBE
    return (op @ (q / q.sum())) / (op @ (p / p.sum())) - 1


def stability_shift(reference, variant):
    """Score two 1D arrays of native-contact fractions using the reference partition."""
    a, b = finite(reference, 1, "reference Q"), finite(variant, 1, "variant Q")
    if any(x.min() < -1e-12 or x.max() > 1 + 1e-12 for x in (a, b)):
        raise ValueError("Native-contact fractions must be between zero and one")
    low = 0.5 - 1e-9
    edges = np.linspace(low, max(a.max() + 1e-9, low + 1e-6), 9)
    counts = [
        np.bincount(np.searchsorted(edges[1:-1], q, side="right"), minlength=8) for q in (a, b)
    ]
    shift = relative_shift(*counts, chain=True)
    return dict(
        score=-float(shift.mean()),
        mean_reference_q=float(a.mean()),
        mean_variant_q=float(b.mean()),
        shift=shift,
        edges=edges,
    )


def cleft_distances(ca, pairs):
    """Distances between three user-specified pairs of one-based Cα positions."""
    x = coordinates(ca)
    ids = _cleft_indices(pairs, x.shape[1])
    return np.linalg.norm(x[:, ids[:, 0]] - x[:, ids[:, 1]], axis=-1)


def _cleft_indices(pairs, length):
    if np.shape(pairs) != (3, 2):
        raise ValueError("Supply three ordered pairs of residue positions")
    return positions(np.ravel(pairs), length, 6).reshape(3, 2)


def cleft_shift(reference, variant):
    """Three matched cleft distances per frame, one bound ligand per call."""
    a, b = finite(reference, 2, "reference distances"), finite(variant, 2, "variant distances")
    if any(x.shape[1] != 3 or np.any(x < 0) for x in (a, b)):
        raise ValueError("Supply three nonnegative distances per frame")
    thresholds = np.quantile(a, 0.25, axis=0)
    p, q = occupancy(a < thresholds), occupancy(b < thresholds)
    shift = relative_shift(p, q)
    return dict(
        score=-float(shift.mean()),
        thresholds=thresholds,
        shift=shift,
        reference_occupancy=p,
        variant_occupancy=q,
    )
