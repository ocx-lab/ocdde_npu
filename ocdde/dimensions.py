"""Dimensions and distance distributions for single and paired ensembles."""

from collections.abc import Mapping

import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.distance import cdist, pdist

from ._ensemble import Ensemble, mixture_weights
from ._validation import coordinates, finite, positive, stream_seed, validate_seed, variant_items

_TILE = 512


def _weights(n, weights):
    if weights is None:
        return np.full(n, 1 / n)
    w = finite(weights, 1, "weights")
    if len(w) != n or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Supply nonnegative frame weights with positive total")
    return w / w.sum()


def radii(ca):
    x = coordinates(ca)
    return np.sqrt(np.mean(np.sum((x - x.mean(1, keepdims=True)) ** 2, axis=-1), axis=1))


def dimensions(ca, *, regimes=None):
    """Geometric per-frame radii and an equal-mixture sampling standard error."""
    rg = radii(ca)
    n = len(rg)
    w = _weights(n, None if regimes is None else mixture_weights(regimes))
    mean = float(w @ rg)
    variance = w @ ((rg - mean) ** 2)
    return dict(
        frames=n,
        mean_rg=mean,
        rms_rg=float(np.sqrt(w @ (rg**2))),
        se_rg=float(np.sqrt(variance / (n - 1))) if n > 1 else None,
    )


def _pair_counts(frame, bins):
    """Count each unordered pair once, limiting the size of distance arrays."""
    if len(frame) < 2:
        raise ValueError("At least two atoms are required")
    counts = np.zeros(bins, dtype=np.int64)

    def add(distances):
        np.minimum(distances, bins - 1, out=distances)
        counts[:] += np.bincount(distances.ravel().astype(np.int64), minlength=bins)

    for i in range(0, len(frame), _TILE):
        block = frame[i : i + _TILE]
        add(pdist(block))
        for j in range(i + _TILE, len(frame), _TILE):
            add(cdist(block, frame[j : j + _TILE]))
    return counts


def pair_distribution(xyz, *, bins=100, weights=None):
    """Area-normalized P(r) on 1 Å bins. Overflow goes into the final bin."""
    x = coordinates(xyz)
    if positive(bins, "bins") < 2 or x.shape[1] < 2:
        raise ValueError("At least two bins and two atoms are required")
    hist = np.zeros(bins)
    for frame, w in zip(x, _weights(len(x), weights), strict=True):
        hist += w * _pair_counts(frame, bins)
    return hist / trapezoid(hist)


def pair_shift(reference, variant, *, bins=100, reference_weights=None, variant_weights=None):
    a = pair_distribution(reference, bins=bins, weights=reference_weights)
    b = pair_distribution(variant, bins=bins, weights=variant_weights)
    return dict(r=np.arange(len(a)) + 0.5, reference=a, variant=b, delta_pr=b - a)


def _resample_mean(rg, weights, repeats, rng):
    out = np.empty(repeats)
    for i in range(0, repeats, 64):
        count = min(64, repeats - i)
        out[i : i + count] = rng.choice(rg, (count, len(rg)), p=weights).mean(1)
    return out


def _trajectory(item):
    if isinstance(item, Ensemble):
        return item.sites(), item.regimes, item.weights
    if not isinstance(item, Mapping) or set(item) - {"ca", "regimes"} or "ca" not in item:
        raise ValueError("Supply an ensemble or a record with ca and optional regimes")
    ca = coordinates(item["ca"])
    regimes = item.get("regimes", np.zeros(len(ca)))
    return ca, regimes, _weights(len(ca), mixture_weights(regimes))


def idr_shift(parent, variants, *, repeats=2000, seed=42):
    """Compare named variants with one shared parent, including a paired bootstrap."""
    positive(repeats, "repeats")
    validate_seed(seed)
    ca, regimes, weights = _trajectory(parent)
    rg = radii(ca)
    draws = _resample_mean(rg, weights, repeats, np.random.default_rng(seed))
    base = dimensions(ca, regimes=regimes)
    p = pair_distribution(ca, bins=220, weights=weights)
    results = {}
    for name, variant in variant_items(variants):
        x, regimes, weights = _trajectory(variant)
        summary = dimensions(x, regimes=regimes)
        # Both coordinate records and Ensemble inputs carry the same panel key.
        rng = np.random.default_rng(stream_seed(seed, name))
        delta = _resample_mean(radii(x), weights, repeats, rng) - draws
        q = pair_distribution(x, bins=220, weights=weights)
        results[name] = dict(
            **summary,
            delta_rg=summary["mean_rg"] - base["mean_rg"],
            delta_rg_ci95=np.percentile(delta, [2.5, 97.5]),
            delta_pr=(q - p)[:110],
        )
    return dict(parent=base, r=np.arange(110) + 0.5, variants=results)


def go_effects(exponents, annotations):
    """Cohen's d for each term versus its complement. Masks may overlap."""
    values = finite(exponents, 1, "exponents")
    if not isinstance(annotations, Mapping) or not annotations:
        raise ValueError("Supply at least one term and membership mask")
    result = {}
    for term, mask in annotations.items():
        mask = np.asarray(mask)
        if (
            mask.dtype.kind != "b"
            or mask.shape != values.shape
            or min(mask.sum(), (~mask).sum()) < 2
        ):
            raise ValueError("Each boolean mask needs two regions in each group")
        a, b = values[mask], values[~mask]
        scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        if not scale > 0:
            raise ValueError("Both groups have zero variance")
        result[term] = dict(
            annotated=len(a), background=len(b), cohen_d=float((a.mean() - b.mean()) / scale)
        )
    return result
