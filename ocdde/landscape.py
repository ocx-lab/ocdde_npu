"""Free-energy comparison on a shared two-dimensional reference projection."""

import numpy as np
from scipy.spatial.distance import pdist

from ._ensemble import mixture_weights
from ._validation import coordinates, finite, positive

_BLOCK = 16384


def project(ca, center, components, *, kind="distances"):
    """Apply a fixed reference transform. Inputs are Å, distance features are nm."""
    x = coordinates(ca)
    transform = _projector(x.shape[1], center, components, kind)
    out = np.empty((len(x), 2))
    for i, frame in enumerate(x):
        out[i] = transform(frame)
    return out


def _projector(length, center, components, kind):
    """Build a frame transform once so sampled coordinates can be discarded immediately."""
    if kind not in ("contacts", "distances"):
        raise ValueError("kind must be contacts or distances")
    center = finite(center, 1, "center")
    components = finite(components, 2, "components")
    n = length - 4 if kind == "contacts" else length
    if n < 2:
        raise ValueError("Too few residues for the selected features")
    pairs = n * (n - 1) // 2
    if kind == "contacts":
        i, j = np.triu_indices(n, 1)
        mask = j - i > 2
        pairs = mask.sum()
    if pairs != len(center) or components.shape != (len(center), 2):
        raise ValueError("Reference transform must have one row per selected pair and two columns")

    def transform(frame):
        if kind == "contacts":
            f = pdist(frame[2:-2])[mask] / 10
            f = np.exp(-f / 0.8)
        else:
            f = pdist(frame) / 10
        return (f - center) @ components

    return transform


def _draw_blocks(x, resamples, sigma, seed, probabilities=None):
    """Reproduce a single index draw followed by Gaussian noise in bounded space."""
    indices = np.random.default_rng(seed)
    noise = np.random.default_rng(seed)
    # Advance to the original noise stream without retaining all resampled points.
    for start in range(0, resamples, _BLOCK):
        noise.choice(len(x), min(_BLOCK, resamples - start), p=probabilities)
    for start in range(0, resamples, _BLOCK):
        n = min(_BLOCK, resamples - start)
        points = x[indices.choice(len(x), n, p=probabilities)]
        points += sigma * noise.standard_normal((n, 2))
        yield points


def landscape(
    reference,
    samples,
    *,
    bins=50,
    resamples=1_000_000,
    sigma=0.25,
    temperature=300.0,
    cutoff=4.0,
    seed=42,
    regimes=None,
):
    """Offset-minimized errors in kcal/mol and coverage of low-energy cells."""
    if (
        positive(bins, "bins") < 2
        or positive(resamples, "resamples") < 2
        or sigma < 0
        or temperature <= 0
        or cutoff <= 0
        or not np.isfinite([sigma, temperature, cutoff]).all()
    ):
        raise ValueError("Invalid landscape settings")

    ref = finite(reference, 2, "reference projection")
    query = finite(samples, 2, "sample projection")
    if ref.shape[1] != 2 or query.shape[1] != 2:
        raise ValueError("Expected two projection columns")
    weights = None
    if regimes is not None:
        weights = mixture_weights(regimes)
        if len(weights) != len(query):
            raise ValueError("Supply one regime per sample projection")
        if np.ptp(weights) == 0:
            weights = None  # Preserve the original uniform draw for balanced pools.
    if isinstance(seed, np.random.Generator):
        seed = int(seed.integers(2**32))
    if seed is None:
        seed = np.random.SeedSequence()

    # Replay the reference draw after fixing the grid, without storing the cloud.
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for points in _draw_blocks(ref, resamples, sigma, seed):
        lo = np.minimum(lo, points.min(0))
        hi = np.maximum(hi, points.max(0))
    extent = hi - lo
    if np.any(extent == 0):
        raise ValueError("Degenerate projection grid")
    pad = extent / (2 * (bins + 1))
    edges = np.linspace(lo - pad, hi + pad, bins + 1).T

    def histogram(x, probabilities=None):
        counts = np.zeros((bins, bins))
        for block in _draw_blocks(x, resamples, sigma, seed, probabilities):
            counts += np.histogram2d(*block.T, bins=edges)[0]
        return counts

    a, b = histogram(ref), histogram(query, weights)
    kt = 0.001987203599772605 * temperature
    low = a > a.max() * np.exp(-cutoff / kt)
    common = low & (b > 0)
    coverage = float(common.sum() / low.sum())
    if common.sum() < 2:
        return dict(coverage=coverage, mae=None, rmse=None, pearson=None)
    # On a uniform grid normalization adds only a constant to each surface.
    u, v = -kt * np.log(a[common]), -kt * np.log(b[common])
    difference = v - u
    return dict(
        coverage=coverage,
        mae=float(np.abs(difference - np.median(difference)).mean()),
        rmse=float(difference.std()),
        pearson=float(np.corrcoef(u, v)[0, 1]) if np.ptp(u) > 0 and np.ptp(v) > 0 else None,
    )
