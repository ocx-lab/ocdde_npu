"""Rigid-body alignment, core fluctuations and transport between ensembles."""

from math import fsum

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._validation import (
    coordinates,
    finite,
    positions,
    positive,
    stream_seed,
    validate_seed,
    variant_items,
)


def align(xyz, reference, sites=None, *, mobile=None):
    """Fit each frame to a common reference. Apply that transform to mobile if given."""
    return _fit(xyz, reference, sites, mobile=mobile)[0]


def _fit(xyz, reference, sites=None, *, mobile=None):
    x = coordinates(xyz)
    target = finite(reference, 2, "reference")
    if target.shape != x.shape[1:]:
        raise ValueError("Reference and frames need the same sites")
    selected = positions(sites, len(target), 3) if sites is not None else np.arange(len(target))
    if len(selected) < 3:
        raise ValueError("At least three sites are needed for alignment")
    y = x if mobile is None else coordinates(mobile)
    if len(y) != len(x):
        raise ValueError("One mobile frame per alignment frame required")
    a = x[:, selected, :]
    b = target[selected]
    center = a.mean(axis=1, keepdims=True)
    origin = b.mean(axis=0)
    cov = (a - center).transpose(0, 2, 1) @ (b - origin)
    u, _, vt = np.linalg.svd(cov)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rotation = u @ vt
    return (y - center) @ rotation + origin, rotation, center, origin


def _fit_frame(xyz, rows, reference, *, previous=None):
    """Align one structure and retain its transform from raw sampler coordinates."""
    fitted, rotations, centers, origin = _fit(xyz[None, rows], reference, mobile=xyz[None])
    rotation = rotations[0]
    translation = origin - centers[0, 0] @ rotation
    if previous is not None:
        # A local cavity fit follows the whole-protein fit. Points are row vectors.
        first_rotation, first_translation = previous
        translation = first_translation @ rotation + translation
        rotation = first_rotation @ rotation
    return fitted[0], (rotation, translation)


def _alignment_record(transform):
    rotation, translation = transform
    return dict(rotation=rotation.tolist(), translation=translation.tolist())


def invariant_core(xyz, *, min_sites=25, cutoff=150.0):
    """Iteratively trim the most variable sites by covariance ellipsoid volume."""
    x = coordinates(xyz)
    if len(x) < 2 or x.shape[1] < 3 or positive(min_sites, "min_sites") < 3 or cutoff < 0:
        raise ValueError("Core estimation needs multiple frames and three or more sites")
    core = np.arange(x.shape[1])
    while True:
        reference = x[0]
        for _ in range(5):
            fit = align(x, reference, core + 1)
            reference = fit.mean(0)
        residual = fit[:, core] - reference[core]
        covariance = np.einsum("fij,fik->ijk", residual, residual) / (len(x) - 1)
        volumes = (
            4 * np.pi / 3 * np.sqrt(np.maximum(np.linalg.eigvalsh(covariance), 0)).prod(axis=1)
        )
        if volumes.sum() <= cutoff or len(core) <= min_sites:
            return core + 1
        keep = max(min_sites, int(0.95 * len(core)))
        core = np.sort(core[np.argsort(volumes)[:keep]])


def rna_rmsf(xyz, *, core=None, reference=None):
    """C1' RMSF after fitting on one-based core sites. Default to all sites."""
    return aligned_rmsf(xyz, core=core, reference=reference)


def aligned_rmsf(xyz, *, core=None, reference=None):
    """Fit the ensemble on one-based core sites and report RMSF at every site."""
    x = coordinates(xyz)
    if len(x) < 2:
        raise ValueError("Fluctuations require at least two frames")
    if core is None:
        core = np.arange(1, x.shape[1] + 1)
    elif isinstance(core, str) and core == "auto":
        core = invariant_core(x)
    selection = positions(core, x.shape[1], 3)
    target = x[0] if reference is None else finite(reference, 2, "reference")
    y = align(x, target, core)
    fluctuation = np.sqrt(y.var(axis=0).sum(axis=1))
    rmsd = np.sqrt(np.sum((y[:, selection] - target[selection]) ** 2, axis=2).mean(axis=1))
    return dict(
        core=selection + 1,
        rmsf=fluctuation,
        mean_rmsf=float(fluctuation.mean()),
        median_core_rmsd=float(np.median(rmsd)),
    )


def rmsd_matrix(first, second):
    """Optimal proper-rotation RMSD between all pairs of equal-length structures."""
    x, y = coordinates(first), coordinates(second)
    if x.shape[1:] != y.shape[1:]:
        raise ValueError("Expected equally sized site selections")
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    xx = np.sum(x**2, axis=(1, 2))
    yy = np.sum(y**2, axis=(1, 2))
    costs = np.empty((len(x), len(y)))
    block = max(1, 65536 // len(y))
    for i in range(0, len(x), block):
        sl = slice(i, i + block)
        cross = np.einsum("nai,maj->nmij", x[sl], y, optimize=True)
        s = np.linalg.svd(cross, compute_uv=False)
        s[..., 2] *= np.sign(np.linalg.det(cross))
        costs[sl] = np.sqrt(
            np.maximum(0, (xx[sl, None] + yy[None, :] - 2 * s.sum(-1)) / x.shape[1])
        )
    return costs


def ensemble_shift(reference, variant, *, draws=None, seed=42):
    """Mean cost of a minimum-cost one-to-one assignment in angstroms."""
    x, y = coordinates(reference), coordinates(variant)
    if draws is not None:
        positive(draws, "draws")
        rng = np.random.default_rng(seed)
        x = x[rng.choice(len(x), size=draws, replace=False)]
        y = y[rng.choice(len(y), size=draws, replace=True)]
    if len(x) != len(y):
        raise ValueError("Use equal frame counts or specify draws <= reference count")
    costs = rmsd_matrix(x, y)
    row, col = linear_sum_assignment(costs)
    return float(costs[row, col].mean())


def shift_panel(reference, variants, *, draws=None, seed=42):
    """Centre per-substitution EMDs on the mean of the supplied panel."""
    validate_seed(seed)
    values = {}
    by_site = {}
    ref = reference.sites()
    for name, other in variant_items(variants):
        diff = [
            k
            for k, (a, b) in enumerate(zip(reference.sequence, other.sequence, strict=True), 1)
            if a != b
        ]
        if len(diff) != 1:
            raise ValueError("Each panel member must differ at exactly one position")
        by_site.setdefault(diff[0], []).append(name)
        values[name] = ensemble_shift(
            ref, other.sites(), draws=draws, seed=stream_seed(seed, other.sequence)
        )
    mean = fsum(values.values()) / len(values)
    centered = {k: v - mean for k, v in values.items()}
    mean_by_position = {
        p: fsum(centered[k] for k in names) / len(names) for p, names in sorted(by_site.items())
    }
    return dict(emd=values, centered=centered, mean_by_position=mean_by_position)
