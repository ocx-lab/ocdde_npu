"""Matched coordinate distributions on a shared receptor frame."""

import numpy as np
from scipy.stats import wasserstein_distance

from ._validation import coordinates, finite, positions
from .ligands import _Moments, gaussian_rms_w2
from .structure import align


def _moments(frames, target, rows):
    if len(frames) < 2 or frames.shape[1:] != target.shape:
        raise ValueError("Supply at least two frames with matched sites per ensemble")
    result = _Moments(len(rows))
    for frame in frames:
        result.add(align(frame[None], target, mobile=frame[None, rows])[0])
    return result


def _compare(ref, pred, rows):
    a = _moments(ref, ref[0], rows)
    b = _moments(pred, ref[0], rows)
    distance = gaussian_rms_w2(a.mean, a.covariance, b.mean, b.covariance)
    x, y = a.rmsf, b.rmsf
    correlation = None
    if np.ptp(x) > 1e-12 and np.ptp(y) > 1e-12:
        correlation = float(np.corrcoef(x, y)[0, 1])
    return dict(
        gaussian_rms_w2=distance,
        reference_rmsf=x,
        sample_rmsf=y,
        rmsf_correlation=correlation,
        rmsf_mae=float(np.mean(np.abs(y - x))),
    )


def ensemble_fidelity(reference, samples):
    """Compare aligned site fluctuations and Gaussian coordinate distributions."""
    ref = coordinates(reference, preserve_dtype=True)
    pred = coordinates(samples, preserve_dtype=True)
    return _compare(ref, pred, np.arange(ref.shape[1]))


def pocket_fidelity(reference, samples, pocket, *, reference_sasa=None, sample_sasa=None):
    """Measure pocket Gaussian W2 and optional area W1 in the full receptor frame."""
    ref = coordinates(reference, preserve_dtype=True)
    pred = coordinates(samples, preserve_dtype=True)
    rows = positions(pocket, ref.shape[1])
    if (reference_sasa is None) != (sample_sasa is None):
        raise ValueError("Supply both pocket area series or neither")
    area = None
    if reference_sasa is not None:
        a, b = finite(reference_sasa, 1, "reference_sasa"), finite(sample_sasa, 1, "sample_sasa")
        if len(a) != len(ref) or len(b) != len(pred) or min(a.min(), b.min()) < 0:
            raise ValueError("Supply one nonnegative pocket area per frame")
        area = float(wasserstein_distance(a, b))
    return dict(**_compare(ref, pred, rows), sasa_w1=area)
