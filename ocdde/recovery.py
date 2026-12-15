"""Reference-based recovery and exact finite-pool best-of-N statistics."""

from collections.abc import Mapping

import numpy as np

from ._validation import coordinates, finite, positions, positive
from .poses import _orders, pose_rmsd
from .structure import align


def _budgets(budgets, size):
    if budgets is None:
        return [size]
    return (positions(budgets, size) + 1).tolist()


def _max_weights(size, budget):
    """P(max rank = j) = C(j-1, k-1) / C(n, k), in ascending rank order."""
    if positive(budget, "budget") > size:
        raise ValueError("Budget exceeds the available samples")
    w = np.zeros(size)
    w[-1] = budget / size
    if budget < size:
        j = np.arange(size, budget, -1, dtype=float)
        w[budget - 1 : -1] = w[-1] * np.cumprod((j - budget) / (j - 1))[::-1]
    return w / w.sum()


def sampling_curve(values, budgets, *, higher_is_better=True, threshold=None):
    """Expected best value and optional strict success probability without replacement."""
    scores = np.sort(finite(values, 1, "values"))
    if not isinstance(higher_is_better, bool):
        raise ValueError("higher_is_better must be a boolean")
    if not higher_is_better:
        scores = scores[::-1]
    if threshold is not None:
        if np.ndim(threshold) or not np.isfinite(float(threshold)):
            raise ValueError("Supply one finite threshold")
        hit = scores > float(threshold) if higher_is_better else scores < float(threshold)
    rows = []
    for budget in _budgets(budgets, len(scores)):
        w = _max_weights(len(scores), budget)
        row = dict(budget=budget, expected_best=float(w @ scores))
        if threshold is not None:
            row["success_probability"] = float(np.clip(w @ hit, 0, 1))
        rows.append(row)
    return rows


def structure_recovery(metrics, *, budgets=None):
    """Find the best candidate separately for each supplied structural metric."""
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("Supply named per-candidate metric vectors")
    size = None
    results = {}
    for name, values in metrics.items():
        if name not in ("rmsd", "tm_score", "lddt", "gdt_ts", "gdt_ha"):
            raise ValueError("Choose rmsd, tm_score, lddt, gdt_ts or gdt_ha")
        x = finite(values, 1, name)
        if (size is not None and size != len(x)) or x.min() < 0:
            raise ValueError("Supply matched, nonnegative metric vectors")
        if name == "tm_score" and x.max() > 1:
            raise ValueError("TM-scores must be in [0, 1]")
        size = len(x)
        higher = name != "rmsd"
        index = int(x.argmax() if higher else x.argmin())
        results[name] = dict(
            index=index,
            best=float(x[index]),
            curve=sampling_curve(x, budgets, higher_is_better=higher),
        )
    return dict(candidates=size, metrics=results)


def endpoint_recovery(tm_a, tm_b, tm_pair, *, budgets=None):
    """Recover two endpoints using independent draws from matched TM-score pools."""
    a, b = np.sort(finite(tm_a, 1, "tm_a")), np.sort(finite(tm_b, 1, "tm_b"))
    if (
        np.ndim(tm_pair)
        or not 0 <= float(tm_pair) <= 1
        or not 0 <= a[0] <= a[-1] <= 1
        or not 0 <= b[0] <= b[-1] <= 1
    ):
        raise ValueError("Supply TM-scores between zero and one")
    threshold = 0.55 + 0.45 * float(tm_pair)
    score = float((a[-1] + b[-1]) / 2)
    # Both arrays are sorted. Compare the actual averages so roundoff in
    # rearranging the inequality cannot turn a threshold tie into a success.
    start = np.empty(len(a), dtype=int)
    j = len(b)
    for i, value in enumerate(a):
        while j and (value + b[j - 1]) / 2 > threshold:
            j -= 1
        start[i] = j
    rows = []
    for k in _budgets(budgets, min(len(a), len(b))):
        wa, wb = _max_weights(len(a), k), _max_weights(len(b), k)
        survival = np.append(np.cumsum(wb[::-1])[::-1], 0)
        rows.append(
            dict(
                budget=k,
                expected_tm=float((wa @ a + wb @ b) / 2),
                recovery_probability=float(np.clip(wa @ survival[start], 0, 1)),
            )
        )
    return dict(ensemble_tm=score, threshold=threshold, recovered=score > threshold, curve=rows)


def _check_cutoff(value):
    if np.ndim(value) or not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError("Supply a positive finite RMSD cutoff")
    return float(value)


def pocket_recovery(reference, samples, pocket, *, cutoff=1.5):
    """Check local RMSD to one reference after fitting the full matched receptor."""
    cutoff = _check_cutoff(cutoff)
    x = coordinates(samples, preserve_dtype=True)
    ref = finite(reference, 2, "reference")
    rows = positions(pocket, len(ref))
    distances = []
    for frame in x:
        fitted = align(frame[None], ref, mobile=frame[None, rows])[0]
        distances.append(np.sqrt(np.sum((fitted - ref[rows]) ** 2) / len(rows)))
    rmsd = np.asarray(distances)
    return dict(
        rmsd=rmsd,
        best_index=int(rmsd.argmin()),
        minimum_rmsd=float(rmsd.min()),
        recovered=bool(rmsd.min() < cutoff),
        fraction=float(np.mean(rmsd < cutoff)),
    )


def pose_occupancy(candidates, reference, *, cutoff=2.0, permutations=None):
    """Fraction below cutoff relative to the mean aligned reference ligand pose."""
    cutoff = _check_cutoff(cutoff)
    ref = np.asarray(reference)
    if ref.ndim == 2:
        ref = ref[None]
    ref = coordinates(ref, preserve_dtype=True)
    if permutations is None or len(ref) == 1:
        mean = ref.mean(axis=0, dtype=float)
    else:
        # Match equivalent atoms before averaging. A rigid ligand fit would
        # erase real translations and rotations in the shared receptor frame.
        orders = _orders(ref.shape[1], permutations)
        anchor = np.asarray(ref[0], dtype=float)
        mean = anchor.copy()
        for frame in ref[1:]:
            best = frame
            minimum = np.sum((frame - anchor) ** 2)
            for order in orders:
                candidate = frame[order]
                dist = np.sum((candidate - anchor) ** 2)
                if dist < minimum:
                    best, minimum = candidate, dist
            mean += best
        mean /= len(ref)
    rmsd = pose_rmsd(candidates, mean[None], permutations=permutations)[0]
    return dict(rmsd=rmsd, hits=int((rmsd < cutoff).sum()), fraction=float(np.mean(rmsd < cutoff)))
