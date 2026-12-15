"""Readouts for user-supplied KinCoRe assignments and motif angles."""

from collections import Counter, defaultdict
from collections.abc import Mapping

import numpy as np
from scipy.ndimage import gaussian_filter

from ._validation import finite, positive
from .gfep import descending_ranks, occupancy, relative_shift

STATES = (
    "DFGin-BLAminus",
    "DFGin-BLAplus",
    "DFGin-ABAminus",
    "DFGin-BLBminus",
    "DFGin-BLBplus",
    "DFGin-BLBtrans",
    "DFGout-BBAminus",
    "DFGinter-BABtrans",
)
RESIDUES = ("X", "D", "F", "G")


def _density(angles):
    x = finite(angles, 2, "angles")
    if x.shape[1] != 2 or (np.abs(x) > 180).any():
        raise ValueError("Angles must be phi/psi in degrees between -180 and 180")
    hist = np.histogram2d(*x.T, bins=36, range=[[-180, 180], [-180, 180]])[0]
    return gaussian_filter(hist, sigma=1.0, mode="wrap") / len(x)


def _groups(rows):
    counts = defaultdict(Counter)
    angles = defaultdict(list)
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Expected one assignment record per frame")
        target = row["target"]
        state = row["state"]
        if not isinstance(target, str) or not target:
            raise ValueError("Supply a nonempty target name")
        if state not in STATES and state not in (None, "unassigned"):
            raise ValueError("Unknown KinCoRe state. Use null for unassigned frames")
        counts[target][state if state in STATES else "unassigned"] += 1
        if state in STATES:
            for site in RESIDUES:
                if site + "_phi" in row or site + "_psi" in row:
                    angles[state, site, target].append([row[site + "_phi"], row[site + "_psi"]])
    if not counts:
        raise ValueError("Provide at least one KinCoRe assignment")
    return counts, angles


def _pairs(counts):
    return {(t, s) for t, h in counts.items() for s in h if s in STATES}


def kinase_states(samples, *, reference=None, budget=None, repeats=1000, seed=42):
    """Named states, optional target-state recovery and target-equal xDFG divergence."""
    counts, angles = _groups(samples)
    predicted = _pairs(counts)
    out = dict(
        counts={t: dict(h) for t, h in counts.items()},
        targets_per_state={s: sum(h[s] > 0 for h in counts.values()) for s in STATES},
    )
    if reference is None:
        if budget is not None:
            raise ValueError("A reference is required for matched-budget recall")
        return out
    expected, ref_angles = _groups(reference)
    if set(counts) != set(expected):
        raise ValueError("Both panels must cover the same targets")
    known = _pairs(expected)
    if not known:
        raise ValueError("No named states in the reference")

    def recovery(a, b):
        shared = len(a & b)
        return dict(
            reference=len(a),
            predicted=len(b),
            shared=shared,
            recall=shared / len(a) if a else None,
            jaccard=shared / len(a | b) if a or b else None,
        )

    out.update(recovery(known, predicted))
    out["by_state"] = {
        s: recovery(
            {t for t, state in known if state == s}, {t for t, state in predicted if state == s}
        )
        for s in STATES
    }
    if budget is not None:
        positive(repeats, "repeats")
        rng = np.random.default_rng(seed)
        hits = {s: np.zeros(repeats) for s in STATES}
        for t in sorted(counts):
            h = counts[t]
            n = positive(budget[t] if isinstance(budget, Mapping) else budget, "budget")
            if n > sum(h.values()):
                raise ValueError("Matched budget exceeds target sample size")
            states = sorted(h)
            draws = rng.multivariate_hypergeometric([h[s] for s in states], n, size=repeats)
            for i, s in enumerate(states):
                if (t, s) in known:
                    hits[s] += draws[:, i] > 0
        out["matched_recall"] = float(sum(hits.values()).mean() / len(known))
        for s, row in out["by_state"].items():
            n = row["reference"]
            row["matched_recall"] = float(hits[s].mean() / n) if n else None
    geometry = {}
    for state in STATES:
        for site in RESIDUES:
            keys = [
                (state, site, t)
                for t in sorted(counts)
                if (state, site, t) in angles and (state, site, t) in ref_angles
            ]
            if not keys:
                continue

            def mixture(groups, keys=keys):
                pdf = np.mean([_density(groups[k]) for k in keys], axis=0)
                pdf = np.maximum(pdf, 1e-10)
                return pdf / pdf.sum()

            p, q = mixture(ref_angles), mixture(angles)
            m = (p + q) / 2
            geometry.setdefault(state, {})[site] = dict(
                shared_targets=len(keys),
                kl=float(np.sum(p * np.log(p / q))),
                js=float(0.5 * np.sum(p * np.log(p / m) + q * np.log(q / m))),
            )
    out["geometry"] = geometry
    return out


def _unavailable(spine, salt):
    return spine == "Spine-none" or salt == "Saltbr-none"


def kincore_records(lines):
    """Pair KinCoRe Labels and Distances lines from a single target and condition."""
    labels, distances = {}, {}
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        fields = line.split()
        if len(fields) < 5 or fields[4] not in ("Labels", "Distances"):
            continue
        key = (fields[0], fields[2])
        if fields[4] == "Labels":
            if key in labels or len(fields) < 19:
                raise ValueError("Duplicate or incomplete KinCoRe Labels record")
            labels[key] = dict(Spine=fields[18], Saltbr=fields[15])
        else:
            if key in distances or fields[5:].count("APE10_DFG4") != 1:
                raise ValueError("Expected one APE10_DFG4 value per KinCoRe Distances record")
            position = fields.index("APE10_DFG4", 5) + 1
            if position >= len(fields):
                raise ValueError("Truncated APE10_DFG4 distance")
            d = float(fields[position])
            distances[key] = d if np.isfinite(d) and d < 900 else None
    missing = labels.keys() - distances.keys()
    if (
        not labels
        or distances.keys() - labels.keys()
        or any(not _unavailable(labels[k]["Spine"], labels[k]["Saltbr"]) for k in missing)
    ):
        raise ValueError("Expected paired KinCoRe Labels and Distances records")
    return [dict(row, APE10_DFG4=distances.get(k)) for k, row in labels.items()]


def _screen_condition(panel, condition, min_valid_frames):
    features = {}
    distances = []
    counts = {}
    for kinase, rows in panel.items():
        if isinstance(rows, str):
            rows = kincore_records(rows)
        bits = []
        skipped = 0
        before = len(distances)
        for row in rows:
            spine, salt = row["Spine"], row["Saltbr"]
            if spine not in ("Spine-out", "Spine-in", "Spine-none") or salt not in (
                "Saltbr-in",
                "Saltbr-out",
                "Saltbr-na",
                "Saltbr-none",
            ):
                raise ValueError("Unrecognized KinCoRe spine or salt bridge label")
            # Missing assignments must affect neither the cutoff nor the occupancy.
            if _unavailable(spine, salt):
                skipped += 1
                continue
            distance = row["APE10_DFG4"]
            d = float(distance) if distance is not None else np.nan
            if d < 0:
                raise ValueError("Negative APE10_DFG4 distance")
            if np.isfinite(d) and d < 900:
                distances.append(d)
            else:
                d = np.nan
            bits.append((spine == "Spine-out", salt == "Saltbr-in", d))
        total = len(bits) + skipped
        if len(bits) < min_valid_frames:
            raise ValueError(
                f"{condition} target {kinase!r} has {len(bits)}/{total} valid KinCoRe frames, "
                f"requires at least {min_valid_frames}"
            )
        counts[kinase] = dict(
            total=total, valid=len(bits), skipped=skipped, with_distance=len(distances) - before
        )
        features[kinase] = bits
    if not distances:
        raise ValueError(f"No valid APE10_DFG4 distances in {condition}")
    cutoff = float(np.quantile(distances, 0.75))
    occupancies = {
        k: occupancy([(a, b, d <= cutoff) for a, b, d in bits]) for k, bits in features.items()
    }
    return cutoff, occupancies, counts


def reverse_screen(inhibitor, atp, adp, *, min_valid_frames=1):
    """Per-condition quartiles across one panel and equal ATP/ADP reference masses."""
    positive(min_valid_frames, "min_valid_frames")
    if not all(isinstance(p, Mapping) and p for p in (inhibitor, atp, adp)) or not set(
        inhibitor
    ) == set(atp) == set(adp):
        raise ValueError("All three conditions must include the same nonempty kinase panel")
    cuts, counts = {}, {}
    cuts["inhibitor"], q, counts["inhibitor"] = _screen_condition(
        inhibitor, "inhibitor", min_valid_frames
    )
    cuts["atp"], a, counts["atp"] = _screen_condition(atp, "atp", min_valid_frames)
    cuts["adp"], b, counts["adp"] = _screen_condition(adp, "adp", min_valid_frames)
    scores = {k: float(relative_shift((a[k] + b[k]) / 2, q[k])[7]) for k in q}
    ranks = descending_ranks(list(scores.values()), method="average")
    rows = [
        dict(target=k, score=s, rank=float(rank))
        for (k, s), rank in zip(scores.items(), ranks, strict=True)
    ]
    return dict(thresholds=cuts, frame_counts=counts, results=sorted(rows, key=lambda r: r["rank"]))
