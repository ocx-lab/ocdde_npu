"""Reference-free grouping of sampled ligand sites and poses."""

from collections import Counter
from tempfile import TemporaryFile

import numpy as np
from scipy.spatial import cKDTree

from ._complex import _ComplexStore
from ._geometry import _parse_ligand
from ._validation import normalize_sequence, positive, validate_seed
from .structure import align
from .validity import _SampleChecks, _summary


def _sample(draw, seq, ligand):
    seq = normalize_sequence(seq)
    parsed = _parse_ligand(ligand)
    if len(seq) < 3:
        raise ValueError("Need at least three residues for receptor alignment")
    frames = draw(seq, ligand=ligand, spread=("static", "low"), quality="geometry", stream=True)
    return len(seq), parsed, frames


def pose_validation(draw, seq, ligand):
    """Check each retained pose without storing its coordinates."""
    length, parsed, frames = _sample(draw, seq, ligand)
    poses = []
    for i, (atoms, xyz, _) in enumerate(frames):
        if i == 0:
            checks = _SampleChecks(parsed, atoms, length)
        result, _ = checks.frame(xyz)
        poses.append(dict(index=i, **result))
    return _summary(ligand, poses)


def _groups(rows, vectors, radius, rng, contacts=None):
    """Greedy radius grouping without a frame-by-frame distance matrix."""
    if not len(rows):
        return []
    tree = cKDTree(vectors[rows])
    active = np.ones(len(rows), dtype=bool)
    groups = []
    for i in rng.permutation(len(rows)):
        if not active[i]:
            continue
        neighbors = np.asarray(tree.query_ball_point(tree.data[i], radius))
        neighbors = neighbors[active[neighbors]]
        if contacts is not None:
            anchor = contacts[rows[i]]
            neighbors = [
                j
                for j in neighbors
                if len(anchor & contacts[rows[j]]) >= 0.25 * len(anchor | contacts[rows[j]])
            ]
        active[neighbors] = False
        groups.append(np.sort(rows[neighbors]))
    return sorted(groups, key=lambda group: (-len(group), group[0]))


def _describe(site, rows, contacts, passed):
    frequencies = Counter(position for i in rows for position in contacts[i])
    return dict(
        site=site,
        samples=len(rows),
        sample_fraction=len(rows) / len(contacts),
        pass_fraction=float(passed[rows].mean()),
        residues=sorted(frequencies),
        contact_fractions=[frequencies[position] / len(rows) for position in sorted(frequencies)],
    )


def _representative(rows, poses, passed):
    eligible = rows[passed[rows]] if passed[rows].any() else rows
    center = poses[rows].mean(axis=0)
    return eligible[np.argmin(np.linalg.norm(poses[eligible] - center, axis=1))]


def binding_modes(draw, seq, ligand, *, count=5, seed=42):
    """Group contacting frames by site and pose. Export at most count observed poses."""
    positive(count, "count")
    validate_seed(seed)
    length, parsed, frames = _sample(draw, seq, ligand)
    aligned, contacts, tests = [], [], []
    with TemporaryFile() as spool:
        store = _ComplexStore(spool, length, ligand)
        for i, (atoms, xyz, _) in enumerate(store.record(frames)):
            if i == 0:
                checks = _SampleChecks(parsed, atoms, length)
            result, residues = checks.frame(xyz)
            tests.append(result)
            contacts.append(residues)
            parent = xyz[checks.ligand]
            aligned.append(align(xyz[None, store.sites], store.reference, mobile=parent[None])[0])

        rng = np.random.default_rng(seed)
        passed = np.array([test["valid"] for test in tests])
        positions = np.stack(aligned)
        del aligned
        centers = positions.mean(axis=1)
        rows = np.flatnonzero([bool(group) for group in contacts])
        sites = _groups(rows, centers, 6.0, rng, contacts=contacts)
        vectors = positions.reshape(len(positions), -1) / np.sqrt(positions.shape[1])
        site_results, candidates = [], []
        for site, group in enumerate(sites, 1):
            modes = _groups(group, vectors, 2.0, rng)
            site_results.append(
                dict(**_describe(site, group, contacts, passed), mode_count=len(modes))
            )
            for rank, members in enumerate(modes):
                # Place one representative per site first. Then fill by support.
                candidates.append((rank > 0, -len(members), site, int(members[0]), members))

        results = []
        for _, _, site, _, members in sorted(candidates)[:count]:
            index = _representative(members, vectors, passed)
            results.append(
                dict(
                    **_describe(site, members, contacts, passed),
                    **store.export(index),
                    validation=tests[index],
                )
            )
    return dict(
        ligand=ligand,
        retained=len(tests),
        unassigned=len(tests) - len(rows),
        sites=site_results,
        mode_count=len(candidates),
        modes=results,
    )
