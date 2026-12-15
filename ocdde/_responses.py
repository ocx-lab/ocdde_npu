"""Derive structural observables directly from sampled ensembles."""

from difflib import SequenceMatcher

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from ._ensemble import _sites
from ._geometry import _Geometry, _parse_ligand
from .dimensions import dimensions, pair_distribution
from .gfep import cleft_distances, descending_ranks
from .pockets import PROBES, probe_response
from .structure import ensemble_shift


def rank_variants(rows):
    ranks = descending_ranks([row["score"] for row in rows], method="average")
    for row, rank in zip(rows, ranks, strict=True):
        row["rank"] = float(rank)
    return sorted(rows, key=lambda row: row["rank"])


def _pairings(indices):
    """All 15 partitions of six distinct sites into three unordered pairs."""
    if not indices:
        yield ()
        return
    for j in range(1, len(indices)):
        for rest in _pairings(indices[1:j] + indices[j + 1 :]):
            yield ((indices[0], indices[j]), *rest)


def reference_cleft(frames, length, ligand):
    """Select and freeze an exploratory cleft from the reference complex alone."""
    cutoff = 4.5
    min_residues = 2
    distances = np.zeros(length)
    trace = []
    contact_sites = []
    for atoms, xyz, _ in frames:
        if not trace:
            ca = _sites(atoms, "CA", length)
            geometry = _Geometry(atoms, ligand, length)
            ca_rows = np.searchsorted(geometry.protein, ca)
        sites = xyz[ca]
        trace.append(sites)
        tree = cKDTree(xyz[geometry.ligand])
        nearest = tree.query(xyz[geometry.protein])[0]
        hits = np.unique(geometry.residues[nearest <= cutoff])
        if len(hits) >= min_residues:
            contact_sites.append(hits)
            distances += nearest[ca_rows]

    # Use contact-supported frames for selection only. A few outlying ligand
    # positions must not determine which residues define the reference cleft.
    required = max(2, (len(trace) + 1) // 2)

    def check_support(n, region):
        if n < required:
            raise ValueError(
                f"Insufficient reference ligand contact in {region}: {n}/{len(trace)} frames. "
                f"Need at least {required} frames with {min_residues} distinct residues "
                f"within {cutoff} angstroms of the parent ligand."
            )

    check_support(len(contact_sites), "the receptor")
    closest = np.argsort(distances, kind="stable")[:6]
    selected = set(closest)
    supported = sum(len(selected.intersection(hits)) >= min_residues for hits in contact_sites)
    check_support(supported, "the selected pocket")
    support = dict(
        total_frames=len(trace),
        contact_frames=supported,
        contact_fraction=supported / len(trace),
        required_frames=required,
        min_residues=min_residues,
        cutoff_angstrom=cutoff,
    )
    # Preserve all reference frames for the span, quartile and occupancy estimates.
    local = np.stack([x[closest] for x in trace])
    spans = squareform(sum(pdist(x) for x in local))
    best = max(_pairings(tuple(range(6))), key=lambda p: sum(spans[i, j] for i, j in p))
    pairs = closest[np.array(best)] + 1
    return pairs, cleft_distances(local, np.array(best) + 1), support


def _mean_probe_contact(holo, smiles):
    """Scope frame views to this call so the generator never retains a whole probe."""
    length = len(holo.sequence)
    geometry = _Geometry(holo.atoms, _parse_ligand(smiles), length)
    total = np.zeros(length)
    contacts = np.empty(length)
    for xyz in holo.xyz:
        contacts.fill(0)
        geometry.contact_profile(xyz, contacts)
        total += contacts
    return total / len(holo.xyz)


def probe_scores(draw, seq, *, apo=None):
    """Keep one probe ensemble at a time and weight the four probes equally."""
    if apo is None:
        apo = draw(seq)
    by_probe = np.zeros((len(seq), len(PROBES)))
    retained = []

    def probes():
        for i, smiles in enumerate(PROBES):
            holo = draw(seq, ligand=smiles, input_index=i, condition="probe")
            by_probe[:, i] = _mean_probe_contact(holo, smiles)
            retained.append(len(holo.xyz))
            yield holo
            del holo

    out = probe_response(apo, probes())
    return dict(
        method="mean_probe_contact",
        positions=np.arange(1, len(seq) + 1),
        scores=by_probe.mean(1),
        by_probe=by_probe,
        probe_frames=retained,
        **out,
    )


def size_profile(ensemble, bins):
    ca = ensemble.sites()
    return dict(
        **dimensions(ca, regimes=ensemble.regimes),
        r=np.arange(bins) + 0.5,
        pr=pair_distribution(ca, bins=bins, weights=ensemble.weights),
    )


def response(a, b, bins, seed):
    """Use whole chains for size and pair profiles, matched sites for transport."""
    first, second = size_profile(a, bins), size_profile(b, bins)
    x, y = a.sites(), b.sites()
    if len(a.sequence) != len(b.sequence):
        # Use the shorter chain first so ties resolve identically when reversing A and B.
        swap = len(a.sequence) > len(b.sequence)
        short, long = (b, a) if swap else (a, b)
        blocks = SequenceMatcher(
            None, short.sequence, long.sequence, autojunk=False
        ).get_matching_blocks()
        pairs = [(i + k, j + k) for i, j, n in blocks for k in range(n)]
        if swap:
            pairs = [(j, i) for i, j in pairs]
        x = x[:, [i for i, _ in pairs]]
        y = y[:, [j for _, j in pairs]]
    n = min(len(x), len(y))
    rng = np.random.default_rng(seed)

    def balance(z):
        return z if len(z) == n else z[rng.choice(len(z), n, replace=False)]

    emd = ensemble_shift(balance(x), balance(y)) if x.shape[1] >= 3 else None
    return dict(
        mean_rg_a=first["mean_rg"],
        mean_rg_b=second["mean_rg"],
        delta_rg=second["mean_rg"] - first["mean_rg"],
        r=first["r"],
        delta_pr=second["pr"] - first["pr"],
        emd=emd,
        matched_sites=x.shape[1],
        emd_frames=n if emd is not None else 0,
    )
