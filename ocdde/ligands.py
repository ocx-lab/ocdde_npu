"""Ligand-specific geometric contacts and shifts between matched ensembles."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from tempfile import TemporaryFile

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from ._ensemble import _sites
from ._geometry import _atom_rows, _parse_ligand, _protein_flags
from ._validation import finite, normalize_sequence
from .affinity import _series
from .structure import align
from .surface import _free_volume, protein_radii, residue_sasa

_TYPES = ("contact", "carbon_contact", "protein_donor", "protein_acceptor", "opposite_charge")
_CONTACT = 4.5
_CHARGE = {
    "ASP OD1": -1,
    "ASP OD2": -1,
    "GLU OE1": -1,
    "GLU OE2": -1,
    "LYS NZ": 1,
    "ARG NH1": 1,
    "ARG NH2": 1,
}


def fingerprint_similarity(first, second):
    """Cosine of two matched frequency arrays. Undefined for empty contacts."""
    x, y = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if x.shape != y.shape or x.ndim not in (1, 2) or not x.size:
        raise ValueError("Supply two matched nonempty vectors or matrices")
    for values in (x, y):
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("Expected finite interaction frequencies in [0, 1]")
    if x.max() == 0 or y.max() == 0:
        return None
    a, b = x.ravel() / x.max(), y.ravel() / y.max()
    return float(np.clip((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1))


def _factor(cov, shape):
    cov = finite(cov, 3, "covariance")
    if cov.shape != shape or not np.allclose(cov, cov.swapaxes(1, 2), atol=1e-10, rtol=1e-8):
        raise ValueError("Supply one symmetric 3 × 3 covariance matrix per site")
    values, vectors = np.linalg.eigh(cov)
    tolerance = 1e-10 * np.maximum(1.0, values[:, -1])
    if np.any(values[:, 0] < -tolerance):
        raise ValueError("Covariance matrices must be positive semidefinite")
    return vectors * np.sqrt(np.maximum(values, 0))[:, None, :]


def gaussian_rms_w2(mean_a, cov_a, mean_b, cov_b):
    """RMS 2-Wasserstein distance across matched 3D Gaussian sites."""
    x, y = finite(mean_a, 2, "mean_a"), finite(mean_b, 2, "mean_b")
    if x.shape != y.shape or x.shape[1] != 3:
        raise ValueError("Supply matched means of shape (sites, 3)")
    shape = (len(x), 3, 3)
    a, b = _factor(cov_a, shape), _factor(cov_b, shape)
    # Orthogonal Procrustes between covariance factors avoids subtracting
    # large, nearly equal traces and allows singular covariance matrices.
    squared = np.sum((x - y) ** 2, axis=1)
    if not np.array_equal(a, b):
        u, _, vt = np.linalg.svd(a.swapaxes(1, 2) @ b)
        squared += np.sum((a @ (u @ vt) - b) ** 2, axis=(1, 2))
    return float(np.sqrt(squared.mean()))


class _Fingerprint:
    """Count each residue and contact type at most once per retained frame."""

    def __init__(self, atoms, ligand, length):
        self.protein, self.residues, self.parent = _atom_rows(atoms, ligand, length)
        protein = [atoms[i] for i in self.protein]
        self.donor, self.acceptor = np.array([_protein_flags(a) for a in protein]).T
        self.carbon = np.array([a.element.upper() == "C" for a in protein])
        self.charge = np.array([_CHARGE.get(f"{a.res_name} {a.atom_name}", 0) for a in protein])
        self.ligand = ligand
        self.ligand_carbon = np.array(ligand.elements)[ligand.indices] == "C"
        mol = Chem.MolFromSmiles(ligand.smiles)
        self.ligand_charge = np.array([a.GetFormalCharge() for a in mol.GetAtoms()])[ligand.indices]
        self.counts = np.zeros((length, len(_TYPES)), dtype=int)
        self.n = 0

    def add(self, xyz):
        pairs = cKDTree(xyz[self.protein]).sparse_distance_matrix(
            cKDTree(xyz[self.parent]), _CONTACT, output_type="ndarray"
        )
        i, j, d = pairs["i"], pairs["j"], pairs["v"]
        polar = (d >= 2.4) & (d <= 3.5)
        masks = (
            slice(None),
            (d >= 3.0) & self.carbon[i] & self.ligand_carbon[j],
            polar & self.donor[i] & self.ligand.acceptors[j],
            polar & self.acceptor[i] & self.ligand.donors[j],
            (d >= 2.4) & (self.charge[i] * self.ligand_charge[j] < 0),
        )
        residues = self.residues[i]
        for column, mask in enumerate(masks):
            self.counts[np.unique(residues[mask]), column] += 1
        self.n += 1
        return np.unique(residues)

    def result(self):
        return dict(
            smiles=self.ligand.smiles,
            retained=self.n,
            positions=np.arange(1, len(self.counts) + 1),
            types=list(_TYPES),
            frequencies=self.counts / self.n,
        )


def _frames(draw, seq, ligand=None, *, input_index=0, condition="holo"):
    return draw(
        seq,
        input_index=input_index,
        condition=condition,
        ligand=None if ligand is None else ligand.smiles,
        stream=True,
        quality="geometry",
        spread="low",
        self_cond_iters=2,
    )


def interaction_fingerprint(draw, seq, ligand):
    """Return geometric protein–ligand interaction frequencies by residue and type."""
    seq, ligand = normalize_sequence(seq), _parse_ligand(ligand)
    fingerprint = None
    for atoms, xyz, _ in _frames(draw, seq, ligand):
        if fingerprint is None:
            fingerprint = _Fingerprint(atoms, ligand, len(seq))
        fingerprint.add(xyz)
    return fingerprint.result()


@dataclass
class _Frame:
    atoms: tuple
    raw: np.ndarray
    aligned: np.ndarray
    ca: np.ndarray
    rows: np.ndarray
    radii: np.ndarray


class _Alignment:
    """Use the first retained receptor as the common frame for all conditions."""

    def __init__(self, seq):
        self.length = len(seq)
        if self.length < 3:
            raise ValueError("At least three residues are needed for receptor alignment")
        self.reference = None

    def frames(self, stream):
        n = 0
        for n, (atoms, xyz, _) in enumerate(stream, 1):
            if n == 1:
                ca = _sites(atoms, "CA", self.length)
                rows, radii = protein_radii(atoms)
                signature = sorted(
                    (atoms[i].res_id, atoms[i].res_name, atoms[i].atom_name, atoms[i].element)
                    for i in rows
                )
                if self.reference is None:
                    self.reference = xyz[ca].copy()
                    self.signature = signature
                elif signature != self.signature:
                    raise ValueError("Matched protein heavy atoms are required across conditions")
            aligned = align(xyz[None, ca], self.reference, mobile=xyz[None])[0]
            yield _Frame(atoms, xyz, aligned, aligned[ca], rows, radii)
        if n < 2:
            raise ValueError("At least two retained frames per condition are required")


class _Moments:
    """Accumulate population means and 3D covariances without retaining frames."""

    def __init__(self, length):
        self.mean = np.zeros((length, 3))
        self.scatter = np.zeros((length, 3, 3))
        self.n = 0

    def add(self, xyz):
        self.n += 1
        delta = xyz - self.mean
        self.mean += delta / self.n
        self.scatter += delta[:, :, None] * (xyz - self.mean)[:, None, :]

    @property
    def covariance(self):
        return (self.scatter + self.scatter.swapaxes(1, 2)) / (2 * self.n)

    @property
    def rmsf(self):
        return np.sqrt(np.maximum(0, self.covariance.trace(axis1=1, axis2=2)))


def _replay_bound(stream, spool, length):
    """Reuse one draw for site discovery and site-specific statistics."""
    offsets = []
    for atoms, xyz, spread in stream:
        if not offsets:
            ca = _sites(atoms, "CA", length)
        # A stable receptor order keeps the common alignment and volume grid
        # independent of input order without favouring compact conformations.
        offsets.append((sha256(xyz[ca].tobytes()).digest(), spool.tell(), spread))
        np.save(spool, xyz, allow_pickle=False)
    if len(offsets) < 2:
        raise ValueError("At least two retained frames per condition are required")
    offsets.sort()

    def replay():
        for _, offset, spread in offsets:
            spool.seek(offset)
            yield atoms, np.load(spool, allow_pickle=False), spread

    return replay


@dataclass
class _Pocket:
    center: np.ndarray
    members: list[int]
    rows: np.ndarray


def _response_sites(stream, alignment, ligand):
    """Assign each contacting frame to at most one recurrent centroid neighbourhood."""
    candidates = []
    for i, frame in enumerate(alignment.frames(stream)):
        if i == 0:
            fingerprint = _Fingerprint(frame.atoms, ligand, alignment.length)
        contacts = fingerprint.add(frame.raw)
        if len(contacts) >= 2:
            center = frame.aligned[fingerprint.parent].mean(axis=0)
            candidates.append((tuple(center), tuple(contacts), i))
    frequencies = fingerprint.counts[:, 0] / fingerprint.n
    if len(candidates) < 2:
        return [], frequencies

    # Resolve equal densities by position, never by order of sampling.
    candidates.sort()
    centers = np.array([item[0] for item in candidates])
    tree = cKDTree(centers)
    density = tree.query_ball_point(centers, 4.0, return_length=True)
    available = np.ones(len(centers), dtype=bool)
    sites = []
    for anchor in np.argsort(-density, kind="stable"):
        if not available[anchor] or density[anchor] < 2:
            continue
        neighbors = tree.query_ball_point(centers[anchor], 4.0, return_sorted=True)
        group = [i for i in neighbors if available[i]]
        if len(group) < 2:
            continue
        counts = Counter(r for i in group for r in candidates[i][1])
        rows = sorted(r for r, k in counts.items() if 2 * k >= len(group))
        if not rows:
            continue
        available[group] = False
        sites.append(
            _Pocket(centers[group].mean(axis=0), [candidates[i][2] for i in group], np.array(rows))
        )
    sites.sort(key=lambda s: (-len(s.members), tuple(s.rows), tuple(s.center)))
    return sites, frequencies


def _condition(stream, alignment, sites, *, bound):
    """Keep global profiles and compare each bound subset to the same free ensemble."""
    moments = _Moments(alignment.length)
    sasa = np.zeros(alignment.length)
    volumes = np.zeros(len(sites))
    if bound:
        assigned = {i: k for k, site in enumerate(sites) for i in site.members}
        local = [_Moments(len(site.rows)) for site in sites]
        local_sasa = np.zeros(len(sites))
    for i, frame in enumerate(alignment.frames(stream)):
        moments.add(frame.ca)
        areas = residue_sasa(frame.atoms, frame.aligned, alignment.length)
        sasa += areas
        if not sites:
            continue
        if bound:
            if i not in assigned:
                continue
            k = assigned[i]
            rows = sites[k].rows
            local[k].add(frame.ca[rows])
            local_sasa[k] += areas[rows].sum()
            selected = (k,)
        else:
            selected = range(len(sites))
        protein = frame.aligned[frame.rows]
        for k in selected:
            volumes[k] += _free_volume(protein, frame.radii, sites[k].center)

    profile = dict(retained=moments.n, rmsf=moments.rmsf, sasa=sasa / moments.n)
    summaries = []
    for k, site in enumerate(sites):
        n = local[k].n if bound else moments.n
        rmsf = local[k].rmsf if bound else profile["rmsf"][site.rows]
        area = local_sasa[k] / n if bound else profile["sasa"][site.rows].sum()
        summaries.append(
            dict(
                mean_rmsf=float(rmsf.mean()), sasa=float(area), pocket_volume=float(volumes[k] / n)
            )
        )
    return profile, moments.mean, summaries


def ligand_response(draw, seq, ligand):
    """Compare ligand-bound and free protein ensembles in one receptor frame."""
    seq, ligand = normalize_sequence(seq), _parse_ligand(ligand)
    alignment = _Alignment(seq)
    with TemporaryFile() as spool:
        replay = _replay_bound(_frames(draw, seq, ligand), spool, len(seq))
        sites, contacts = _response_sites(replay(), alignment, ligand)
        holo, bound, occupied = _condition(replay(), alignment, sites, bound=True)
    apo, free, empty = _condition(
        _frames(draw, seq, condition="apo"), alignment, sites, bound=False
    )
    displacement = np.linalg.norm(bound - free, axis=1)
    results = []
    for i, (site, a, b) in enumerate(zip(sites, empty, occupied, strict=True), 1):
        results.append(
            dict(
                site=i,
                samples=len(site.members),
                sample_fraction=len(site.members) / holo["retained"],
                center=site.center,
                pocket_positions=site.rows + 1,
                apo=a,
                holo=b,
                delta_pocket_rmsf=b["mean_rmsf"] - a["mean_rmsf"],
                delta_pocket_sasa=b["sasa"] - a["sasa"],
                delta_pocket_volume=b["pocket_volume"] - a["pocket_volume"],
            )
        )
    primary = results[0] if results and results[0]["sample_fraction"] > 0.5 else None
    apo["pocket_volume"] = primary["apo"]["pocket_volume"] if primary else None
    holo["pocket_volume"] = primary["holo"]["pocket_volume"] if primary else None
    return dict(
        smiles=ligand.smiles,
        positions=np.arange(1, len(seq) + 1),
        apo=apo,
        holo=holo,
        contact_frequency=contacts,
        displacement=displacement,
        positions_by_displacement=np.argsort(-displacement, kind="stable") + 1,
        delta_rmsf=holo["rmsf"] - apo["rmsf"],
        delta_sasa=holo["sasa"] - apo["sasa"],
        sites=results,
        unassigned=holo["retained"] - sum(r["samples"] for r in results),
        primary_site=primary["site"] if primary else None,
        pocket_positions=primary["pocket_positions"] if primary else np.empty(0, dtype=int),
        delta_pocket_rmsf=primary["delta_pocket_rmsf"] if primary else None,
        delta_pocket_sasa=primary["delta_pocket_sasa"] if primary else None,
        delta_pocket_volume=primary["delta_pocket_volume"] if primary else None,
    )


def _bound(stream, alignment, ligand):
    moments = _Moments(alignment.length)
    for frame in alignment.frames(stream):
        if moments.n == 0:
            fingerprint = _Fingerprint(frame.atoms, ligand, alignment.length)
        moments.add(frame.ca)
        fingerprint.add(frame.raw)
    return fingerprint.result(), moments.mean, moments.covariance


def ligand_comparison(draw, seq, ligands):
    """Compare geometric fingerprints and aligned pocket Cα distributions."""
    seq, parsed = normalize_sequence(seq), _series(ligands)
    if len(parsed) < 2:
        raise ValueError("Supply at least two distinct ligands for comparison")
    alignment = _Alignment(seq)
    # Keep the shared alignment reference independent of the input order.
    summaries = {
        lig.smiles: _bound(
            _frames(draw, seq, lig, input_index=i, condition="ligand"), alignment, lig
        )
        for i, lig in sorted(enumerate(parsed), key=lambda item: item[1].parent)
    }
    pairs = []
    for a, b in combinations(parsed, 2):
        left, x, cov_x = summaries[a.smiles]
        right, y, cov_y = summaries[b.smiles]
        f, g = left["frequencies"], right["frequencies"]
        shared = np.flatnonzero((f[:, 0] >= 0.5) & (g[:, 0] >= 0.5))
        w2 = (
            gaussian_rms_w2(x[shared], cov_x[shared], y[shared], cov_y[shared])
            if len(shared)
            else None
        )
        pairs.append(
            dict(
                smiles_a=a.smiles,
                smiles_b=b.smiles,
                fingerprint_similarity=fingerprint_similarity(f, g),
                pocket_positions=shared + 1,
                pocket_ca_w2=w2,
            )
        )
    return dict(results=[summaries[lig.smiles][0] for lig in parsed], pairs=pairs)
