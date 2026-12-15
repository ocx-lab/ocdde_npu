"""Probe-induced residue responses with an optional supervised pocket readout."""

from collections import defaultdict
from functools import cache
from itertools import combinations

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.special import log_expit, logsumexp
from scipy.stats import wasserstein_distance

from ._validation import finite

# The order of the probe channels is part of the feature definition.
PROBES = ("[nH]1cnc2c1ncnc2", "C(C(F)(F)F)O", "C[C@@H](CC(C)(C)O)O", "[O-]S(=O)(=O)[O-]")


@cache
def _bonds(code):
    mol = Chem.MolFromSequence(code)
    if mol is None:
        raise ValueError("Expected standard amino acids")
    names = [atom.GetPDBResidueInfo().GetName().strip() for atom in mol.GetAtoms()]
    pairs = {
        tuple(sorted((names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()])))
        for b in mol.GetBonds()
    }
    # Use the canonical CCD branch labels for isoleucine.
    if code == "I" and ("CD1", "CG2") in pairs:
        pairs.remove(("CD1", "CG2"))
        pairs.add(("CD1", "CG1"))
    return tuple(sorted(pairs))


def _pairs(names, code):
    bonds = set()
    adjacent = defaultdict(set)
    for a, b in _bonds(code):
        if a not in names or b not in names:
            continue
        i, j = names[a], names[b]
        bonds.add(tuple(sorted((i, j))))
        adjacent[i].add(j)
        adjacent[j].add(i)
    if not bonds:
        raise ValueError("No intra-residue bonds found")
    geminal = {pair for v in adjacent.values() for pair in combinations(sorted(v), 2)} - bonds
    return sorted(bonds), sorted(geminal)


def cavity_graph(apo, centers):
    """Build the fpocket coupling matrix from per-frame lists of cavities.

    Each cavity is an array of alpha sphere centres in the matching frame.
    Include an empty list for each frame with no cavities.
    """
    atoms, x = apo.heavy()
    if len(atoms) < 4:
        raise ValueError("Supply one cavity list per apo frame and at least four atoms")
    residues = np.array([a.res_id - 1 for a in atoms])
    graph = np.zeros((len(apo.sequence),) * 2)
    for frame, cavities in zip(x, centers, strict=True):
        tree = cKDTree(frame)
        for points in cavities:
            xyz = finite(points, 2, "sphere centers")
            if xyz.shape[1] != 3:
                raise ValueError("Each center needs three coordinates")
            neighbors = tree.query(xyz, k=4)[1]
            for row in residues[neighbors]:
                for i, j in combinations(row, 2):
                    if i != j:
                        graph[i, j] += len(xyz)
                        graph[j, i] += len(xyz)
    return graph / len(x)


def _packing(x, atoms, length):
    # Mean distances require only one running sum over residue pairs.
    residues = np.array([a.res_id - 1 for a in atoms])
    counts = np.bincount(residues, minlength=length)
    if len(counts) != length or not counts.all():
        raise ValueError("Inconsistent receptor residue indices")
    distances = np.zeros(length * (length - 1) // 2)
    centroids = np.empty((length, 3))
    for frame in x:
        centroids.fill(0)
        np.add.at(centroids, residues, frame)
        centroids /= counts[:, None]
        distances += pdist(centroids)
    distances /= len(x)
    if np.any(distances <= 0):
        raise ValueError("Coincident apo centroids")
    return squareform(1 / distances**2).sum(1)


def _distances(x, pairs):
    a, b = np.asarray(pairs).T
    return np.linalg.norm(np.subtract(x[:, a], x[:, b], dtype=float), axis=2)


def _probe_channel(apo, holo, topology, out):
    """Compare one probe, using double precision only for the current residue."""
    for r, (bonds, geminal) in enumerate(topology):
        a, b = _distances(apo, bonds), _distances(holo, bonds)
        out[r, 0] = np.mean([wasserstein_distance(u, v) for u, v in zip(a.T, b.T, strict=True)])
        if not geminal:
            continue
        a = _distances(apo, geminal)
        mu, var = a.mean(0), a.var(0)
        keep = var > 1e-18
        if keep.any():
            b = _distances(holo, geminal)
            ratio = ((b[:, keep] - mu[keep]) ** 2).mean(0) / var[keep]
            out[r, 1] = max(0, np.log(np.maximum(ratio, 1e-12)).mean())


def probe_response(apo, holos):
    """Consume four probe ensembles in order, keeping just one probe at a time."""
    if len(apo.xyz) < 2:
        raise ValueError(
            "Pocket responses require at least two retained apo frames. Increase num_samples."
        )
    if len(apo.sequence) < 2:
        raise ValueError("Expected a multi-residue receptor")
    atoms, x = apo.heavy()
    packing = _packing(x, atoms, len(apo.sequence))
    indices = [{} for _ in apo.sequence]
    for i, atom in enumerate(atoms):
        indices[atom.res_id - 1][atom.atom_name] = i
    topology = [_pairs(names, code) for code, names in zip(apo.sequence, indices, strict=True)]
    response = np.zeros((len(indices), 4, 2))
    it = iter(holos)
    for k in range(len(PROBES)):
        h = next(it, None)
        if h is None:
            raise ValueError("Expected four probe ensembles")
        ha, hx = h.heavy()
        if h.sequence != apo.sequence or ha != atoms:
            raise ValueError("Apo and probe ensembles must share a receptor topology")
        _probe_channel(x, hx, topology, response[:, k])
        del hx, h
    if next(it, None) is not None:
        raise ValueError("Expected four probe ensembles")
    return dict(response=response, packing=packing)


def pocket_features(response, packing, graph):
    """Build the two eight-column response blocks and the packing column."""
    c = finite(packing, 1, "packing")
    features = mapper_features(response, graph)
    if len(features) != len(c) or np.any(c <= 0):
        raise ValueError("Invalid packing for a four-probe receptor")
    return np.column_stack((features, c / c.mean()))


def mapper_features(response, graph):
    """Build the 16 local and cavity-propagated log response features."""
    x = finite(response, 3, "response")
    g = finite(graph, 2, "graph")
    if x.shape[1:] != (4, 2) or np.any(x < 0):
        raise ValueError("Invalid response for a four-probe receptor")
    if (
        g.shape != (len(x), len(x))
        or np.any(g < 0)
        or not np.allclose(g, g.T)
        or np.any(np.diag(g) != 0)
    ):
        raise ValueError("Expected a symmetric nonnegative cavity graph with zero diagonal")
    x = x.reshape(len(x), 8)
    z = np.divide(x, x.mean(0), out=np.zeros_like(x), where=x.mean(0) > 0)
    return np.column_stack((np.log1p(z), np.log1p(g @ z)))


def fit_pocket(features, labels):
    """Fit an unregularized model using only the supplied training receptors."""
    from sklearn import __version__
    from sklearn.linear_model import LogisticRegression

    x = finite(features, 2, "features")
    y = finite(labels, 1, "labels")
    if len(x) != len(y) or x.shape[1] not in (16, 17) or set(y) != {0, 1}:
        raise ValueError("Expected 16 or 17 features and both binary classes")
    version = tuple(map(int, __version__.split(".")[:2]))
    options = {"C": np.inf} if version >= (1, 8) else {"penalty": None}
    classifier = LogisticRegression(**options, solver="lbfgs", tol=1e-8, max_iter=5000).fit(x, y)
    if classifier.n_iter_[0] >= classifier.max_iter:
        raise ValueError("Pocket model did not converge")
    return dict(coefficients=classifier.coef_[0], intercept=float(classifier.intercept_[0]))


def pocket_scores(features, coefficients, intercept):
    """Apply supplied slopes to one receptor and normalize scores within it."""
    x = finite(features, 2, "features")
    w = finite(coefficients, 1, "coefficients")
    if len(w) not in (16, 17) or x.shape[1] != len(w) or not np.isfinite(float(intercept)):
        raise ValueError("Expected 16 or 17 matching coefficients and a finite intercept")
    margin = x @ w + float(intercept)
    if not np.isfinite(margin).all():
        raise ValueError("Nonfinite pocket logits")
    return margin - logsumexp(log_expit(margin))
