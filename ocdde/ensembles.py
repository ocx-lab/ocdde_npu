"""Representative structures from ligand-free protein and RNA samples."""

from contextlib import contextmanager
from copy import deepcopy
from tempfile import TemporaryFile

import numpy as np

from ._complex import pdb
from ._ensemble import _sites
from ._validation import normalize_sequence, positive, validate_seed
from .cryptic import _pockets
from .structure import _alignment_record, _fit_frame


@contextmanager
def _aligned(frames, length, site):
    """Store aligned structures on disk and read back one frame at a time."""
    with TemporaryFile() as spool:
        records = []
        for frame in frames:
            atoms, xyz, _ = frame
            if not records:
                rows = np.asarray(_sites(atoms, site, length))
                reference = xyz[rows]
            fitted, transform = _fit_frame(xyz, rows, reference)
            records.append((spool.tell(), transform, getattr(frame, "metadata", {})))
            np.save(spool, fitted, allow_pickle=False)
        if not records:
            raise ValueError("No retained frames")

        def read(index):
            spool.seek(records[index][0])
            return np.load(spool, allow_pickle=False)

        def export(index, local_site=None):
            _, transform, metadata = records[index]
            xyz = read(index)
            if local_site is not None:
                xyz, transform = _fit_frame(
                    xyz, local_site.rows, local_site.reference, previous=transform
                )
            # One frame can represent multiple pockets. Copy only on export.
            return dict(
                **deepcopy(metadata),
                index=index,
                alignment=_alignment_record(transform),
                pdb=pdb(atoms, xyz),
            )

        yield atoms, rows, len(records), read, export


def _clusters(sites, count, seed):
    vectors = sites.reshape(len(sites), -1)
    if count == 1:
        labels = np.zeros(len(sites), dtype=int)
    else:
        # Stop indexing distinct coordinate sets as soon as clustering is required.
        distinct = {}
        labels = np.empty(len(sites), dtype=int)
        for index, row in enumerate(vectors):
            key = (row + 0.0).tobytes()  # Canonicalize signed zeros.
            labels[index] = distinct.setdefault(key, len(distinct))
            if len(distinct) > count:
                from sklearn.cluster import KMeans

                model = KMeans(n_clusters=count, n_init=1, random_state=seed, copy_x=False)
                labels = model.fit_predict(vectors)
                break
    clusters = []
    ordered = np.argsort(labels, kind="stable")
    for members in np.split(ordered, np.flatnonzero(np.diff(labels[ordered])) + 1):
        selected = vectors[members]
        selected -= selected.mean(axis=0)
        d2 = np.einsum("ij,ij->i", selected, selected)
        index = int(members[d2.argmin()])
        clusters.append(dict(index=index, size=len(members), fraction=len(members) / len(sites)))
    return sorted(clusters, key=lambda item: (-item["size"], item["index"]))


def _ensemble(draw, seq, count, seed, *, rna):
    seq = normalize_sequence(seq, rna=rna)
    positive(count, "count")
    validate_seed(seed)
    if len(seq) < 3:
        raise ValueError("Need at least three residues for alignment")
    site = "C1'" if rna else "CA"
    spread = "medium_high" if rna else "low"
    frames = draw(seq, rna=rna, stream=True, spread=spread, quality="geometry")
    with _aligned(frames, len(seq), site) as (_, rows, n, read, export):
        sites = np.empty((n, len(rows), 3))
        for index in range(n):
            # Ignore alignment roundoff at the precision of the exported PDB files.
            sites[index] = read(index)[rows].round(3)
        clusters = _clusters(sites, count, seed)
        for item in clusters:
            item.update(export(item["index"]))
    return dict(polymer="rna" if rna else "protein", site=site, retained=n, clusters=clusters)


def protein_ensemble(draw, seq, *, count=5, seed=42):
    """Cluster protein samples on aligned Cα sites and return observed representatives."""
    return _ensemble(draw, seq, count, seed, rna=False)


def rna_ensemble(draw, seq, *, count=5, seed=42):
    """Cluster RNA samples on aligned C1′ sites and return observed representatives."""
    return _ensemble(draw, seq, count, seed, rna=True)


def cryptic_pockets(draw, seq, *, count=5):
    """Find candidate cavities that open and close in ligand-free protein samples."""
    seq = normalize_sequence(seq)
    positive(count, "count")
    if len(seq) < 4:
        raise ValueError("Need at least four residues to define a cavity")
    frames = draw(seq, stream=True, spread="low", quality="geometry")
    with _aligned(frames, len(seq), "CA") as (atoms, rows, n, read, export):
        if n < 2:
            raise ValueError("Need at least two retained frames to detect cavity changes")
        return _pockets(atoms, rows, n, read, export, count)
