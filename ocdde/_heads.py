"""Optional readouts backed by caller-supplied trained parameters."""

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._complex import pdb
from ._responses import probe_scores
from ._validation import finite, stream_seed
from .gfep import descending_ranks
from .pockets import PROBES, cavity_graph, mapper_features, pocket_scores


def score_head(head, seq, parsed, n, seed):
    """Average independent per-complex model outputs, preserving ligand order."""
    if not callable(head):
        raise ValueError(
            "method='head' requires a trained Python predictor via DDE(affinity_head=...)"
        )
    rows = []
    for ligand in parsed:
        values = head(seq, ligand.smiles, num_samples=n, seed=stream_seed(seed, ligand.parent))
        scores = finite(values, 1, "affinity predictions")
        if len(scores) != n:
            raise ValueError("Require exactly one affinity prediction per requested sample")
        mean = float(scores.mean())
        if not np.isfinite(mean):
            raise ValueError("Nonfinite mean affinity prediction")
        rows.append(dict(smiles=ligand.smiles, score=mean, rank=None))
    if len(rows) > 1:
        ranks = descending_ranks([r["score"] for r in rows], method="min")
        for row, rank in zip(rows, ranks, strict=True):
            row["rank"] = int(rank)
    return dict(mode="head", num_samples=n, results=rows)


def _centers(apo, executable):
    """Read one fpocket output directory at a time in the source frame."""
    for xyz in apo.xyz:
        with TemporaryDirectory(prefix="ocdde-") as folder:
            path = Path(folder)
            (path / "frame.pdb").write_text(pdb(apo.atoms, xyz), encoding="ascii")
            try:
                proc = subprocess.run(
                    [executable, "-f", "frame.pdb"],
                    cwd=folder,
                    capture_output=True,
                    timeout=120,
                    check=True,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError("fpocket failed on an apo frame") from exc
            cavities = []
            for file in sorted(path.glob("frame_out/pockets/pocket*_vert.pqr")):
                points = [
                    [float(line[i : i + 8]) for i in (30, 38, 46)]
                    for line in file.read_text().splitlines()
                    if line.startswith("ATOM")
                ]
                if not points:
                    raise ValueError("No readable alpha spheres in fpocket cavity")
                cavities.append(points)
            if not cavities and b"no pockets found" not in (proc.stdout + proc.stderr).lower():
                raise RuntimeError("fpocket returned no readable cavities or empty-site message")
            yield cavities


def map_pockets(draw, seq, mapper, *, attempts):
    if mapper is None:
        path = os.getenv("OCDDE_MAPPER")
        if not path:
            raise ValueError("Supply fitted coefficients via DDE(mapper=...) or OCDDE_MAPPER")
        mapper = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(mapper, Mapping) or set(mapper) != {"coefficients", "intercept"}:
        raise ValueError("Mapper needs coefficients and intercept")
    weights = finite(mapper["coefficients"], 1, "coefficients")
    if (
        len(weights) != 16
        or np.ndim(mapper["intercept"])
        or not np.isfinite(float(mapper["intercept"]))
    ):
        raise ValueError("Mapper needs exactly 16 coefficients and a finite intercept")
    executable = shutil.which(os.getenv("OCDDE_FPOCKET", "fpocket"))
    if not executable:
        raise RuntimeError("Install fpocket or set OCDDE_FPOCKET to its executable")
    apo = draw(seq)
    if len(apo.xyz) < 2:
        raise ValueError("Mapper requires at least two retained apo frames")
    graph = cavity_graph(apo, _centers(apo, str(Path(executable).resolve())))
    out = probe_scores(draw, seq, apo=apo)
    features = mapper_features(out["response"], graph)
    counts = {
        key: dict(attempted=attempts, retained=n, dropped=attempts - n)
        for key, n in zip(("apo", *PROBES), (len(apo.xyz), *out["probe_frames"]), strict=True)
    }
    out.update(
        method="mapper",
        features=features,
        apo_frames=len(apo.xyz),
        frame_counts=counts,
        scores=pocket_scores(features, weights, mapper["intercept"]),
    )
    return out
