# Ligand-free ensembles and candidate cavities

With a configured `DDE` instance, each call needs only a sequence.

```python
from pathlib import Path

protein = engine.protein_ensemble(protein_seq, count=3)
rna = engine.rna_ensemble(rna_seq)
for cluster in protein["clusters"]:
    Path(f"sample_{cluster['index']}.pdb").write_text(cluster["pdb"])

result = engine.cryptic_pockets(protein_seq)
for i, site in enumerate(result["pockets"]):
    print(site["residues"], site["open_fraction"])
    for state in ("open", "closed"):
        Path(f"site_{i}_{state}.pdb").write_text(site[state]["pdb"])
```

All three methods use the [geometry filter](predictions.md#inputs-and-defaults).
They return the number of retained samples in `retained`. Frame indices start
at zero after filtering. Residue positions start at one. Full structures are
stored in a temporary file during selection and removed when the call ends.
Set `num_samples` on the engine to change the sampling budget. The optional
`count` argument limits returned clusters or cavities and defaults to five.

## protein_ensemble and rna_ensemble

Supply at least three residues. Protein samples use the low spread and
Cα sites (`CA`). RNA samples use the medium-high spread and C1′ sites (`C1'`).
Choose `rna_ensemble` for RNA even if the sequence lacks U.

OCDDE aligns each sample to the first retained structure on all specified
sites. It groups the aligned site coordinates at PDB precision (0.001 Å).
When more distinct samples remain than requested clusters, seeded k-means++
partitions these coordinates. Each representative is an observed sample
nearest its cluster centroid. Its PDB contains the full aligned chain.

The output includes `polymer`, `site` and a list of `clusters`, largest first.
Each cluster reports its `size`, the `fraction` of retained samples, and the
representative's `index` and `pdb`. These fractions describe the sampled
ensemble. They do not measure structure accuracy or equilibrium populations.

## cryptic_pockets

Use at least four protein residues and two retained low-spread samples.
This exploratory search identifies changing cavities without a ligand or
reference structure. An empty `pockets` list means no site passed the search
criteria. It cannot rule out ligand-induced changes.

1. In each frame, find empty spheres centred inside their defining Delaunay
   tetrahedra of protein heavy atoms. Require atoms from at least four
   residues within 6 Å of the centre and room for a 1.4 Å probe.
2. Merge neighbourhoods whose residue sets have a Jaccard similarity of
   at least 0.5. Keep the centre with more clearance. The search tracks
   up to `max(12, 4 * count)` candidates with the most clearance.
3. Align each sample to the candidate's defining frame on its local Cα
   positions. Measure the gap from the centre to the nearest heavy-atom
   surface. Label a frame open at a gap of at least 1.4 Å and closed at
   0.9 Å or less. Intermediate frames contribute to the denominator of
   `open_fraction`.
4. Within a 6 Å sphere, estimate free volume for probe centres on a 1 Å
   grid. Select the open frame with the largest free volume and the closed
   frame with the smallest. Keep sites with both states and a positive
   `delta_volume` (open minus closed), sorted by decreasing difference.

Each site reports `residues`, `center`, `open_fraction`, `delta_volume`,
and frame-wise `clearance` (Å), `volume` (Å³) and `sasa` (Å²). The latter
sums the solvent-accessible surface areas of the site's residues, using a
1.4 Å probe. Both `open` and `closed` contain a retained sample `index` and
full `pdb` in the site's coordinate system.

The free-volume window can include exterior solvent and sealed voids.
The search favours enclosed sites and can miss shallow clefts. Inspect
the representative structures before interpreting a change. Sampled
opening alone does not establish a binding site or ligand accessibility.

## Replaying a representative

Each cluster, open or closed pocket structure, docking complex and binding
mode includes the settings for one OpenComplex2 prediction. The zero-based
`index` counts retained frames. Use `sample_index` to select the original
sample before quality filtering. The `sample_seed` is the request seed
OCDDE derived for this input. The ordered `spread_schedule` determines the
active `spread` at that sample index. When `uses_a3m` is true, supply the
same A3M file to the chain constructor with `a3m=path`. The output omits
the file path and contents.

Check `replay_complete` before using the example below. It is true when
the prediction reported its original index, seed, grid size and effective
`InferenceOptions`. The `sampling_options_source` field identifies the
source of `sampling_options`.

| Source | Meaning |
| --- | --- |
| `prediction` | Options reported by the sampler for this frame, including any wrapper overrides |
| `request` | Options passed by OCDDE to a sampler that did not report effective settings |
| `unknown` | No verified options available from a custom sampler. The dictionary is empty |

For incomplete records, recover missing settings from the original run
before replaying. The flag covers the sampling parameters only. Keep the
original inputs, weights and execution environment separately.

For example, replay the first protein cluster with the same single-process
OC2 model, input sequence and optional alignment file. Here the original
input used only the sequence.

```python
import numpy as np
import opencomplex2 as ocsampler

row = protein["clusters"][0]
if not row["replay_complete"]:
    raise ValueError("Check the original sampling settings before replay")
target = ocsampler.Protein(protein_seq)
frame = engine.model.predict(
    target,
    seed=row["sample_seed"],
    sample_index=row["sample_index"],
    spread=row["spread_schedule"],
    options=ocsampler.InferenceOptions(**row["sampling_options"]),
)
fit = row["alignment"]
xyz = np.asarray(frame.coordinates) @ fit["rotation"] + fit["translation"]
```

For an SP2 sample, use the OC2 model with the original grid width on all
four ranks. Run the same `model.predict` call on each rank and apply the
alignment only on rank zero. The sampler from `dde.parallel_sampler` drives
OCDDE requests and does not expose the underlying model's `predict` method.

For RNA use `ocsampler.RNA(rna_seq)`. For docking or binding modes, pass
`ocsampler.Complex([target, ocsampler.Ligand(smiles=ligand)])` with the
original SMILES. Keep the same checkpoint, sampler build, device,
parallelism (`sp_size`) and compilation settings for reproducibility.
For installations from Git, `sampler_commit` records the full Git commit
when the installer provides it. It is `null` when unavailable, including for
most local checkouts and wheels. In that case, keep the exact source revision
or wheel digest alongside `sampler_version` to distinguish builds that share
a version number. Each representative has its own copy of the replay settings.
The recorded rotation and translation map row vectors in Å into the
exported coordinate system. For pockets this includes both the global
and local fits. PDB coordinates are rounded to 0.001 Å.
