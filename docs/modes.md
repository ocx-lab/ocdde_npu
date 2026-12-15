# Binding modes and geometry checks

Use a protein sequence of at least three residues and one ligand SMILES.
All three calls use the same static and low spreads and the
[geometry filter](predictions.md#inputs-and-defaults). At least one frame
must survive in each spread. Frame indices start at zero **after** filtering.

```python
from ocdde import DDE

engine = DDE(num_samples=30)  # Set OCDDE_CHECKPOINT once.
modes = engine.binding_modes("GAGGAG", "CCO", count=5)
for item in modes["modes"]:
    print(item["site"], item["sample_fraction"], item["validation"]["failures"])
```

| Call | What gets checked | Output |
| --- | --- | --- |
| `engine.binding_modes(seq, ligand, count=5)` | All retained frames | Site summaries and up to five representative complexes by default |
| `engine.pose_validation(seq, ligand)` | All retained frames | Per-frame checks, failure counts and pass fraction |
| `engine.docking(seq, ligand, count=5, validate=True)` | Exported representatives only | The usual docking output with a `validation` record in each complex |

Each call requests samples again, reusing the same seed for the same inputs.
Use the checks in the mode or docking
result when inspecting those representatives. The CLI accepts `--count`
for both structure outputs and `--validate` for docking.

## How to read binding modes

OCDDE fits receptor Cα atoms to the first retained frame. A residue
contacts the largest connected ligand fragment if any heavy-atom pair
is closer than 5 Å. Frames without a contact count towards `unassigned`.
All other frames enter two rounds of greedy grouping.

1. For a **site**, ligand centres must be within 6 Å of an anchor and
   the two sets of contacting residues must have Jaccard similarity
   of at least 0.25.
2. Within each site, a **mode** contains poses whose ligand heavy-atom
   RMSD to an anchor is at most 2 Å in the common receptor frame.
   Fixed SMILES atom order can split symmetry-equivalent orientations.

Each round visits potential anchors in seeded random order, assigning
each frame once. These thresholds are exploratory. The results can
vary with the seed and sample count.

- `sites` lists all detected sites by decreasing sample count.
  `mode_count` includes modes beyond the export limit.
- Each site and mode has a one-based `site` ID, `samples` and
  `sample_fraction` relative to **all** retained frames, including
  unassigned frames. Fractions describe the sampled pool and have
  no calibration to equilibrium probabilities.
- `pass_fraction` gives the fraction passing all checks **within**
  this site or mode. `residues` gives one-based contacting positions.
  The corresponding `contact_fractions` use the same within-group denominator.
- `modes` gives priority to the largest mode of each site and fills
  remaining slots by mode size. An observed pose nearest the mode
  centroid is chosen from passing poses when available. If every pose
  fails, the nearest pose is still shown with its failures. The
  `index`, `pdb` and `ligand_sdf` fields follow the
  [docking format](predictions.md#dockingseq-ligand). Check
  `stereochemistry_match` for agreement between the specified input
  configuration and the exported SDF across all fragments. This check
  runs independently of the parent-fragment geometry checks below.

Each exported complex also records the original sample index, request
seed, spread schedule, inference options and receptor alignment. See
[replaying a representative](ensembles.md#replaying-a-representative)
to recover the coordinates for a mode or a docking result.

Full complexes stay in temporary storage during selection. The grouping
step keeps aligned ligand coordinates, contact sets and checks in memory.

## Geometry checks

The built-in checks flag common geometric problems. They do not run
the full PoseBusters suite, estimate native-pose accuracy or verify binding.
Checks use the largest connected ligand fragment, while structure exports
retain all input fragments. The sampler adapter omits hydrogens and OXT
from receptor contacts.

| Failure | Criterion for passing |
| --- | --- |
| `bond_length`, `angle_span` | Heavy-atom pairs separated by one or two bonds lie between 0.8 times the lower and 1.2 times the upper RDKit distance-geometry bounds. |
| `internal_clash` | Other pairs are at least 0.7 times the RDKit lower bound apart. |
| `ring_planarity` | Every atom in each fully aromatic ring lies within 0.25 Å of that ring's fitted plane. |
| `stereochemistry` | RDKit assignments from coordinates agree with specified tetrahedral and E/Z stereochemistry. |
| `protein_clash` | Each cross-chain heavy-atom distance is at least 0.7 times the sum of the two atomic radii. |
| `protein_contact` | At least one cross-chain heavy-atom distance is below 5 Å. |

The radii follow the same Vina-based convention used for affinity scoring.
Each check record contains `valid`, `failures`, `min_distance` (Å) and
`min_clearance` (minimum distance-to-radius-sum ratio).
`pose_validation` returns the indexed records in `poses`, with totals
`retained`, `passed`, `pass_fraction` and per-check counts in `failures`.
One pose can fail several checks.

## Existing coordinates

`analysis.pose_validity` runs the same checks without sampling. Supply
heavy atoms in Å, with each ligand and receptor in a shared frame. Use
shape `[frames, atoms, 3]` or `[atoms, 3]`. A single receptor can be
shared by multiple poses. Supply all ligand atoms in SMILES order and
one element symbol per protein atom.

```python
from ocdde import analysis

result = analysis.pose_validity(
    ligand="CC",
    ligand_xyz=[[0, 0, 0], [1.50, 0, 0]],
    protein_xyz=[[0, 0, 3.6]],
    protein_elements=["C"],
)
```
