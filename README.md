# OCDDE

**[Powered by FlagOS](https://flagos.io/)**

This repository provides the **OCDDE (DDE)** task harness for NPUs. It uses
[OpenComplex2-FlagOS](https://github.com/ocx-lab/OpenComplex2-FlagOS),
the FlagOS implementation of the OpenComplex2 (OC2) foundation model.

Give DDE a sequence, ligand SMILES or a set of variants. DDE prepares the
conditions for each task, requests structural samples from OC2, filters the
samples and computes the requested scores or rankings. Both run locally.

For existing coordinates, features or annotations, use
[`ocdde.analysis`](#analysis-without-a-sampler). Offline analysis works
without PyTorch, OC2 or its weights.

For CPU or CUDA inference, use [ocdde](https://github.com/ocx-lab/ocdde).
Both repositories install the `ocdde` package, so use separate Python
environments if you need both.

## Ascend 910C with FlagOS

Clone the harness with its pinned OpenComplex2-FlagOS submodule. DDE needs
the OC2 build that provides `parse_spread`, `Protein.residue_names`,
`RNA.residue_names`, `Ligand.heavy_atom_names` and `Prediction.sampling_options`.
Different builds can share a version number.

```bash
git clone --recurse-submodules https://github.com/ocx-lab/ocdde_npu.git
cd ocdde_npu
# After updating an existing checkout, run git submodule update --init --recursive
```

On the compute node, prepare the AArch64 Python, CANN, Torch-FL and FlagCX
environment described in the [FlagOS installation guide](https://github.com/ocx-lab/OpenComplex2-FlagOS/blob/0bfcd74fabc69755799ed949a94b25e0e7ea2fa7/docs/flagos.md).
Use a clean environment with only one device plugin. Build the bundled
AscendC kernels before installing the local sampler.

```bash
source /usr/local/Ascend/cann/set_env.sh
source OpenComplex2-FlagOS/tools/ascend/activate.sh
(cd OpenComplex2-FlagOS && python tools/ascend/build.py --soc Ascend910_9382 --jobs 8)
python -m pip install './OpenComplex2-FlagOS[ligands]' '.[sampler]'
```

Download `oc2_params.pt` from
[`ocxlabs/OpenComplex2`](https://huggingface.co/ocxlabs/OpenComplex2)
and keep it outside the checkout. The expected SHA-256 is
`6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3`.
Set the path and choose an idle logical device for a first prediction.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export OCDDE_CHECKPOINT=/path/to/oc2_params.pt
ocdde predict flexibility --seq GAGGAG --device flagos --num-samples 2
```

Repeat the two `source` commands and exports in new shells.
This example uses one process and one logical device (SP1). In Python use
`dde.DDE(device="flagos", num_samples=2)`.
The CLI and Python API default to `flagos`. AscendC kernels are precompiled, with
`torch.compile` disabled. See [checkpoint lookup](docs/predictions.md#inputs-and-defaults)
for other ways to supply the weights.

### SP2 on Ascend 910C

After the setup above, select four idle logical devices on one node.
SP2 splits a single sample across a 2 × 2 grid. The sample count applies
to the whole grid. Use a free rendezvous port for each concurrent job.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m torch.distributed.run \
    --master-addr=127.0.0.1 --master-port=29764 --nproc-per-node=4 \
    --no-python env TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m ocdde \
    predict flexibility --seq GAGGAG --device flagos --sp-size 2 --num-samples 2
```

This loads Torch-FL in the four workers and keeps plugin diagnostics from
the launcher out of the JSON output. Only rank zero reads the request,
runs the analysis and prints the result. All ranks participate in each
indexed sampling request.

Keep the grid width fixed when reproducing samples. OpenComplex2 partitions
noise by rank, so SP1 and SP2 can produce different structures with the same
seed. See [sequence parallelism](https://github.com/ocx-lab/OpenComplex2-FlagOS/blob/0bfcd74fabc69755799ed949a94b25e0e7ea2fa7/docs/inference.md#sequence-parallelism).

For Python, launch the script with the same four processes and enter
the context on every rank. Keep all predictions inside the context.

```python
import ocdde as dde

with dde.parallel_sampler(device="flagos", sp_size=2) as sampler:
    if sampler is not None:
        engine = dde.DDE(model=sampler, num_samples=2)
        print(engine.flexibility("GAGGAG"))
```

## Prediction examples

After setting up FlagOS, use one logical device for these examples.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
ocdde --list
ocdde predict affinity --seq GAG --ligand CCO --ligand CCCO --num-samples 2
```

The short examples use synthetic inputs to check the interface. Two draws
are insufficient for a reliable ranking. Check sensitivity to the sample
count and seed before interpreting results.

```python
import ocdde as dde

engine = dde.DDE(num_samples=6)
series = engine.affinity("GAG", ["CCO", "CCCO"])
for row in series["results"]:
    print(row["rank"], row["smiles"], row["relative_score"])

size = engine.dimensions("GAGGAG")
variants = engine.stability("GAGGAG", ["A2G", "GAGAG"])
poses = engine.docking("GAGGAG", "CCO", validate=True)
targets = engine.contact_screening({"first": "GAGGAG", "second": "GAGAG"}, "CCO")
hits = engine.hit_screening("GAGGAG", ["CCO", "CCCO"])
modes = engine.binding_modes("GAGGAG", "CCO")
checks = engine.pose_validation("GAGGAG", "CCO")
shift = engine.ligand_response("GAGGAG", "CCO")
```

The first prediction loads the model. Subsequent calls on the same engine
reuse it. You can also pass `DDE(checkpoint="...")` or `DDE(model=model)`.
For a single call, use `dde.predict("flexibility", seq="GAGGAG", num_samples=2)`.

If you already use OC2, pass the loaded foundation model directly to the harness.

```python
import os

import opencomplex2 as ocsampler
from ocdde import DDE

model = ocsampler.load_model(os.environ["OCDDE_CHECKPOINT"], device="flagos")
engine = DDE(model=model, num_samples=6)
report = engine.predict("affinity", seq="GAG", ligands=["CCO", "CCCO"], include_metadata=True)
```

Pass a single-process model (`sp_size=1`) or the rank-zero sampler from
[`dde.parallel_sampler`](#sp2-on-ascend-910c). The sampling call accepts
`target`, `num_samples`, `seed` and `spread`. Tasks that adjust self-conditioning
also require the `options` keyword.
If you wrap the sampler, forward each prediction's original index, seed,
spread, grid size and `sampling_options` to preserve its
[replay settings](docs/ensembles.md#replaying-a-representative).
Keep the exact source revisions or wheel digests of both packages for replay.

Use [chunking](docs/predictions.md#execution-settings) to limit memory
use without writing a sampler wrapper. To include package
fingerprints and per-request settings, use `engine.predict(..., include_metadata=True)`
or `ocdde predict ... --include-metadata`. Use each request's
[condition and input index](docs/predictions.md#run-metadata) to match it to
the original panel. Direct task methods keep their usual return fields.

Sequences work on their own. To supply a local alignment, pass
`engine.protein_ensemble("GAGGAG", a3m="query.a3m")` or add `--a3m query.a3m`
to a single-sequence prediction. See [alignment inputs](docs/predictions.md#optional-alignments)
for panels. Exported representatives include the original sample seed, index,
spread schedule and coordinate transform for [replay](docs/ensembles.md#replaying-a-representative).
The package ships code only.

## Predictions

Each of the 20 names is both an engine method and an `ocdde predict` task. The
[prediction reference](docs/predictions.md) explains sampling, field names,
interpretation and optional settings.

| Method | Required input | Main output |
| --- | --- | --- |
| [`protein_ensemble`](docs/ensembles.md) | `seq` | Protein clusters, sample fractions and representative PDBs |
| [`rna_ensemble`](docs/ensembles.md) | `seq` | RNA clusters, sample fractions and representative PDBs |
| `flexibility` | `seq` | Protein or RNA fluctuations by residue |
| `kinase_conformation` | `seq` | KinCoRe state frequencies |
| `dimensions` | `seq` | Disordered-chain radius of gyration and P(r) |
| `pockets` | `seq` | Residue contact scores and probe-induced changes |
| [`cryptic_pockets`](docs/ensembles.md#cryptic_pockets) | `seq` | Candidate cavities, open and closed structures, area and volume |
| [`contact_screening`](docs/predictions.md#contact-consistency) | `sequences`, `ligand` | General protein ranking by contact consistency |
| `target_screening` | `sequences`, `ligand` | Kinase ranking and valid frame counts by condition |
| [`hit_screening`](docs/predictions.md#contact-consistency) | `seq`, `ligands` | Exploratory ligand ranking by contact consistency |
| [`docking`](docs/modes.md) | `seq`, `ligand` | Representative PDB and SDF pairs, optional checks |
| [`binding_modes`](docs/modes.md) | `seq`, `ligand` | Sites, mode fractions, contacts and representative complexes |
| [`pose_validation`](docs/modes.md) | `seq`, `ligand` | Per-pose geometry checks and failure counts |
| [`interaction_fingerprint`](docs/ligands.md) | `seq`, `ligand` | Interaction frequencies by residue and type |
| `affinity` | `seq`, `ligands` or `ligand` | Within-series potency ranks, geometry for a single ligand by default |
| `stability` | `seq`, `variants` | Relative native-contact stability scores and ranks |
| `binding_response` | `seq`, `variants`, `ligand` | Reference pocket support, cleft occupancy changes and ranks |
| [`ligand_response`](docs/ligands.md#ligand_response) | `seq`, `ligand` | Bound minus free fluctuations, exposure, pocket volume and displacement |
| [`ligand_comparison`](docs/ligands.md#ligand_comparison) | `seq`, `ligands` | Pairwise fingerprint similarities and shared pocket distances |
| `conformational_response` | `seq_a`, `seq_b` | Folded-chain ΔRg, ΔP(r) and structural displacement |

**Interpretation.** Default ranking scores are dimensionless. Contact
consistency measures how often poses agree. A repeatable pose can still be
incorrect. Absolute Kd, IC50 and binding free energy require separate
calibration. Cavity detection, automatic cleft selection and probe contacts
are exploratory. The two kinase tasks require a local installation of
[KinCoRe and HMMER](docs/predictions.md#kinase-setup).
The [optional trained readouts](docs/predictions.md#optional-trained-readouts)
require separate parameters. All default methods work without these add-ons.

### Command line

Use `ocdde predict` for requests that need OC2 and `ocdde analysis` for
precomputed inputs. These replace `ocdde run`. For the earlier standalone
affinity command, use `ocdde predict affinity`. In Python, migrate `dde.run`
to `dde.predict` or `dde.analysis.run` and `dde.predict_affinity` to
`engine.affinity`.

Repeat `--variant` for each variant, `--ligand` for a ligand series or
`--seq` for multiple sequences. You can also pass a JSON file or pipe a
JSON object to standard input. The command writes JSON to standard output.

```sh
ocdde predict stability --seq GAGGAG --variant A2G --variant GAGAG
ocdde predict conformational_response --seq GAGGAG --seq GAGAG
ocdde predict contact_screening --seq GAGGAG --seq GAGAG --ligand CCO
ocdde predict hit_screening --seq GAGGAG --ligand CCO --ligand CCCO
ocdde predict docking --seq GAGGAG --ligand CCO --count 2 --validate
printf '%s\n' '{"seq":"GAGGAG","ligand":"CCO","count":2}' | ocdde predict docking -
```

## Analysis without a sampler

For precomputed inputs, install `python -m pip install .`.
Use `ocdde analysis --list` to see the 24 offline analyses. They cover
reference recovery, landscape comparisons, ontology statistics, classifier
features and other numerical readouts. No model or checkpoint is needed.

```python
from ocdde import analysis

matches = analysis.pose_recovery([[0.5, 4.0], [3.2, 1.2]])
print(matches["distinct_matches"])
```

```sh
printf '%s\n' '{"rmsd":[[0.5,4.0],[3.2,1.2]]}' | ocdde analysis poses -
```

See the [analysis reference](docs/tasks.md) for array shapes, JSON fields
and examples that combine `dde.sample` with `dde.analysis`. Use `dde.TASKS`
for the prediction catalogue and `dde.analysis.TASKS` for offline tasks.

## Affinity scoring

Use one linear protein with standard one-letter amino acid codes. Each ligand
must have a distinct parent molecule. Give an explicit stereoisomer when known.
Supply one ASCII SMILES per ligand without whitespace or trailing names.
Atom map numbers do not distinguish parent molecules or determine
stereochemistry. Results retain the original input SMILES.
For salts, the sampler sees the full SMILES and scoring uses the largest
connected heavy-atom fragment. A tie for largest fragment raises an error.
Supported parent elements are B, C, N, O, F, Si, P, S, Cl, Se, Br and I.

1. Sample each complex with the same number of frames and the `low` spread.
   The random stream for each ligand depends on the seed and its canonical
   parent SMILES. Process one frame at a time and retain only observables.
2. Pool all ligands equally, including the one being scored. For each pose,
   measure contact with the shared pocket, chemically matched ligand contact
   and steric clearance. The shared pocket weights each residue by its mean
   contact across the pool. DDE uses accurate summation for the profile
   and pocket dot products so array layout and frame order do not split
   ties. Results follow the input ligand order.
3. Set one bit per measure when its value strictly exceeds the pooled
   two-thirds quantile. This gives eight states. Smooth the ligand and mean
   reference occupancies with the same Hamming-distance kernel, using unit
   decay and a mixing weight of 1/8.
4. Average `P_ligand / P_reference - 1` after smoothing over states 011,
   101, 110 and 111. Each meets at least two criteria. The four weights are
   fixed and equal.

Scoring uses the sampler's unrounded coordinates and heavy-atom order.
RDKit assigns atom types from the supplied molecular graph.

## Test

The offline tests use synthetic inputs and require no checkpoint or sampler.

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The additional `tests/test_opencomplex2.py` checks run when OpenComplex2 is
installed. They exercise its public types and call signatures with synthetic
coordinates. No weights or database downloads are needed.

## License

[Apache-2.0](LICENSE). Copyright 2026 The OpenComplex Team.
