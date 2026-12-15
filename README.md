# OCDDE

**[Powered by FlagOS](https://flagos.io/)**

This repository provides the **OCDDE (DDE)** task harness for NPUs. It uses
[OpenComplex2-FlagOS](https://github.com/ocx-lab/OpenComplex2-FlagOS),
the FlagOS implementation of the OpenComplex2 (OC2) foundation model.

Give DDE a sequence, ligand SMILES or a set of variants. DDE requests
structural samples from OpenComplex2-FlagOS, applies the filters for each
task and computes the requested scores or rankings. Use `ocdde.analysis`
to work directly with existing coordinates, features or annotations.

For CPU or CUDA inference, use [ocdde](https://github.com/ocx-lab/ocdde).
Both repositories install the `ocdde` package, so use separate Python
environments if you need both.

## Ascend 910C with FlagOS

Clone the harness with its pinned OpenComplex2-FlagOS submodule.

```bash
git clone --recurse-submodules https://github.com/ocx-lab/ocdde_npu.git
cd ocdde_npu
# After updating an existing checkout, run git submodule update --init --recursive
```

On the compute node, prepare the AArch64 Python, CANN, Torch-FL and FlagCX
environment described in the [FlagOS installation guide](https://github.com/ocx-lab/OpenComplex2-FlagOS/blob/a2f346ba4e0a38429ae9f89cde28afefb823cff5/docs/flagos.md).
Use a clean environment with only one device plugin. Build the bundled
AscendC kernels before installing the local sampler.

```bash
source /usr/local/Ascend/cann/set_env.sh
source OpenComplex2-FlagOS/tools/ascend/activate.sh
(cd OpenComplex2-FlagOS && python tools/ascend/build.py --soc Ascend910_9382 --jobs 8)
python -m pip install './OpenComplex2-FlagOS[ligands]' '.[sampler]'
export ASCEND_RT_VISIBLE_DEVICES=0
export OCDDE_CHECKPOINT=/path/to/oc2_params.pt
ocdde predict flexibility --seq GAGGAG --device flagos --num-samples 2
```

Repeat the two environment setup commands and exports in new shells.
Choose an idle logical device. This example uses one process and one logical
device (SP1). In Python use `dde.DDE(device="flagos", num_samples=2)`.
The CLI and Python API default to `flagos`. AscendC kernels are precompiled, with
`torch.compile` disabled. Keep weights outside the checkout.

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
indexed sampling request. The same `--sp-size 2` option works with the
legacy affinity CLI and sequence-based `ocdde run` requests.

Keep the grid width fixed when reproducing samples. OpenComplex2 partitions
noise by rank, so SP1 and SP2 can produce different structures with the same
seed. See [sequence parallelism](https://github.com/ocx-lab/OpenComplex2-FlagOS/blob/a2f346ba4e0a38429ae9f89cde28afefb823cff5/docs/inference.md#sequence-parallelism).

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
The sampler extra includes scikit-learn for clustering. Install the pinned
submodule in the same command to select the FlagOS build of `opencomplex2`.
The adapter prefers `opencomplex2` and supports the legacy `opencomplex` name.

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

For precomputed inputs, install `python -m pip install '.[analysis]'`.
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

See the [analysis and compatibility reference](docs/tasks.md) for array shapes
and JSON fields. Earlier `dde.run`, `ocdde run`, `dde.predict_affinity` and
`ocdde --sequence ... --ligand ...` calls are still available. The public
prediction catalogue is now `dde.TASKS`. Use `dde.analysis.TASKS` for offline
inputs.

## Affinity scoring

Use one linear protein with standard one-letter amino acid codes. Each ligand
must have a distinct parent molecule. Give an explicit stereoisomer when known.
For salts, the sampler sees the full SMILES and scoring uses the largest
connected heavy-atom fragment. A tie for largest fragment raises an error.
Supported parent elements are B, C, N, O, F, Si, P, S, Cl, Se, Br and I.

1. Sample each complex with the same number of frames and the `low` spread.
   The random stream for each ligand depends on the seed and its canonical
   parent SMILES. Process one frame at a time and retain only observables.
2. Pool all ligands equally, including the one being scored. For each pose,
   measure contact with the shared pocket, chemically matched ligand contact
   and steric clearance. The shared pocket weights each residue by its mean
   contact across the pool.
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

## License

[Apache-2.0](LICENSE). Copyright 2026 The OpenComplex Team.
