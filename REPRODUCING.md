# Reproducing the paper

Everything needed to regenerate the reference, score the model and rebuild every figure and
table of [the paper](answer-key-is-a-variable.pdf). The raw model answers for every
condition are included, so every published number can be recomputed **without a GPU**.

## Repository layout

```
scenario_reference/      the pipeline package; the app and tests only import from here
  data.py                nuScenes loading, paths, split helpers, inference bundles
  groundtruth.py         the deterministic labeller: kinematics, manoeuvres, map, objects
  bev.py                 bird's eye view rendering and the symbolic scene description
  vlm.py                 model backends (MLX locally, Transformers on a T4)
  prompts.py             every prompt, in one registry
  evaluation.py          per-tag precision, recall, F1, baselines, bootstrap, significance
  figures.py             every published figure
  storyboard.py          scene to timed event sequence, and its evaluation
  scenario.py            structured scenario description and OpenSCENARIO export
  bdd100k.py             BDD100K subset, signage labels, cross-dataset comparison
  signage.py             traffic-light presence on the nuScenes map
  nuscenes_qa.py         external validation against NuScenes-QA
  simulation.py          MetaDrive and ScenarioNet instantiation check
  paper.py               every figure, table and count of the paper
tests/                   plain-assert checks, one file per module, no framework
scripts/                 data fetching and inspection utilities
outputs/                 figures, scored tables, model predictions, the frozen schema
  predictions/           raw model output, one JSON object per frame, per condition
paper/                   the paper: LaTeX source, figures, tables
app.py                   Streamlit demonstrator over precomputed artifacts (no GPU, no devkit)
```

[`ARCHITECTURE.md`](ARCHITECTURE.md) describes how these fit together and where the data
flows. [`REFERENCES.md`](REFERENCES.md) is the annotated bibliography.

## Getting started

### Environments

Three virtual environments, because their dependency sets genuinely conflict.

```bash
python3 -m venv venv         && ./venv/bin/pip install -r requirements.txt
python3 -m venv venv-mlx     && ./venv-mlx/bin/pip install -r requirements-mlx.txt
python3.11 -m venv venv-sim  && ./venv-sim/bin/pip install -r requirements-sim.txt
```

* `venv` runs everything touching the nuScenes devkit, parquet or shapely. **`numpy<2` is
  mandatory**: the devkit breaks on 2.x.
* `venv-mlx` runs local VLM iteration on Apple silicon. `mlx-vlm` requires `numpy>=2`, which
  is why it cannot share the first environment.
* `venv-sim` (Python 3.11) runs `scenario_reference/simulation.py` and nothing else. MetaDrive releases after
  0.2.6.0 declare `requires_python <3.12`.

`scenario_reference/vlm.py` and `scenario_reference/prompts.py` are kept free of numpy so both model environments can
import them.

### Data

nuScenes requires registration and is not redistributed here.

```bash
# 1. register at nuscenes.org, then place the archives under data/
#    v1.0-mini.tgz, v1.0-trainval_meta.tgz, nuScenes-map-expansion-v1.3.zip
# 2. fetch the CAM_FRONT keyframe images for trainval (4.8 GB)
./scripts/fetch_camera_images.sh
```

Only CAM_FRONT keyframes are needed; every other channel stays metadata only.

### Build the ground truth

```bash
./venv/bin/python -c "import scenario_reference.groundtruth as G; print(G.build_ground_truth('trainval'))"
```

`build_ground_truth` regenerates every cached table for one split in dependency order, loading
the devkit exactly once. Almost all of the cost is that single 46 to 58 s JSON parse; the
arithmetic is seconds. Tables are cached to `outputs/*.parquet` and the call returns its own
timings. `label_schema.json` is deliberately **not** rebuilt: it is frozen, and an accidental
rebuild is precisely what must not happen.

Destinations are relative, so you can regenerate into a scratch directory and diff against
the shipped tables before anything is overwritten.

### Run the tests

```bash
for t in tests/test_*.py; do ./venv/bin/python "$t" || break; done
```

Plain asserts, no framework: synthetic inputs with analytically known answers plus one
regression test per known failure mode. Tests that need the dataset or cached tables skip
cleanly when those are absent.

### The demonstrator

```bash
./venv/bin/streamlit run app.py
```

Reads only precomputed artifacts: no GPU, no devkit parse.

## Reproducing the results tables

| Result | Artifact | Produced by |
|---|---|---|
| Ground truth, all 34,149 keyframes | `outputs/ground_truth.parquet` | `scenario_reference/groundtruth.py` |
| Frozen label schema | `outputs/label_schema.json` | `scenario_reference/groundtruth.py` |
| Coverage report | `outputs/coverage_report.json` | `scenario_reference/groundtruth.py` |
| Per tag F1, all six conditions | `outputs/condition_f1.csv` | `scenario_reference/evaluation.py` |
| Per family comparison | `outputs/family_conditions.csv` | `scenario_reference/evaluation.py` |
| Reference swap decomposition | `outputs/reference_cost_decomposition.csv` | `scenario_reference/evaluation.py` |
| Significance, cluster bootstrap | `outputs/significance.csv` | `scenario_reference/evaluation.py` |
| Alternative baselines and MCC | `outputs/alternative_baselines.csv` | `scenario_reference/evaluation.py` |
| Model sensitivity slice | `outputs/model_comparison.csv` | `scenario_reference/evaluation.py` |
| Storyboard segmentation | `outputs/segmentation.csv` | `scenario_reference/storyboard.py` |
| Simulator instantiation | `outputs/simulation_instantiation.csv` | `scenario_reference/simulation.py` |
| BDD100K signage | `outputs/predictions/bdd_signage_scores.txt` | `scenario_reference/bdd100k.py` |
| Cross dataset comparison | `outputs/cross_dataset.csv` | `scenario_reference/bdd100k.py` |

Raw model predictions for every condition are in `outputs/predictions/`, one JSON object per
frame, so every number above can be recomputed without a GPU.

### Inference

Model runs use `scenario_reference.vlm.run_batch`, which checkpoints every frame to an
append-only JSONL and resumes after an interruption. For a remote GPU (a free T4 is enough),
`scenario_reference.data.build_inference_bundle` packs exactly the images, schema, prompts
and code a run needs into one archive; extract it on the GPU host and call `run_batch` with
the `TransformersBackend`. Locally on Apple silicon, the `MLXBackend` in `./venv-mlx` runs
the same prompts with a smaller model for iteration.

## Rebuilding the paper

```bash
./venv/bin/python -m scenario_reference.paper     # figures, tables and counts
cd paper && tectonic main.tex                      # or: latexmk -pdf main.tex
```

`build_paper()` rewrites `paper/figures/`, `paper/tables/` and `paper/numbers.tex` from the
cached outputs, so no number in the paper is typed by hand. It needs the ground truth cache
(above), the written bird's-eye view descriptions (`scenario_reference.bev`) and the
nuScenes mini split, which the manoeuvre events figure is drawn from.

## What this pipeline cannot do

Stated plainly, because a pipeline whose limits are not published is not auditable.

* **Signage is not derivable from nuScenes.** It ships no traffic sign or traffic light
  annotations, and the map's `traffic_light` layer gives position but never state. This is
  why BDD100K enters the study at all.
* **Deterministic is not the same as objective.** Every threshold is a researcher choice.
  Each one is reported with a sensitivity sweep, and one parameter turned out inert across
  its whole plausible range, which is worth knowing and worth saying.
* **One tag did not clear the validation bar.** `lane_change` is carried at a precision
  operating point with a measured 59% event recall, and is reported as the weakest of the 37.
* **Frustum membership knows nothing about occlusion.** A box inside the camera frustum is
  counted as visible whether or not something stands in front of it.
* **Human scene descriptions are 360 degree, 20 second aggregates.** Over all 850 scenes the
  reference finds 94.6% of the left turns, 92.5% of the right turns and 90.6% of the waits or
  stops they name, but they omit most manoeuvres, so this cannot reveal false detections. They
  cannot validate per frame object labels at all; the mismatch reaches a factor of 12.
* **The scenario description is logical, not concrete.** Replayed in MetaDrive it fixes the
  sequence of manoeuvres but not the trajectory; position error over ten scenes ranges from
  0.5 m to 84.1 m.

## Data and model attribution

This work rests on resources others chose to release openly, under their own licences.

* **nuScenes**, Motional. Non commercial licence; registration required.
  <https://www.nuscenes.org>
* **BDD100K**, Berkeley DeepDrive. <https://bdd-data.berkeley.edu>
* **NuScenes-QA**, used for external validation only.
* **Qwen2.5-VL-7B-Instruct** and **Qwen3-VL-8B-Instruct**, Alibaba, Apache 2.0.
* **MetaDrive** and **ScenarioNet**, for the instantiation check.
* Inference ran on free T4 GPU sessions.

No dataset is redistributed in this repository. `outputs/` contains derived labels, scored
tables, model predictions and figures only.

