# The Answer Key Is a Variable

**Measuring What a Machine-Made Reference Costs When Scoring Vision-Language Scenario Labels on nuScenes**

Syed Ali Raza Kazmi · ECE Engineering School, Paris, France · [syedaliraza.kazmi@edu.ece.fr](mailto:syedaliraza.kazmi@edu.ece.fr) · 2026

**[Paper (PDF)](answer-key-is-a-variable.pdf)** · [Findings](FINDINGS.md) · [Method](METHOD.md) · [Reproducing](REPRODUCING.md)

---

## In one paragraph

Vision-language models (VLMs) are increasingly proposed as automatic annotators for
driving scenario databases. Their accuracy is reported against a *reference*, an answer
key, and for driving data that answer key is rarely written by people: it is computed
from the logs by rules someone chose. This paper treats the answer key itself as the
experimental variable. It builds a deterministic, fully traceable reference of **37
scenario tags for all 34,149 keyframes of nuScenes**, scores **Qwen2.5-VL 7B** against
it, and then **holds the model's answers fixed while changing only the reference**.
Every change in score is therefore caused by the reference alone.

## Headline results

| | |
|---|---|
| **0.303 → 0.524** | Macro F1 of the *same* model answers on six tags, changing only the reference |
| **0.095** | Shift caused by a reference with no errors at all, only a different definition |
| **0.059** | Gain from chain-of-thought prompting, the only significant improvement among six input conditions |
| **0.142 to 0.871** | Traffic light F1 across 21 corridor sizes, a parameter no annotator ever sees |
| **81%** | Share of an apparent nuScenes to BDD100K gap closed by fixing the reference's spatial scope |
| **0 of 6** | Motion tags the model detects from five consecutive frames |

**The conclusion:** a score for automatic scenario labels is incomplete without the
definition of the reference it was measured against, and the spatial region each tag
describes belongs in that definition.

---

## The system

![System architecture](paper/figures/architecture.png)

Four derivations turn the nuScenes logs (ego poses, the HD map and the 3D boxes) into a
deterministic reference with no new human annotation. The same logs are rendered into six
different inputs for the model. Scoring compares the model's answers with the reference
and, with the answers held fixed, with alternative references, including human labels on
BDD100K.

## What each tag looks at

![Tag scopes](paper/figures/scopes.png)

Every tag states the region it describes. Map tags test a corridor ahead, object tags test
the front camera's field of view, and interaction tags test agents in every direction. All
regions are drawn at true scale in the vehicle's own frame.

## Result 1: the reference moves the score

![Reference cost](paper/figures/reference_cost.png)

The same 628 model answers scored against three alternative references (open circles) and
the deterministic reference (filled). Only the reference changes along each row.

| Alternative reference | Tags | Alternative | Deterministic | From definition | From errors |
|---|---:|---:|---:|---:|---:|
| Presence | 6 | 0.303 | 0.524 | 0.067 | 0.153 |
| Gated | 6 | 0.439 | 0.524 | 0.034 | 0.050 |
| Four-tag | 4 | 0.638 | 0.733 | **0.095** | 0.000 |

The four-tag reference contains **no errors**, yet replacing it still moves macro F1 by
0.095. The effect also has no fixed sign: one tag that is true on 99.7% of frames
*flatters* the model, so a weaker reference cannot be assumed to underestimate it.

## Result 2: one parameter can move a tag across the F1 scale

![Corridor sweep](paper/figures/sweep.png)

The corridor that defines "ahead" was varied over 7 lengths and 3 widths with the model's
answers fixed. Three tags barely move (under 0.07). The traffic light tag runs from
**0.142 to 0.871**.

## Result 3: most of a "domain gap" was a definition gap

| Data | Reference scope | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| nuScenes | Corridor 30 m × 8 m | 0.540 | 0.889 | 0.672 |
| nuScenes | Camera view, 50 m | 0.840 | 0.896 | **0.867** |
| BDD100K | Human box, whole image | 0.897 | 0.929 | 0.912 |

The same model looks far worse on nuScenes than on BDD100K. Rescoring the *same* nuScenes
predictions against a reference limited to what the camera can see closes **81% of the
gap** without changing a single prediction. Of the 109 false positives under the corridor
reference, 82 have a mapped traffic light in the camera's view within 50 m.

## Result 4: with the reference fixed, what the model can do

![Input conditions](paper/figures/conditions.png)

| Condition | Macro F1 | Δ macro [95% CI] | Micro F1 |
|---|---:|---|---:|
| Front camera | 0.389 | | 0.607 |
| Chain of thought | 0.448 | **+0.059** [+0.043, +0.075] | 0.639 |
| Camera + drawn BEV | 0.375 | −0.014 [−0.022, −0.005] | 0.610 |
| Five frames | 0.363 | −0.026 [−0.040, −0.013] | 0.611 |
| Drawn BEV | 0.272 | −0.118 [−0.136, −0.098] | 0.501 |
| Written BEV | 0.244 | −0.145 [−0.159, −0.127] | 0.502 |

Intervals come from a paired bootstrap over whole scenes, Holm-corrected. The model earns
its place on **what the camera shows**: visible objects reach 0.620 against a 0.312
baseline. Map context falls *below* its majority baseline, and motion is not recovered
even from five frames.

![Per-tag heatmap](paper/figures/per_tag.png)

## What nuScenes contains

![Dataset](paper/figures/dataset.png)

Measuring the whole dataset with the reference shows that going straight covers 83.7% of
keyframes, U-turns 0.24%, and that **no keyframe reaches 70 km/h**. Highway merges and
parallel parking cannot be evaluated on nuScenes at all.

## Examples

![Examples](paper/figures/examples.png)

(a) A left turn that the 20 s pose history establishes but a single frame cannot show.
(b) A traffic light visible in the image but outside the corridor the reference tests.
Under a camera-view reference, the model's "yes" is correct.

---

## Repository contents

```
answer-key-is-a-variable.pdf   the paper (14 pages, IEEE two-column)
FINDINGS.md                    every finding with its numbers and figure
METHOD.md                      the reference, the experiment and the statistics, with equations
CITATION.cff                   citation metadata
REPRODUCING.md                 setup, data, and how to rebuild every result and the paper
ARCHITECTURE.md                how the code fits together and where the data flows
REFERENCES.md                  annotated bibliography
LICENSE, LICENSE-CODE          CC BY 4.0 for the paper, MIT for the code
paper/
  main.tex                     LaTeX source
  refs.bib                     bibliography
  numbers.tex                  generated counts used in the text
  tables/                      generated tables (tag list, parameters, data, models)
  figures/                     all ten figures
scenario_reference/            the pipeline: reference, rendering, model runs, scoring, figures
  paper.py                     builds every figure, table and count of the paper
tests/                         331 plain-assert checks, one file per module
outputs/                       the frozen label schema, scored tables, figures
  predictions/                 raw model answers, one JSON object per frame, per condition
scripts/                       data fetching utilities
app.py                         a small demonstrator over the precomputed results
```

## Building the PDF

```bash
./venv/bin/python -m scenario_reference.paper   # regenerate figures, tables and counts
cd paper && tectonic main.tex                    # or: latexmk -pdf main.tex
```

The first step is optional: the generated figures and tables are committed.

## Reproducing the numbers

Everything is in this repository: the pipeline that derives the reference
(`scenario_reference/`), the raw model answers for every condition (`outputs/predictions/`),
every scored table (`outputs/`) and the generator for every figure and table of the paper
(`scenario_reference/paper.py`). Because the model answers are included, every number can be
recomputed without a GPU. [REPRODUCING.md](REPRODUCING.md) gives the setup, and
[ARCHITECTURE.md](ARCHITECTURE.md) explains how the code fits together. nuScenes and BDD100K
are available from their authors under their own licences.

## Citation

```bibtex
@misc{kazmi2026answerkey,
  author = {Kazmi, Syed Ali Raza},
  title  = {The Answer Key Is a Variable: Measuring What a Machine-Made Reference
            Costs When Scoring Vision-Language Scenario Labels on nuScenes},
  year   = {2026},
  note   = {ECE Engineering School, Paris, France}
}
```

## License

Copyright (c) 2026 Syed Ali Raza Kazmi.

- The paper, its figures, tables and documentation: [CC BY 4.0](LICENSE).
- The code (`scenario_reference/`, `tests/`, `scripts/`, `app.py`): [MIT](LICENSE-CODE).
