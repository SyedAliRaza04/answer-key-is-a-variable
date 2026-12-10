# Findings

Every number below is taken from the paper and traces to a result table in [`outputs/`](outputs/), each written by the code in
[`scenario_reference/`](scenario_reference/).
Section numbers refer to [the paper](answer-key-is-a-variable.pdf).

All model results use **Qwen2.5-VL 7B**, quantised to 4 bits, on **628 keyframes from 139
nuScenes scenes**, unless stated otherwise. F1 is averaged two ways: **macro** (the mean of
per-tag F1, so every tag counts equally) and **micro** (pooled counts, so common tags
dominate). [METHOD.md](METHOD.md) defines both.

---

## 1. Changing only the reference moves the score more than changing the input

*Paper Section V-A, Table VI, Fig. 6.*

The 628 answers of the front camera condition were kept fixed and scored against four
references: the deterministic one built here and three alternatives reimplemented from
their stated rules over the same nuScenes annotations.

| Alternative reference | What it does | Tags | Alt. | Det. | From definition | From errors |
|---|---|---:|---:|---:|---:|---:|
| Presence | a tag is true if its category is annotated anywhere, 360 degrees | 6 | 0.303 | 0.524 | 0.067 | 0.153 |
| Gated | presence within 15 to 40 m; "following" looks north or south on the map | 6 | 0.439 | 0.524 | 0.034 | 0.050 |
| Four-tag | four presence rules, none fixed at one value | 4 | 0.638 | 0.733 | 0.095 | 0.000 |

A tag of an alternative reference counts as an **error** when it contradicts its own
stated rule, for example a tag fixed at false on every frame. The change in macro F1 splits
exactly into the part from erroneous tags and the part from definition alone.

**What it shows.**
- Errors dominate where they exist: a tag fixed at false scores zero whatever the model
  says. The lead vehicle tag moves from 0.000 to 0.711 for that reason alone.
- **A reference with no errors still moves macro F1 by 0.095.** That is the same order as
  the 0.059 gained from chain-of-thought prompting, the best intervention tested.
- **The direction is not fixed.** Construction objects gain 0.235 and pedestrians 0.145
  under the camera-scoped reference, because the presence reference also counts objects
  behind the vehicle. The "following" tag goes the other way: under the four-tag rule it is
  true on 99.7% of frames, so it rewards a model that always says yes (0.732 against 0.711).

![Reference cost](paper/figures/reference_cost.png)

## 2. A parameter nobody sees can move a tag across most of the F1 scale

*Paper Section V-A, Fig. 7.*

The four "ahead" tags test a corridor in front of the vehicle, 30 m long and 8 m wide. The
corridor was varied over seven lengths (10 to 70 m) and three widths (4, 8 and 16 m) with
the model's answers fixed.

- Intersection ahead, stop line ahead and pedestrian crossing ahead each move by **less
  than 0.07** across all 21 sizes.
- **Traffic light ahead runs from 0.142 to 0.871**, a range of 0.729 on one tag. At the
  adopted size it scores 0.672, 0.199 below its peak.

![Corridor sweep](paper/figures/sweep.png)

## 3. Most of an apparent cross-dataset gap is a difference in spatial scope

*Paper Section V-B, Table VII, Fig. 10b.*

On nuScenes the model scores 0.672 on traffic lights; on 450 uniformly sampled BDD100K
validation images, scored against human boxes, it scores 0.912. The nuScenes reference
asks about a mapped light *in a corridor ahead*; the BDD100K label asks about a light
*anywhere in the image*.

| Data | Reference scope | Prevalence | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| nuScenes | Corridor, 30 m × 8 m | 0.229 | 0.540 | 0.889 | 0.672 |
| nuScenes | Camera view, 50 m | 0.354 | 0.840 | 0.896 | 0.867 |
| BDD100K | Human box, whole image | 0.560 | 0.897 | 0.929 | 0.912 |

- Rescoring the **same predictions** against a camera-view reference closes
  (0.867 − 0.672) / (0.912 − 0.672) = **81% of the gap**.
- Almost all of it is precision (+0.300); recall moves by 0.008.
- Of 109 false positives under the corridor reference, **82** have a mapped light in view
  within 50 m and **105** have one in view at any distance. The model was largely reporting
  lights it could see.
- The remaining 19% is not attributed to the model: occlusion, correlation between frames
  and a different prevalence (22.9% against 56.0%) still separate the rows.

## 4. With the reference fixed: chain of thought helps, bird's-eye views hurt

*Paper Section V-C, Table VIII, Fig. 8.*

Six input conditions were run on the same 628 keyframes and compared in pairs with the
front camera, using a bootstrap over whole scenes with Holm correction.

| Condition | Macro F1 | Δ macro [95% CI] | Micro F1 | Δ micro |
|---|---:|---|---:|---:|
| Front camera | 0.389 | | 0.607 | |
| Chain of thought | 0.448 | +0.059 [+0.043, +0.075] | 0.639 | +0.033 |
| Camera + drawn BEV | 0.375 | −0.014 [−0.022, −0.005] | 0.610 | n.s. |
| Five frames | 0.363 | −0.026 [−0.040, −0.013] | 0.611 | n.s. |
| Drawn BEV | 0.272 | −0.118 [−0.136, −0.098] | 0.501 | −0.105 |
| Written BEV | 0.244 | −0.145 [−0.159, −0.127] | 0.502 | −0.104 |

- **Chain of thought is the only significant improvement**, and the best condition in
  every tag family.
- **A bird's-eye view, drawn or written as text, lowers the score** under both averages.
- **Five frames do not supply motion.** None of the six motion tags (accelerating,
  decelerating, U-turn, lane change, cut-in, lead braking) gets a correct detection, and
  the turn tags fall to zero.
- **The averages disagree on the ranking.** The camera is second of six under macro F1 and
  fourth under micro F1, so both are reported.

![Input conditions](paper/figures/conditions.png)

## 5. The model's contribution is what the camera shows

*Paper Sections V-C and VI, Fig. 9.*

| Family | Tags | Camera | Chain of thought | Majority baseline |
|---|---:|---:|---:|---:|
| Visible objects | 13 | **0.620** | 0.675 | 0.312 |
| Map context | 8 | 0.342 | 0.436 | 0.535 |
| Ego manoeuvre | 9 | 0.187 | 0.200 | 0.093 |
| Interaction | 4 | 0.190 | 0.298 | 0.167 |

Macro F1 within each family over the 34 compared tags.

- Objects in view are where the model beats its baseline.
- Map context falls **below** its majority baseline: a pedestrian crossing ahead scores
  0.04 against 0.70, a stop line ahead 0.01 against 0.86.
- Chain of thought helps most where a short inference is needed: stationary rises from
  0.03 to 0.48 and pedestrian crossing the path from 0.00 to 0.42.
- The written bird's-eye view scores highly on objects it names (pedestrian 0.93, barrier
  0.92) and fails on states it does not carry (parked vehicle 0.04).

**Implication:** compute geometry and motion from the logs, where they are exact and
traceable; ask the model about appearance; and score it only there.

![Per-tag heatmap](paper/figures/per_tag.png)

## 6. A newer model changes the level, not the pattern

*Paper Section V-C, Table IX.* First 150 keyframes of the subset (30 scenes, not a random
sample).

| Family | Tags | Baseline | Qwen2.5-VL 7B | Qwen3-VL 8B |
|---|---:|---:|---:|---:|
| Ego manoeuvre | 9 | 0.089 | 0.173 | 0.186 |
| Map context | 8 | 0.537 | 0.341 | 0.476 |
| Visible objects | 13 | 0.363 | 0.576 | 0.682 |
| Interaction | 4 | 0.183 | 0.178 | 0.371 |
| **All** | **34** | **0.310** | **0.367** | **0.466** |

The newer model is better on 17 tags, worse on 9 and tied on 8. Accelerating,
decelerating, U-turn, lane change and cut-in still receive no correct detection from
either model. A change of model moves macro F1 by about 0.10, the same order as a change of
reference definition.

## 7. What nuScenes actually contains

*Paper Section III-G, Fig. 4, Table V.*

- Going straight holds on **83.7%** of keyframes; cruising on 47.9%.
- The rarest scored tags are U-turn (**0.24%**), lane change (1.61%) and a braking lead
  vehicle (1.89%).
- A roundabout is traversed in **2 of 850 scenes**.
- **No keyframe reaches 70 km/h**; the fastest is 66.7 km/h. There is no highway driving
  and no parallel parking, so those scenarios cannot be evaluated on this dataset at all.

![Dataset](paper/figures/dataset.png)

## 8. The reference is checked, not assumed

*Paper Section III-F.*

- Against nuScenes' own scene descriptions, the reference detects a named left turn in
  **87 of 92** scenes, a right turn in **111 of 120** and a wait or stop in **154 of 170**.
  Descriptions omit most manoeuvres, so this measures recall only.
- **15 relations** that follow from the definitions hold on all 34,149 keyframes.
- **331 automated checks** run with the pipeline, including physical bounds (no speed above
  35 m/s, no deceleration beyond 6 m/s², no yaw rate beyond 90 deg/s) and exclusivity (one
  steering and one speed label per keyframe).

## 9. Frames from one scene are not independent

*Paper Section IV-E.*

The intraclass correlation of per-frame accuracy within a scene is **0.517**. With 4.5
keyframes per scene, the design effect is 2.81: the 628 keyframes carry as much information
as about **224 independent ones**. Intervals that resample whole scenes are 1.88 times wider
than intervals that treat frames as independent.

---

## What a score against a machine-made reference should report

From the measurements above, the paper proposes that every such score carry:

1. **The rule behind each tag**, with the region it describes and its parameters.
2. **Each tag's prevalence** on the scored frames and its majority baseline.
3. **Both macro and micro averages.**
4. **Intervals that resample the unit the data was collected in**, with the design effect.
5. **The score under a second reasonable definition**, where one exists, as a bound on how
   much of the result belongs to the reference.

## Limitations

- **No person checked the reference.** Thresholds were set by measurement and their
  sensitivity is reported, but the swap shows how much definitions matter, not which
  definition is right.
- **One open-weight model family**, 4-bit, on a free GPU. Larger models may score higher.
  The reference effect is measured at fixed outputs, but its size in F1 depends on where
  the model's errors fall.
- **Narrow evidence.** One of six cameras; about 224 effective frames; the rarest scored
  tag has 36 positives. Comparisons between families and conditions are findings; rankings
  of single tags are indicative only. The cross-dataset result rests on one tag and 450
  images.
