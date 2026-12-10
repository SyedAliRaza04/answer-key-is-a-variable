# How the study works

This page explains what the paper built and how it measured, in the order of the paper's
Sections III and IV. The full equations, the complete tag table and Algorithm 1 are in
[the paper](answer-key-is-a-variable.pdf).

---

## The question

A score for an automatic annotator has two unknowns: the model and the reference it is
scored against. Usually only the model is studied. This study holds the **model's answers
fixed** and changes **only the reference**, so any change in score belongs to the
reference.

That needs three things:

1. a reference that is fully specified and traceable, so it can be changed one rule at a time;
2. a model whose answers are recorded once and never rerun;
3. statistics that respect how the data was collected.

---

## Part 1: a deterministic reference for nuScenes

The reference assigns **37 binary tags** to every one of the **34,149 keyframes** of
nuScenes trainval, using only ego poses, the HD map and the annotated 3D boxes. No person
labels anything. All definitions, scopes, parameters and prevalences live in one schema,
fixed before any model was run, and every derived table carries provenance columns so
each label can be traced back to the sensor data.

| Family | Tags | Source | Region the tag describes |
|---|---:|---|---|
| Ego manoeuvre | 9 | Ego poses | The vehicle itself |
| Map context | 11 | Map and ego pose | Map position (7); corridor ahead (4) |
| Visible objects | 13 | 3D boxes | Front camera field of view |
| Interaction | 4 | 3D boxes, tracks | 360 degrees around the vehicle |

Tags with fewer than 30 positives in the whole split are kept as consistency checks and
not scored, leaving **35 scorable tags**.

### Three design rules

1. **Every tag states its scope**, the region it describes (figure below). Object tags are
   limited to the front camera, because that is the image the model receives.
2. **Behaviour is detected as events over time**, not from single instants. A keyframe
   takes the label of the event it falls in.
3. **Every threshold is measured before it is used**, and its sensitivity is reported.

![Tag scopes](paper/figures/scopes.png)

### Frames

Every agent is moved into the ego frame ($x$ forward, $y$ left). Both position and
velocity are rotated:

$$
\mathbf{p}^{e}_i = R(-\psi_e)\,(\mathbf{p}_i - \mathbf{p}_e), \qquad
\mathbf{v}^{e}_i = R(-\psi_e)\,\mathbf{v}_i
$$

The velocity is the agent's own ground velocity, not relative to the ego vehicle, so a
parked car stays stationary in the ego frame even while the ego vehicle turns.

### Ego manoeuvres

Ego poses arrive at about 154 Hz but irregularly (gaps from 2 µs to 49 ms). They are
resampled onto a uniform 50 Hz grid that never extends past the last real pose, smoothed
with a second-order Savitzky-Golay filter over 0.2 s, and differentiated:

$$
v = \left\lVert \tfrac{d}{dt}\,\mathcal{S}_{0.2}(\mathbf{p}) \right\rVert, \qquad
\omega = \tfrac{d}{dt}\,\mathcal{S}_{0.2}(\psi), \qquad
a_T = \tfrac{d}{dt}\,\mathcal{S}_{1.5}(v)
$$

The trend acceleration $a_T$ smooths speed over 1.5 s first, because the raw second
derivative changes sign several times a second.

**Event detection** uses hysteresis: an event opens when $|s|$ exceeds an entry threshold,
its edges run back to where $|s|$ crosses a lower exit threshold, it must last at least
0.5 s, and same-sign events less than 0.5 s apart are merged.

| Signal | Entry | Exit | Then |
|---|---|---|---|
| Yaw rate $\omega$ | 4 deg/s | 1.5 deg/s | net heading change under 15° is no event; 150° or more is a U-turn; otherwise left or right by sign |
| Trend acceleration $a_T$ | 0.6 m/s² | 0.25 m/s² | speed must change by at least 1.5 m/s; never inside a stop |
| Speed $v$ | below 0.5 m/s for at least 1 s | | stationary |

Events are used rather than a fixed window because 68% of turns outlast a 4 s window, and
no 4 s window in the dataset holds more than 114° of heading change, so a U-turn could
never be seen from one.

**Lane changes** come from the map's directed lane centrelines, not from yaw. Two
detectors, each tuned for precision, are combined by union: a switch of lane to a parallel
one 1.8 to 7 m to the side, or settling within 0.9 m of one centreline and then of an
adjacent one within 8 s.

![Manoeuvre events](paper/figures/events.png)

### Map context

Seven tags ask which map layer the vehicle stands on (a point-in-polygon query on a spatial
index). Four ask what lies ahead: a feature is ahead when its polygon meets the corridor

$$
C(L, W) = \{(x, y) : 0 \le x \le L,\ |y| \le W/2\}, \qquad L = 30\text{ m},\ W = 8\text{ m}.
$$

The map's traffic light layer gives each fixture's position, never its signal state.

### Visible objects

A box is in view when at least one of its eight corners projects inside the 1600 × 900
image at a depth above 1 m, and every corner is in front of the camera:

$$
z_j \begin{bmatrix} u_j \\ v_j \\ 1 \end{bmatrix} = K\,(R_c\,\mathbf{X}_j + \mathbf{t}_c)
$$

Whether a vehicle is parked, moving or stopped is read from the dataset's annotated
attributes, never inferred from geometry.

### Interactions

With $W_\ell = 2.5$ m the half-width of the ego lane:

- **Lead vehicle:** the nearest vehicle with $0 < x < 40$ m and $|y| < W_\ell$. It is
  **braking** when its speed fell by more than 0.6 m/s² on average over the last 1.5 s.
- **Cut-in:** a vehicle in that lane corridor now that was outside it 1.5 s ago, moving
  faster than 1 m/s and towards the lane centre ($y\,\dot{y} < 0$). The speed and direction
  conditions stop parked cars from counting as the ego vehicle turns.
- **Pedestrian crossing the path:** ahead, within 20 m, moving sideways at 0.5 m/s or more
  towards the lane, and reaching it within 4 s:

$$
\frac{\max(|y_i| - W_\ell,\,0)}{|\dot{y}_i|} \le 4\text{ s}
$$

### Verification

- Recall against nuScenes' own scene descriptions: left turn 87 of 92, right turn 111 of
  120, wait or stop 154 of 170.
- 15 relations implied by the definitions hold on all 34,149 keyframes.
- 339 automated checks, including physical bounds and exclusivity.

![Dataset](paper/figures/dataset.png)

---

## Part 2: the experiment

### Model

**Qwen2.5-VL 7B**, 4-bit, on a single free T4 GPU at about 29 s per keyframe. Its
successor **Qwen3-VL 8B** runs the same prompt on a 150-keyframe slice. In every condition
the model answers all scored tags in one JSON reply. The prompt is generated from the same
schema as the reference, and only the description of the input changes between conditions.
A tag left unanswered is excluded from that tag's counts, never scored as "no".

### Six input conditions

1. **Front camera**, the comparison point for all others.
2. **Chain of thought**: the same image, with a short paragraph of reasoning before the answer.
3. **Drawn BEV**: a bird's-eye view rendered from the map and 3D boxes, 100 m around the vehicle.
4. **Written BEV**: the same content as text, every object with distance, bearing and motion.
   This separates the information in the view from the model's ability to read a drawing.
5. **Camera and drawn BEV** together.
6. **Five frames**, 0.5 s apart, ending at the labelled keyframe.

![Model inputs](paper/figures/inputs.png)

### The evaluation subset

A uniform sample would be 83.7% straight driving. The subset is drawn with fixed seeds:

1. A greedy set cover picks the fewest scenes giving every scored tag at least 80 positives
   (26 scenes); 124 random scenes are added.
2. From these 150 scenes, 1,800 keyframes are drawn, rarest tag first, at most 12 per scene.
3. To fit the GPU budget, every keyframe with a tag that has fewer than 150 positives is
   kept, plus 150 random ones.

The result is **628 keyframes from 139 scenes**, keeping all 36 U-turn positives. Scores
describe this subset, not nuScenes as a whole, and every baseline is computed on it.

### Metrics

$$
F_{1,t} = \frac{2\,\mathrm{TP}_t}{2\,\mathrm{TP}_t + \mathrm{FP}_t + \mathrm{FN}_t}, \qquad
\mathrm{Macro} = \frac{1}{|\mathcal{T}|}\sum_{t} F_{1,t}, \qquad
\mathrm{Micro} = \frac{2\sum_t \mathrm{TP}_t}{\sum_t (2\,\mathrm{TP}_t + \mathrm{FP}_t + \mathrm{FN}_t)}
$$

Each tag's baseline is the F1 of always giving its more common answer.

### Statistics

Keyframes from one scene share road, weather and traffic. With intraclass correlation
$\rho = 0.517$ and $\bar{m} = 4.5$ keyframes per scene:

$$
\mathrm{DEFF} = 1 + (\bar{m} - 1)\,\rho = 2.81, \qquad n_{\mathrm{eff}} = 628 / 2.81 \approx 224
$$

So intervals come from a **paired cluster bootstrap** that resamples the 139 scenes 2,000
times with a fixed seed, scoring both conditions on the same resample. Two-sided p-values
are Holm-corrected over the five comparisons, separately for each average.

### Varying the reference

Three alternative references (presence, gated, four-tag) are reimplemented from their
stated rules. Each alternative tag is classed as an **error** if it contradicts its own
rule, or as differing only in **definition**. Because macro F1 is a mean over tags, the
change splits exactly into the two parts:

$$
\Delta M = \frac{1}{|\mathcal{T}|}\sum_{t \in E}\big(F^{\mathrm{det}}_{1,t} - F^{\mathrm{alt}}_{1,t}\big)
+ \frac{1}{|\mathcal{T}|}\sum_{t \in D}\big(F^{\mathrm{det}}_{1,t} - F^{\mathrm{alt}}_{1,t}\big)
$$

For the cross-dataset comparison, the share of the nuScenes to BDD100K gap closed by changing
only the reference is

$$
g = \frac{F_1^{\mathrm{view}} - F_1^{\mathrm{corridor}}}{F_1^{\mathrm{BDD}} - F_1^{\mathrm{corridor}}}
= \frac{0.867 - 0.672}{0.912 - 0.672} = 0.81
$$

The results are in [FINDINGS.md](FINDINGS.md).
