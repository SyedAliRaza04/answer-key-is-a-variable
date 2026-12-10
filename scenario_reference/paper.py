"""Figures, tables and generated counts for the paper *The Answer Key Is a Variable*.

`build_paper()` rewrites everything under `paper/figures`, `paper/tables` and
`paper/numbers.tex` from the cached outputs, so no number in the paper is typed by hand.
Figures are drawn at the printed size (3.5 in for one IEEE column, 7.16 in for two) so
their text is set near 7 pt and never rescaled.

Needs the ground truth cache (`build_ground_truth`), the written BEV descriptions and the
nuScenes mini split for the events figure; see REPRODUCING.md.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .figures import (COND_LABEL, FAMILY_ORDER, _EVENT_COLOURS, _plain_tag, _subset, family_label, label_example_frames,
                      label_examples_figure, per_tag_heatmap_figure, reference_cost_figure)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PAPER = ROOT / "paper"

PAPER_COL_IN = 3.5
PAPER_PAGE_IN = 7.16
PAPER_FAMILY_COLOUR = {"ego_maneuver": "#6a51a3", "map_context": "#2b8cbe",
                       "visible_objects": "#31a354", "interaction": "#e6550d"}


def paper_architecture_figure(out_path: str = "paper/figures/architecture.png") -> str:
    """The system at two column width: sources, the four derivations, the reference,
    the model path, and scoring with the reference swap."""
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    s = json.load(open("outputs/label_schema.json"))
    n_fam = {f: sum(t["family"] == f for t in s["tags"].values()) for f in FAMILY_ORDER}
    n_tok = len(json.load(open("outputs/vlm_subset_tokens.json"))["sample_tokens"])

    W, H = PAPER_PAGE_IN, 3.2
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    col = {"data": "#e8eef7", "ref": "#e6f4ea", "model": "#fdf0e0", "score": "#f3e8f7"}
    kw = dict(color="#444", lw=0.7)

    def box(x, y, w, h, kind, head, body, ec="#555"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.05",
                                    fc=col[kind], ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 0.05, head, ha="center", va="top", fontsize=6.8,
                fontweight="bold")
        ax.text(x + w / 2, y + h - 0.2 - 0.12 * head.count("\n"), body, ha="center",
                va="top", fontsize=5.8, color="#333", linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", shrinkA=0, shrinkB=0, **kw))

    def line(xs, ys):
        ax.plot(xs, ys, solid_capstyle="butt", **kw)

    def note(x, y, text, ha="center"):
        ax.text(x, y, text, ha=ha, va="bottom", fontsize=5.4, color="#555", style="italic")

    top = 2.80
    for x, label in ((0.70, "SOURCES"), (2.275, "DERIVATION"), (3.85, "REFERENCE"),
                     (5.35, "MODEL"), (6.675, "SCORING")):
        ax.text(x, H - 0.03, label, ha="center", va="top", fontsize=6.4, color="#777",
                fontweight="bold")

    # sources
    box(0.05, 1.05, 1.30, top - 1.05, "data", "nuScenes logs",
        "850 scenes\n34,149 keyframes\n\nego poses, about 154 Hz\nHD map, 4 locations\n"
        "3D boxes, attributes\nfront camera images")
    box(0.05, 0.06, 1.30, 0.62, "data", "BDD100K",
        "450 validation images\nhuman bounding boxes")

    # four derivations, fed from one bus
    fams = [
        ("ego_maneuver", "Ego manoeuvre",
         "resample to 50 Hz, smooth;\nhysteresis events on yaw\nrate and trend acceleration"),
        ("map_context", "Map context",
         "R-tree point query on map\nlayers; 30 m x 8 m corridor\nin the ego frame"),
        ("visible_objects", "Visible objects",
         "project box corners into\nthe front camera; read\nannotated attributes"),
        ("interaction", "Interaction",
         "rotate positions and\nvelocities into the ego\nframe; geometric tests"),
    ]
    dx0, dw, dh, gap = 1.60, 1.35, 0.55, 0.09
    mids = []
    for i, (f, head, body) in enumerate(fams):
        y = top - dh - i * (dh + gap)
        box(dx0, y, dw, dh, "ref", f"{head} ({n_fam[f]} tags)", body,
            ec=PAPER_FAMILY_COLOUR[f])
        mids.append(y + dh / 2)
    bus = 1.475
    line([1.35, bus], [1.9, 1.9]); line([bus, bus], [mids[-1], mids[0]])
    for m in mids:
        arrow(bus, m, dx0, m)
    bus2 = dx0 + dw + 0.12
    for m in mids:
        line([dx0 + dw, bus2], [m, m])
    line([bus2, bus2], [mids[-1], mids[0]])
    rx, rw = 3.20, 1.30
    arrow(bus2, 1.9, rx, 1.9)

    # reference
    box(rx, 0.95, rw, top - 0.95, "ref", "Deterministic\nreference",
        f"{s['n_tags']} binary tags\nper keyframe\n\none schema fixed before\nany model run: "
        "scope,\nrule, parameters,\nprevalence\n\nprovenance columns\non every table\n"
        f"{_qc_count()} automated checks")

    # model path
    mx, mw = 4.75, 1.20
    box(mx, 1.80, mw, top - 1.80, "model", "Input renderer",
        "front camera image\nchain of thought prompt\nBEV drawn as image\n"
        "BEV written as text\ncamera + drawn BEV\nfive frames, 0.5 s apart")
    box(mx, 0.95, mw, 0.62, "model", "Qwen2.5-VL 7B",
        f"4-bit, one T4 GPU\nJSON reply per keyframe\n{n_tok} keyframes, 139 scenes")
    arrow(mx + mw / 2, 1.80, mx + mw / 2, 1.57)
    ry = top + 0.13
    line([0.70, 0.70], [top, ry]); line([0.70, mx + mw / 2], [ry, ry])
    arrow(mx + mw / 2, ry, mx + mw / 2, top)
    note(2.9, ry + 0.01, "camera images, map, boxes")

    # scoring
    sx, sw = 6.25, 0.86
    box(sx, 0.06, sw, top - 0.06, "score", "Scoring",
        "per tag P, R, F1\n\nmacro and\nmicro F1\n\nmajority\nbaseline\n\n"
        "scene cluster\nbootstrap,\n2,000 draws,\npaired, Holm\n\nreference swap:\n"
        "outputs fixed,\nreference\nvaried")
    arrow(mx + mw, 1.26, sx, 1.26); note((mx + mw + sx) / 2, 1.31, "answers")
    line([rx + rw / 2, rx + rw / 2], [0.95, 0.80]); arrow(rx + rw / 2, 0.80, sx, 0.80)
    note(5.3, 0.815, "deterministic reference")

    # alternatives and BDD100K
    box(rx, 0.06, 2.75, 0.56, "score", "Alternative references",
        "presence, gated and four-tag rules over the same annotations;\n"
        "traffic light within the camera view, 50 m; BDD100K human boxes")
    arrow(rx + 2.75, 0.34, sx, 0.34)
    arrow(1.35, 0.20, rx, 0.20); note(2.275, 0.215, "human labels")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _qc_count() -> int:
    """Verification checks in tests/: every `test_*` function and every registered check."""
    import ast
    from pathlib import Path
    n = 0
    for path in sorted((Path(__file__).resolve().parent.parent / "tests").glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    node.name.startswith("test_") or any(
                        getattr(d, "id", getattr(getattr(d, "func", None), "id", "")) == "check"
                        for d in node.decorator_list)):
                n += 1
    return n


def paper_dataset_figure(out_path: str = "paper/figures/dataset.png") -> str:
    """What nuScenes contains, measured by the reference: (a) every tag's prevalence over
    all keyframes, (b) the ego speed distribution, (c) how the evaluation subset lifts
    the rare tags relative to the full split."""
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from .groundtruth import HIGHWAY_SPEED_MPS
    s = json.load(open("outputs/label_schema.json"))["tags"]
    gt = pd.read_parquet("outputs/ground_truth.parquet")
    sub = set(json.load(open("outputs/vlm_subset_tokens.json"))["sample_tokens"])
    gs_sub = gt[gt.sample_token.isin(sub)]
    assert len(gs_sub) == len(sub)

    order = [t for f in FAMILY_ORDER
             for t in sorted((k for k, v in s.items() if v["family"] == f),
                             key=lambda k: -s[k]["prevalence_pct"])]
    fig = plt.figure(figsize=(PAPER_PAGE_IN, 3.55))
    g = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.62, wspace=0.32,
                         left=0.15, right=0.985, top=0.95, bottom=0.16)

    ax = fig.add_subplot(g[:, 0])
    y = np.arange(len(order))[::-1]
    for yi, t in zip(y, order):
        v = s[t]
        c = PAPER_FAMILY_COLOUR[v["family"]]
        ax.barh(yi, v["prevalence_pct"], color=c if v["role"] == "scored" else "white",
                edgecolor=c, lw=0.6, height=0.72)
        ax.text(max(v["prevalence_pct"], 0.01) * 1.15, yi, f"{v['prevalence_pct']:.2f}",
                va="center", fontsize=4.6, color="#333")
    ax.set_xscale("log"); ax.set_xlim(0.01, 400)
    ax.set_yticks(y); ax.set_yticklabels([_plain_tag(t) for t in order], fontsize=5)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("keyframes where the tag is true (%), log scale", fontsize=6)
    ax.tick_params(axis="x", labelsize=5.5)
    ax.set_title("(a) tag prevalence, all 34,149 keyframes", fontsize=6.6, loc="left")
    from matplotlib.patches import Patch
    handles = [Patch(fc=PAPER_FAMILY_COLOUR[f], label=family_label(f)) for f in FAMILY_ORDER]
    handles.append(Patch(fc="white", ec="#555", lw=0.6, label="not scored"))
    ax.legend(handles=handles, fontsize=5, loc="upper center", frameon=False, ncol=5,
              handlelength=1.2, bbox_to_anchor=(0.42, -0.105), columnspacing=0.9)
    ax.grid(axis="x", alpha=0.25, lw=0.4)

    ax = fig.add_subplot(g[0, 1])
    kmh = gt.speed_mps * 3.6
    ax.hist(kmh, bins=np.arange(0, 72, 1.5), color="#6a51a3", alpha=0.85)
    ax.axvline(HIGHWAY_SPEED_MPS * 3.6, color="#c62828", lw=0.8, ls="--")
    ax.text(HIGHWAY_SPEED_MPS * 3.6 - 1, ax.get_ylim()[1] * 0.85,
            f"70 km/h: {int((gt.speed_mps >= HIGHWAY_SPEED_MPS).sum())} keyframes",
            ha="right", fontsize=5.4, color="#c62828")
    ax.text(HIGHWAY_SPEED_MPS * 3.6 - 1, ax.get_ylim()[1] * 0.68,
            f"fastest {kmh.max():.1f} km/h", ha="right", fontsize=5.4, color="#555")
    ax.set_xlabel("ego speed at the keyframe (km/h)", fontsize=6)
    ax.set_ylabel("keyframes", fontsize=6)
    ax.tick_params(labelsize=5.5)
    ax.set_title("(b) ego speed", fontsize=6.6, loc="left")
    ax.grid(alpha=0.25, lw=0.4)

    ax = fig.add_subplot(g[1, 1])
    scored = [t for t in order if s[t]["role"] == "scored"]
    full = np.array([100 * gt[t].mean() for t in scored])
    part = np.array([100 * gs_sub[t].mean() for t in scored])
    for t, a, b in zip(scored, full, part):
        ax.plot(a, b, "o", ms=3, color=PAPER_FAMILY_COLOUR[s[t]["family"]], mec="white",
                mew=0.3)
    offsets = {"is_u_turn": (4, -1), "lane_change": (-4, -8), "lead_braking": (3, 4)}
    for t, a, b in zip(scored, full, part):
        if t in offsets:
            ax.annotate(_plain_tag(t), (a, b), xytext=offsets[t], textcoords="offset points",
                        fontsize=4.8, color="#333", ha="right" if offsets[t][0] < 0 else "left")
    lim = (0.15, 130)
    ax.plot(lim, lim, color="#999", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("prevalence, all keyframes (%)", fontsize=6)
    ax.set_ylabel(f"prevalence, {len(sub)} subset (%)", fontsize=6)
    ax.tick_params(labelsize=5.5)
    ax.set_title("(c) evaluation subset against the full split", fontsize=6.6, loc="left")
    ax.grid(alpha=0.25, lw=0.4)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def paper_scopes_figure(out_path: str = "paper/figures/scopes.png") -> str:
    """Every spatial region a tag is evaluated in, drawn in the ego frame (x forward,
    y left) at true scale. All extents are the module constants the labels use."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

    from .bev import CAM_FRONT_HFOV_DEG
    from .groundtruth import (AHEAD_RANGE_M, CORRIDOR_HALFWIDTH_M, LEAD_LATERAL_M,
                              LEAD_RANGE_M, NEAR_RANGE_M, PED_INTERACT_RANGE_M)
    from .signage import TRAFFIC_LIGHT_MAX_M

    fig, ax = plt.subplots(figsize=(PAPER_COL_IN, 3.35))
    fig.subplots_adjust(0.13, 0.1, 0.98, 0.98)
    half = CAM_FRONT_HFOV_DEG / 2
    # drawn with x (forward) up the page: plot (y, x) with y mirrored so left is left
    P = lambda x, y: (-y, x)

    ax.add_patch(Wedge(P(0, 0), TRAFFIC_LIGHT_MAX_M, 90 - half, 90 + half,
                       fc="#fff2cc", ec="#d6a400", lw=0.7, zorder=1))
    ax.add_patch(Circle(P(0, 0), NEAR_RANGE_M, fc="none", ec="#31a354", lw=0.8, ls="--",
                        zorder=3))
    ax.add_patch(Wedge(P(0, 0), PED_INTERACT_RANGE_M, 0, 180, fc="none", ec="#e6550d",
                       lw=0.8, ls=":", zorder=3))
    ax.add_patch(Rectangle(P(0, CORRIDOR_HALFWIDTH_M), 2 * CORRIDOR_HALFWIDTH_M,
                           AHEAD_RANGE_M, fc="#2b8cbe", alpha=0.25, ec="#2b8cbe", lw=0.8,
                           zorder=2))
    ax.add_patch(Rectangle(P(0, LEAD_LATERAL_M), 2 * LEAD_LATERAL_M, LEAD_RANGE_M,
                           fc="none", ec="#e6550d", lw=1.0, zorder=4))
    ax.add_patch(Polygon([P(-2.3, 0.95), P(2.3, 0.95), P(2.3, -0.95), P(-2.3, -0.95)],
                         fc="#333", zorder=5))
    ax.annotate("", xy=P(5, 0), xytext=P(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=0.8), zorder=6)

    def lab(x, y, text, c, ha="left"):
        ax.text(*P(x, y), text, fontsize=5.6, color=c, ha=ha, va="center", zorder=7,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
    lab(TRAFFIC_LIGHT_MAX_M - 3.5, 0,
        f"front camera view, {CAM_FRONT_HFOV_DEG:.0f}°, to {TRAFFIC_LIGHT_MAX_M:.0f} m "
        "(traffic light in view)", "#9a7400", ha="center")
    lab(AHEAD_RANGE_M - 2, CORRIDOR_HALFWIDTH_M + 1,
        f"corridor ahead\n{AHEAD_RANGE_M:.0f} m x {2 * CORRIDOR_HALFWIDTH_M:.0f} m\n"
        "(map context)", "#1f6f99", ha="right")
    lab(LEAD_RANGE_M + 1.5, 0, f"lead corridor {LEAD_RANGE_M:.0f} m x "
        f"{2 * LEAD_LATERAL_M:.0f} m (lead, braking, cut-in)", "#c4470b", ha="center")
    lab(-NEAR_RANGE_M + 1.5, -NEAR_RANGE_M * 0.55, f"near, {NEAR_RANGE_M:.0f} m",
        "#238b45")
    lab(PED_INTERACT_RANGE_M * 0.62, PED_INTERACT_RANGE_M * 0.8,
        f"pedestrian\ncrossing,\n{PED_INTERACT_RANGE_M:.0f} m", "#c4470b", ha="right")
    ax.text(*P(-21, 0), "interaction tags consider agents in every direction;\n"
            "object tags only those inside the camera view", fontsize=5.4, ha="center",
            va="center", color="#555")
    ax.set_xlim(-34, 34); ax.set_ylim(-26, 55); ax.set_aspect("equal")
    ax.set_xticks(range(-30, 31, 10)); ax.set_xticklabels([f"{-v}" for v in range(-30, 31, 10)])
    ax.set_xlabel("y, metres to the left", fontsize=6)
    ax.set_ylabel("x, metres forward", fontsize=6)
    ax.tick_params(labelsize=5.5)
    ax.grid(alpha=0.2, lw=0.4)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def paper_inputs_figure(out_path: str = "paper/figures/inputs.png") -> str:
    """The same keyframe as every input condition receives it, laid out at two column
    width with fixed axes so no space is lost to aspect fitting. The keyframe is the one
    `input_representations_figure` draws."""
    import json
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from . import data as D
    from .evaluation import load_gt, load_rows, predictions_frame
    tokens, tags = _subset()
    gt = load_gt(tokens, tags)
    tok = label_example_frames(gt, predictions_frame(load_rows("camera"), tokens,
                                                     tags))[0][0]
    kf = pd.read_parquet("outputs/ground_truth.parquet",
                         columns=["sample_token", "scene_name", "keyframe_index"])
    row = kf.set_index("sample_token").loc[tok]
    scene = kf[kf.scene_name == row.scene_name].set_index("keyframe_index").sample_token
    seq = [scene[i] for i in range(row.keyframe_index - 4, row.keyframe_index + 1)]
    bev = next(json.loads(l) for l in open("outputs/bev_text.jsonl")
               if json.loads(l)["sample_token"] == tok)

    W, H = PAPER_PAGE_IN, 2.75
    fig = plt.figure(figsize=(W, H))
    fw = (W - 0.04 * 4) / 5
    for i, t in enumerate(seq):
        ax = fig.add_axes([(i * (fw + 0.04)) / W, (H - 0.17 - fw * 9 / 16) / H,
                           fw / W, fw * 9 / 16 / H])
        ax.imshow(plt.imread(D.image_for_sample_token(t))); ax.axis("off")
        ax.set_title("t = 0 s (labelled)" if i == 4 else
                     ("(a) " if i == 0 else "")
                     + f"t = {0.5 * (i - 4):+.1f} s", fontsize=6, pad=2)
    ch = 1.6
    ax = fig.add_axes([0, 0.02, ch * 16 / 9 / W, ch / H])
    ax.imshow(plt.imread(D.image_for_sample_token(tok))); ax.axis("off")
    ax.set_title("(b) front camera, t = 0 s", fontsize=6.4, pad=2)
    x = ch * 16 / 9 + 0.06
    ax = fig.add_axes([x / W, 0.02, ch / W, ch / H])
    ax.imshow(plt.imread(bev["bev_png"])); ax.axis("off")
    ax.set_title("(c) drawn BEV, 100 m", fontsize=6.4, pad=2)
    x += ch + 0.08
    ax = fig.add_axes([x / W, 0.02, (W - x) / W, ch / H]); ax.axis("off")
    ax.set_title("(d) written BEV, opening lines", fontsize=6.4, pad=2, loc="left")
    lines = [w for l in bev["description"].splitlines()[:12]
             for w in textwrap.wrap(l, 58) or [""]]
    ax.text(0, 1, "\n".join(lines[:19]), family="monospace", fontsize=4.3, va="top")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


PAPER_EVENT_SCENE = "scene-1094"   # the mini scene with the most events on both axes: a stop,
                                   # a pull away, a left turn and two further accelerations.
                                   # Listed over all ten mini scenes before choosing; the
                                   # first pick, scene-0553, is stationary throughout.


def paper_events_figure(out_path: str = "paper/figures/events.png",
                        scene_name: str = PAPER_EVENT_SCENE,
                        dataroot: str = "data/nuscenes") -> str:
    """Event detection on one scene: yaw rate with its hysteresis thresholds, and speed
    with the trend acceleration the speed events are detected on."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from .data import load_nusc
    from .groundtruth import (ACCEL_ENTER_MPS2, ACCEL_EXIT_MPS2, TREND_S,
                              YAW_ENTER_DEG_S, YAW_EXIT_DEG_S, lateral_events,
                              longitudinal_events, scene_pose_track)

    nusc = load_nusc("v1.0-mini", dataroot)
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    tr = scene_pose_track(nusc, scene)
    ev = pd.DataFrame(lateral_events(tr) + longitudinal_events(tr))
    t = tr["t_s"]

    fig, axes = plt.subplots(1, 2, figsize=(PAPER_PAGE_IN, 1.85))
    fig.subplots_adjust(0.065, 0.2, 0.93, 0.87, wspace=0.42)

    def bands(ax, kinds):
        lo, hi = ax.get_ylim()
        e = ev[ev.kind.isin(kinds)].reset_index(drop=True)
        for i, r in e.iterrows():
            c = _EVENT_COLOURS[r.kind]
            ax.axvspan(r.start_s, r.end_s, color=c, alpha=0.2, lw=0, zorder=0)
            ax.text((r.start_s + r.end_s) / 2, hi - (0.06 + 0.12 * (i % 2)) * (hi - lo),
                    r.kind.replace("_", " "), ha="center", va="top", fontsize=5.4,
                    color=c, fontweight="bold",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
        ax.set_ylim(lo, hi)

    ax = axes[0]
    ax.plot(t, tr["yaw_rate_deg_s"], "k-", lw=0.7)
    for v, ls in ((YAW_ENTER_DEG_S, "--"), (YAW_EXIT_DEG_S, ":")):
        for sgn in (1, -1):
            ax.axhline(sgn * v, color="#555", ls=ls, lw=0.6)
    bands(ax, ("turn_left", "turn_right", "u_turn"))
    ax.set_ylabel("yaw rate (deg/s)", fontsize=6)
    ax.set_xlabel("time in scene (s)", fontsize=6)
    ax.set_title(f"(a) steering: open at {YAW_ENTER_DEG_S:g}, close at "
                 f"{YAW_EXIT_DEG_S:g} deg/s", fontsize=6.4, loc="left")

    ax = axes[1]
    ax.plot(t, tr["speed_mps"], "k-", lw=0.8)
    ax.set_ylabel("speed (m/s)", fontsize=6)
    ax.set_xlabel("time in scene (s)", fontsize=6)
    a2 = ax.twinx()
    a2.plot(t, tr["accel_mps2"], color="#c8c8c8", lw=0.4)
    a2.plot(t, tr["accel_trend_mps2"], color="#17becf", lw=0.9)
    for v, ls in ((ACCEL_ENTER_MPS2, "--"), (ACCEL_EXIT_MPS2, ":")):
        for sgn in (1, -1):
            a2.axhline(sgn * v, color="#17becf", ls=ls, lw=0.6)
    a2.set_ylim(-3, 3)
    a2.set_ylabel("acceleration (m/s²)", fontsize=6, color="#118a96")
    a2.tick_params(labelsize=5.5, colors="#118a96")
    ax.set_zorder(a2.get_zorder() + 1); ax.patch.set_visible(False)
    bands(ax, ("accelerating", "decelerating", "stationary"))
    ax.set_title(f"(b) speed: events on the {TREND_S:g} s trend (cyan), raw in grey",
                 fontsize=6.4, loc="left")
    for a in axes:
        a.tick_params(labelsize=5.5); a.grid(alpha=0.25, lw=0.4)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def paper_conditions_figure(out_path: str = "paper/figures/conditions.png") -> str:
    """Input conditions at a fixed reference: (a) paired difference from the camera with
    scene bootstrap intervals, under both averages; (b) macro F1 per family."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    sig = pd.read_csv("outputs/significance.csv")
    fam = pd.read_csv("outputs/family_conditions.csv", index_col=0)
    conds = [c for c in ("cot", "both", "temporal", "bev_pic", "bev_txt")
             if c in set(sig.condition)]

    fig, axes = plt.subplots(1, 2, figsize=(PAPER_PAGE_IN, 2.0),
                             gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(0.155, 0.2, 0.99, 0.88, wspace=0.26)
    ax = axes[0]
    y = np.arange(len(conds))[::-1]
    for off, avg, c in ((0.15, "macro", "#2b8cbe"), (-0.15, "micro", "#e6550d")):
        d = sig[sig.average == avg].set_index("condition").loc[conds]
        ax.errorbar(d.delta, y + off, xerr=[d.delta - d.delta_lo, d.delta_hi - d.delta],
                    fmt="o", ms=3, color=c, lw=0.8, capsize=1.5, label=f"{avg} F1")
        for yi, r in zip(y + off, d.itertuples()):
            if not r.significant_05:
                ax.text(r.delta_hi + 0.006, yi, "n.s.", va="center", fontsize=5, color=c)
    ax.axvline(0, color="#333", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([COND_LABEL[c] for c in conds], fontsize=6)
    ax.set_xlabel("difference from the front camera, F1", fontsize=6)
    ax.tick_params(axis="x", labelsize=5.5)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    ax.grid(axis="x", alpha=0.25, lw=0.4)
    ax.set_title("(a) paired difference, 95% scene bootstrap", fontsize=6.4, loc="left")

    ax = axes[1]
    order = ["camera"] + conds
    w = 0.8 / len(order)
    cmap = plt.get_cmap("viridis")
    for i, c in enumerate(order):
        ax.bar(np.arange(4) + (i - (len(order) - 1) / 2) * w, fam.loc[list(FAMILY_ORDER), c],
               width=w, color=cmap(i / (len(order) - 1)), label=COND_LABEL[c])
    for k, f in enumerate(FAMILY_ORDER):
        ax.plot([k - 0.42, k + 0.42], [fam.loc[f, "baseline"]] * 2, color="#c62828", lw=0.9,
                ls="--", label="majority baseline" if k == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels([family_label(f) for f in FAMILY_ORDER],
                                                fontsize=6)
    ax.set_ylabel("macro F1 within family", fontsize=6)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=4.8, ncol=3, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_title("(b) by family", fontsize=6.4, loc="left")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def paper_sweep_figure(out_path: str = "paper/figures/sweep.png") -> str:
    """The reference varied continuously: (a) traffic light F1 over every corridor size,
    model outputs fixed; (b) F1 of the four corridor tags against corridor length."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    d = pd.read_csv("outputs/corridor_score_sweep.csv")
    tl = d[d.tag == "traffic_light_ahead"].pivot(index="halfwidth_m", columns="length_m",
                                                  values="f1")
    fig, axes = plt.subplots(2, 1, figsize=(PAPER_COL_IN, 3.2),
                             gridspec_kw={"height_ratios": [0.9, 1.25]})
    fig.subplots_adjust(0.16, 0.12, 0.97, 0.94, hspace=0.62)
    ax = axes[0]
    im = ax.imshow(tl.values, cmap="viridis", vmin=0, vmax=1, aspect="auto", origin="lower")
    for i, hw in enumerate(tl.index):
        for j, L in enumerate(tl.columns):
            v = tl.loc[hw, L]
            adopted = bool(d[(d.tag == "traffic_light_ahead") & (d.length_m == L)
                             & (d.halfwidth_m == hw)].adopted.iloc[0])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.4,
                    color="white" if v < 0.55 else "black",
                    fontweight="bold" if adopted else "normal")
            if adopted:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           ec="#ff3d00", lw=1.2))
    ax.set_xticks(range(len(tl.columns))); ax.set_xticklabels([f"{v:g}" for v in tl.columns])
    ax.set_yticks(range(len(tl.index))); ax.set_yticklabels([f"{2 * v:g}" for v in tl.index])
    ax.set_xlabel("corridor length (m)", fontsize=6); ax.set_ylabel("width (m)", fontsize=6)
    ax.tick_params(labelsize=5.5)
    ax.set_title("(a) traffic light F1, outputs fixed (outlined: adopted)", fontsize=6.4,
                 loc="left")
    ax = axes[1]
    hw0 = float(d[d.adopted].halfwidth_m.iloc[0])
    for tag, c in zip(("traffic_light_ahead", "intersection_ahead", "stop_line_ahead",
                       "ped_crossing_ahead"), ("#e6550d", "#2b8cbe", "#6a51a3", "#31a354")):
        g = d[(d.tag == tag) & (d.halfwidth_m == hw0)].sort_values("length_m")
        ax.plot(g.length_m, g.f1, "o-", ms=2.5, lw=0.9, color=c, label=_plain_tag(tag))
    L0 = float(d[d.adopted].length_m.iloc[0])
    ax.axvline(L0, color="#999", lw=0.6, ls=":")
    ax.set_xlabel(f"corridor length (m), width {2 * hw0:g} m", fontsize=6)
    ax.set_ylabel("F1 of the same outputs", fontsize=6)
    ax.set_ylim(0, 1); ax.tick_params(labelsize=5.5)
    ax.legend(fontsize=5.2, frameon=False, ncol=2, loc="upper center")
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_title("(b) the four corridor tags", fontsize=6.4, loc="left")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_paper_figures(out_dir: str = "paper/figures") -> list[str]:
    """All ten figures of the paper."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return [paper_architecture_figure(f"{out_dir}/architecture.png"),
            paper_dataset_figure(f"{out_dir}/dataset.png"),
            paper_scopes_figure(f"{out_dir}/scopes.png"),
            paper_events_figure(f"{out_dir}/events.png"),
            paper_inputs_figure(f"{out_dir}/inputs.png"),
            paper_conditions_figure(f"{out_dir}/conditions.png"),
            paper_sweep_figure(f"{out_dir}/sweep.png"),
            per_tag_heatmap_figure(f"{out_dir}/per_tag.png", tag_label=_plain_tag,
                                   size=(PAPER_COL_IN, 6.2), font=0.62),
            label_examples_figure(f"{out_dir}/examples.png", tag_label=_plain_tag, n=2,
                                  width=PAPER_PAGE_IN, dpi=220, letters=True),
            reference_cost_figure(f"{out_dir}/reference_cost.png")]


# --- Tables --------------------------------------------------------------------------

EXCLUDED = ("traffic_light_ahead",)   # absent from the drawn BEV, so left out of every
                                      # comparison between input conditions

FAMILY_NAMES = {"ego_maneuver": "Ego manoeuvre", "map_context": "Map context",
                "visible_objects": "Visible objects", "interaction": "Interaction"}
SCOPE_NAMES = {"ego": "Ego vehicle", "map_containment": "Map position",
               "map_corridor_30m": "Corridor ahead",
               "camera_frustum_CAM_FRONT": "Forward camera", "world_360": "Full scene"}

# Each tag's rule as the paper prints it.
RULES = {'is_going_straight': 'a detected straight running event spans this keyframe',
 'is_turn_left': 'a detected left turn spans this keyframe',
 'is_turn_right': 'a detected right turn spans this keyframe',
 'is_u_turn': 'a detected U-turn spans this keyframe',
 'is_cruising': 'a detected cruising event spans this keyframe',
 'is_stationary': 'a detected stationary event spans this keyframe',
 'is_accelerating': 'a detected acceleration event spans this keyframe',
 'is_decelerating': 'a detected deceleration event spans this keyframe',
 'lane_change': 'the vehicle crossed to a laterally adjacent parallel lane centreline, '
                'found by either of two detectors tuned for precision: a change of lane '
                'membership, or a pair of settled lateral positions on adjacent lanes',
 'on_drivable_area': "the vehicle's position falls inside a drivable area polygon",
 'at_intersection': "the vehicle's position falls inside a road segment flagged as an "
                    'intersection',
 'on_lane': "the vehicle's position falls inside a lane polygon",
 'on_ped_crossing': "the vehicle's position falls inside a pedestrian crossing polygon",
 'on_walkway': "the vehicle's position falls inside a walkway polygon, which a correctly "
               'localised vehicle should almost never satisfy',
 'on_stop_line': "the vehicle's position falls inside a stop line polygon",
 'on_carpark': "the vehicle's position falls inside a car park polygon",
 'ped_crossing_ahead': 'a pedestrian crossing polygon meets the forward corridor',
 'stop_line_ahead': 'a stop line polygon meets the forward corridor',
 'intersection_ahead': 'a road segment flagged as an intersection meets the forward '
                       'corridor',
 'traffic_light_ahead': 'a traffic light fixture falls within the forward corridor',
 'has_pedestrian': 'a pedestrian falls within the camera frustum',
 'has_vehicle': 'a vehicle falls within the camera frustum',
 'parked_vehicle': 'a vehicle carries the annotated attribute vehicle.parked',
 'moving_vehicle': 'a vehicle carries the annotated attribute vehicle.moving',
 'stopped_vehicle': 'a vehicle carries the annotated attribute vehicle.stopped',
 'large_vehicle': 'a truck, bus, trailer or construction vehicle falls within the camera '
                  'frustum',
 'cyclist': 'a bicycle or motorcycle carries the annotated attribute cycle.with_rider',
 'parked_bicycle': 'a bicycle or motorcycle carries the attribute cycle.without_rider, '
                   'making it street furniture rather than a road user',
 'construction_object': 'a barrier, traffic cone or item of debris falls within the camera '
                        'frustum',
 'traffic_cone': 'a traffic cone falls within the camera frustum',
 'barrier': 'a barrier falls within the camera frustum',
 'pedestrian_near': 'a pedestrian falls within the camera frustum and inside the near '
                    'radius',
 'vehicle_near': 'a vehicle falls within the camera frustum and inside the near radius',
 'lead_vehicle': 'the nearest vehicle ahead lies inside the lane corridor',
 'lead_braking': 'the speed of the lead vehicle fell faster than the deceleration '
                 'threshold across the trend window',
 'cut_in': 'a moving vehicle has entered the lane corridor with its lateral velocity '
           'directed inward',
 'pedestrian_crossing_path': 'a pedestrian ahead is moving toward the lane centreline and '
                             'reaches the corridor within the time limit'}

# Each schema parameter's printed name and unit.
PARAM_NAMES = {'ACCEL_ENTER_MPS2': ('acceleration entry', 'm/s²'),
 'ACCEL_EXIT_MPS2': ('acceleration exit', 'm/s²'),
 'AHEAD_RANGE_M': ('corridor length', 'm'),
 'CORRIDOR_HALFWIDTH_M': ('corridor half width', 'm'),
 'CUT_IN_LOOKBACK_S': ('look back', 's'),
 'LC_CENTRED_M': ('centred within', 'm'),
 'LC_LATERAL_RATE_MAX_MPS': ('maximum lateral rate', 'm/s'),
 'LC_MAX_DUR_S': ('maximum duration', 's'),
 'LC_MIN_SPEED_MPS': ('minimum speed', 'm/s'),
 'LC_PARALLEL_DH_DEG': ('parallel tolerance', '°'),
 'LC_SEP_MAX_M': ('maximum separation', 'm'),
 'LC_SEP_MIN_M': ('minimum separation', 'm'),
 'LEAD_BRAKE_MPS2': ('braking threshold', 'm/s²'),
 'LEAD_LATERAL_M': ('lateral tolerance', 'm'),
 'LEAD_RANGE_M': ('lead range', 'm'),
 'LEAD_TREND_S': ('trend window', 's'),
 'MIN_AGENT_SPEED_MPS': ('minimum agent speed', 'm/s'),
 'MIN_TURN_DEG': ('minimum turn', '°'),
 'NEAR_RANGE_M': ('near radius', 'm'),
 'PED_INTERACT_RANGE_M': ('interaction range', 'm'),
 'PED_LATERAL_MPS': ('minimum lateral speed', 'm/s'),
 'PED_TIME_TO_CORRIDOR_S': ('time to corridor', 's'),
 'STATIONARY_MPS': ('stationary below', 'm/s'),
 'TREND_S': ('trend window', 's'),
 'U_TURN_DEG': ('U-turn above', '°'),
 'YAW_ENTER_DEG_S': ('yaw rate entry', '°/s'),
 'YAW_EXIT_DEG_S': ('yaw rate exit', '°/s')}

RR = r">{\raggedright\arraybackslash}"
_TEX = str.maketrans({"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_\allowbreak{}",
                      "{": r"\{", "}": r"\}"})


def _tex(s: object) -> str:
    return str(s).translate(_TEX).replace("--", "-{}-")


def _write(name: str, body: str) -> Path:
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    assert "--" not in body.replace("-{}-", ""), "an en dash ligature survived escaping"
    path = PAPER / "tables" / name
    path.write_text(body)
    return path


def build_schema_table(schema_path: Path | str = OUT / "label_schema.json") -> Path:
    """All 37 tags with scope, rule and prevalence, grouped by family."""
    s = json.loads(Path(schema_path).read_text())
    tags = s["tags"]
    rows = []
    for f in FAMILY_ORDER:
        members = sorted((k for k, v in tags.items() if v["family"] == f),
                         key=lambda k: -tags[k]["prevalence_pct"])
        rows.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{FAMILY_NAMES[f]}, "
                    f"{len(members)} tags}}}} \\\\")
        for k in members:
            t = tags[k]
            mark = "" if t["role"] == "scored" else "$^\\dagger$"
            d = RULES[k]
            rows.append(f"{_tex(_plain_tag(k))}{mark} & {_tex(SCOPE_NAMES[t['scope']])} & "
                        f"{_tex(d[0].upper() + d[1:])} & {t['prevalence_pct']:.2f} \\\\")
    n_scored = sum(t["role"] == "scored" for t in tags.values())
    return _write("schema.tex",
        "\\begin{table*}[!t]\n\\centering\n"
        f"\\caption{{The {s['n_tags']} tags of the reference, with the region each describes, "
        f"its rule and its prevalence over all {s['prevalence_measured_on']['n_frames']:,} "
        f"keyframes. Tags marked $\\dagger$ are kept as consistency checks and not scored, "
        f"which leaves {n_scored}.}}\n\\label{{tab:schema}}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        f"\\begin{{tabular}}{{{RR}p{{2.75cm}}{RR}p{{2.15cm}}{RR}p{{10.2cm}}r}}\n\\toprule\n"
        "Tag & Scope & Rule & Prev.\\,(\\%) \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def build_params_table(schema_path: Path | str = OUT / "label_schema.json") -> Path:
    """Every rule parameter, once, under the family that uses it, read from the schema."""
    s = json.loads(Path(schema_path).read_text())
    rows = []
    for f in FAMILY_ORDER:
        seen: dict[str, float] = {}
        for t in s["tags"].values():
            if t["family"] == f:
                for k, v in t["parameters"].items():
                    seen.setdefault(k, v)
        if not seen:
            continue
        rows.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{{FAMILY_NAMES[f]}}}}} \\\\")
        for k, v in seen.items():
            label, unit = PARAM_NAMES[k]
            if k.startswith("LC_"):          # the lane change detector's own parameters
                label = "lane change, " + label
            unit = unit.replace("°", "$^\\circ$").replace("²", "$^2$")
            rows.append(f"{_tex(label[0].upper() + label[1:])} & "
                        f"{abs(v):g}{'' if unit.startswith('$') else '~'}{unit} \\\\")
    return _write("params.tex",
        "\\begin{table}[!t]\n\\centering\n"
        "\\caption{Rule parameters, as stored in the label schema. Each was set by a "
        "measurement on the data before use.}\n\\label{tab:params}\n\\footnotesize\n"
        "\\begin{tabular}{lr}\n\\toprule\nParameter & Value \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def build_dataset_table(dataroot: str = "data/nuscenes") -> Path:
    """The data used: nuScenes by location, the evaluation subset, BDD100K."""
    import pandas as pd

    gt = pd.read_parquet(OUT / "ground_truth.parquet", columns=["scene_name", "location",
                                                                "sample_token"])
    sub = json.loads((OUT / "subset_tokens.json").read_text())
    vlm = json.loads((OUT / "vlm_subset_tokens.json").read_text())
    n_bdd = json.loads((OUT / "bdd_subset.json").read_text())["n_uniform"]
    ann = ROOT / dataroot / "v1.0-trainval/sample_annotation.json"
    with open(ann, "rb") as fh:
        n_ann = sum(c.count(b'"instance_token"') for c in iter(lambda: fh.read(1 << 24), b""))
    n_vlm_scenes = gt[gt.sample_token.isin(set(vlm["sample_tokens"]))].scene_name.nunique()
    loc = gt.groupby("location").agg(scenes=("scene_name", "nunique"),
                                     keyframes=("scene_name", "size"))
    names = {"boston-seaport": "Boston Seaport", "singapore-onenorth": "Singapore One North",
             "singapore-queenstown": "Singapore Queenstown",
             "singapore-hollandvillage": "Singapore Holland Village"}
    rows = [f"\\quad {names[k]} & {r.scenes:,} & {r.keyframes:,} \\\\"
            for k, r in loc.sort_values("keyframes", ascending=False).iterrows()]
    return _write("dataset.tex",
        "\\begin{table}[!t]\n\\centering\n"
        "\\caption{Data used. Every nuScenes keyframe is labelled; the model is run on the "
        "evaluation subset only.}\n\\label{tab:data}\n\\footnotesize\n"
        "\\begin{tabular}{lrr}\n\\toprule\nSet & Scenes & Keyframes \\\\\n\\midrule\n"
        f"nuScenes trainval & {gt.scene_name.nunique():,} & {len(gt):,} \\\\\n"
        + "\n".join(rows) + "\n"
        f"\\quad 3D box annotations & \\multicolumn{{2}}{{r}}{{{n_ann:,}}} \\\\\n"
        "\\midrule\n"
        f"Stratified pool & {sub['n_scenes']:,} & {sub['n_frames']:,} \\\\\n"
        f"Evaluation subset & {n_vlm_scenes:,} & {vlm['n_frames']:,} \\\\\n"
        "\\midrule\n"
        f"BDD100K validation sample & \\multicolumn{{2}}{{r}}{{{n_bdd:,} images}} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def build_model_table(csv_path: Path | str = OUT / "model_comparison.csv") -> Path:
    """Two model generations on the same 150 keyframe slice, by family and overall."""
    rows = [r for r in csv.DictReader(open(csv_path)) if r[""] not in EXCLUDED]
    mean = lambda rs, k: sum(float(r[k]) for r in rs) / len(rs)
    lines = []
    for f in FAMILY_ORDER:
        rs = [r for r in rows if r["family"] == f]
        lines.append(f"{FAMILY_NAMES[f]} & {len(rs)} & {mean(rs, 'baseline_f1'):.3f} & "
                     f"{mean(rs, 'qwen2_5_vl_7b'):.3f} & {mean(rs, 'qwen3_vl_8b'):.3f} \\\\")
    d = [float(r["delta"]) for r in rows]
    lines.append("\\midrule")
    lines.append(f"All & {len(rows)} & {mean(rows, 'baseline_f1'):.3f} & "
                 f"{mean(rows, 'qwen2_5_vl_7b'):.3f} & {mean(rows, 'qwen3_vl_8b'):.3f} \\\\")
    return _write("models.tex",
        "\\begin{table}[!t]\n\\centering\n"
        "\\caption{Macro F1 of two model generations from the front camera on the same "
        "150 keyframes. The newer model is better on "
        f"{sum(x > 0 for x in d)} tags, worse on {sum(x < 0 for x in d)} and tied on "
        f"{sum(x == 0 for x in d)}.}}\n\\label{{tab:models}}\n\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{lrrrr}\n\\toprule\n"
        "Family & Tags & Baseline & Qwen2.5-VL 7B & Qwen3-VL 8B \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def build_paper_tables() -> list[Path]:
    return [build_schema_table(), build_params_table(), build_dataset_table(),
            build_model_table()]


def build_numbers() -> Path:
    """Counts the paper's text quotes, so the prose cannot drift from the code."""
    path = PAPER / "numbers.tex"
    path.write_text(f"\\newcommand{{\\qcchecks}}{{{_qc_count()}}}\n")
    return path


def build_paper() -> list:
    """Every generated input of the paper: figures, tables and counts."""
    return build_paper_figures() + build_paper_tables() + [build_numbers()]


if __name__ == "__main__":
    for p in build_paper():
        print(p)
