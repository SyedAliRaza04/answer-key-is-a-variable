r"""Model inference checks — output parsing and the checkpointed runner.

Two defects from `docs/nuscens.py` are guarded here, because both silently produced
numbers rather than errors:

  parser    `re.search(r"\{[\s\S]+?\}", raw)` is NON-GREEDY. It stops at the first `}`, so
      nested JSON yields a truncated fragment, json.loads throws, a bare except swallows
      it, and EVERY TAG DEFAULTS TO FALSE. A model answering perfectly scored as if it
      had said no to everything.
  runner    results accumulated in a Python list. On a free GPU the session dies and the run
      is lost, so it is redone, so quota is spent twice.

Run:  ./venv/bin/python tests/test_vlm.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scenario_reference.vlm as V  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return deco


@check("test_nested_json_survives_the_non_greedy_regression")
def _():
    """THE regression. The old regex truncated this to `{"a": {"x": true}` and threw."""
    raw = '{"a": {"x": true}, "b": {"y": false}}'
    d, r = V.extract_json(raw)
    assert d == {"a": {"x": True}, "b": {"y": False}}, d
    assert r == "ok"


@check("test_json_is_found_inside_a_fence_and_after_prose")
def _():
    d, _ = V.extract_json('Here you go:\n```json\n{"a": {"x": true}}\n```\nHope that helps!')
    assert d == {"a": {"x": True}}, d


@check("test_a_brace_inside_a_string_does_not_end_the_object")
def _():
    """Depth counting must ignore braces in strings, which a regex cannot do."""
    d, _ = V.extract_json('{"note": "a } inside text", "x": true}')
    assert d == {"note": "a } inside text", "x": True}, d


@check("test_a_trailing_comma_is_repaired_and_reported_as_such")
def _():
    d, r = V.extract_json('{"a": true,}')
    assert d == {"a": True}, d
    assert r == "ok_after_trailing_comma_fix", r


@check("test_each_failure_mode_reports_a_distinct_reason")
def _():
    """Needs the rate AND the kind. One catch-all reason answers neither."""
    reasons = {V.extract_json(x)[1] for x in
               ("", "no json here", '{"a": true')}
    assert reasons == {"empty_output", "no_json_object", "unbalanced_braces"}, reasons


@check("test_a_missing_tag_is_reported_missing_and_never_defaults_to_false")
def _():
    """The whole reason the original numbers were meaningless. evaluation must be able to
    tell 'the model said no' from 'the model did not answer'."""
    vals, probs = V.coerce_tags({"g": {"a": True}}, ["a", "b", "c"])
    assert vals == {"a": True}, vals
    assert "missing:b" in probs and "missing:c" in probs, probs
    assert False not in vals.values(), "a missing tag was silently answered False"


@check("test_the_spellings_models_actually_emit_are_accepted")
def _():
    """Scoring a correct answer wrong for its formatting measures the parser."""
    vals, _ = V.coerce_tags(
        {"g": {"a": "yes", "b": "NO", "c": 1, "d": 0, "e": True}},
        ["a", "b", "c", "d", "e"])
    assert vals == {"a": True, "b": False, "c": True, "d": False, "e": True}, vals


@check("test_an_unparseable_value_is_flagged_not_guessed")
def _():
    vals, probs = V.coerce_tags({"g": {"a": "maybe"}}, ["a"])
    assert "a" not in vals
    assert any(p.startswith("unparseable:a") for p in probs), probs


@check("test_grouped_answers_are_flattened_so_group_names_do_not_matter")
def _():
    """Prompts group tags by scope for readability; scoring must not depend on the
    group keys, or renaming a group would silently break every result."""
    vals, _ = V.coerce_tags(
        {"ego_motion": {"is_turn_left": True},
         "visible_in_camera": {"cyclist": False}}, ["is_turn_left", "cyclist"])
    assert vals == {"is_turn_left": True, "cyclist": False}, vals


# --- the checkpointed runner ------------------------------------------------------------

class _Stub:
    """Backend that answers, then dies at `die_at` - a GPU session ending."""

    model_name = "stub"

    def __init__(self, die_at: int | None = None):
        self.calls, self.die_at = 0, die_at

    def generate(self, images, prompt, max_new_tokens=700, text=None):
        self.calls += 1
        if self.die_at is not None and self.calls > self.die_at:
            raise RuntimeError("session died")
        return '{"g": {"a": true, "b": false}}'


@check("test_run_batch_resumes_without_duplicating_rows")
def _():
    """The runner's resume contract: kill the runtime mid-run, restart, confirm it
    resumes and does not duplicate."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        toks = [f"t{i}" for i in range(10)]
        kw = dict(prompt_version="camera", out_jsonl=out,
                  images_for=lambda t: [], prompt_text="P", tags=["a", "b"],
                  progress=False)
        V.run_batch(_Stub(die_at=4), toks, **kw)          # dies partway
        first = [json.loads(l) for l in out.read_text().splitlines()]
        s2 = V.run_batch(_Stub(), toks, **kw)             # restart
        rows = [json.loads(l) for l in out.read_text().splitlines()]

    assert len(first) == 10, "every attempted frame must be recorded, failures included"
    assert s2["n_skipped"] == 4, f"only the 4 the model actually answered are done: {s2}"
    assert s2["n_run"] == 6, f"the 6 the crash ate must be retried: {s2}"
    # The retried frames append, so the 6 error rows are superseded by 6 good ones.
    good = [r for r in rows if not r["backend_error"]]
    assert len({r["sample_token"] for r in good}) == 10, \
        f"after resume every token must have a real answer, got {len(good)}"


@check("test_a_backend_exception_records_a_row_and_does_not_end_the_run")
def _():
    """One frame OOMing must not throw away the other 1,799."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        st = V.run_batch(_Stub(die_at=2), [f"t{i}" for i in range(5)],
                         prompt_version="v1", out_jsonl=out, images_for=lambda t: [],
                         prompt_text="P", tags=["a"], progress=False)
        rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 5, len(rows)
    assert st["n_backend_error"] == 3, st
    assert st["n_parse_fail"] == 0, "a backend crash is not a parse failure; the parse-failure rate " \
                                    "counts model output, not infrastructure"
    assert "RuntimeError" in rows[-1]["parse_reason"], rows[-1]["parse_reason"]


@check("test_a_crashed_frame_is_retried_not_counted_as_done")
def _():
    """Regression 2026-09-06. A row written because the BACKEND died is not a result.

    Counting it as complete meant a restart skipped exactly the frames the crash ate -
    the failure mode the checkpointing exists to prevent, reintroduced by the
    checkpointing itself."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        out.write_text(
            json.dumps({"sample_token": "t0", "backend_error": False}) + "\n" +
            json.dumps({"sample_token": "t1", "backend_error": True}) + "\n")
        assert V.completed_tokens(out) == {"t0"}, V.completed_tokens(out)


@check("test_a_torn_final_line_is_redone_not_treated_as_complete")
def _():
    """A killed session leaves a half-written line. Trusting it loses a frame silently."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        out.write_text('{"sample_token": "t0"}\n{"sample_token": "t1", "raw": "unte')
        assert V.completed_tokens(out) == {"t0"}


@check("test_every_row_carries_the_provenance_scoring_needs")
def _():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        V.run_batch(_Stub(), ["t0"], prompt_version="camera", out_jsonl=out,
                    images_for=lambda t: [], prompt_text="P", tags=["a", "b"],
                    progress=False)
        row = json.loads(out.read_text().splitlines()[0])
    for k in ("sample_token", "prompt_version", "model", "raw", "parse_reason",
              "values", "problems", "n_answered", "latency_s", "cpu_s", "backend_error"):
        assert k in row, f"row is missing {k}"
    assert row["raw"], "the raw output must be kept so evaluation can re-score without a GPU"


@check("test_rows_record_cpu_time_as_well_as_wall_clock")
def _():
    """Regression 2026-09-06. Wall clock counts time the machine spent ASLEEP.

    The model inference pilot reported a median 3,657 s per frame - 61 minutes - which looked like a
    catastrophic performance problem and was macOS Maintenance Sleep on a 60-minute
    cycle. Real generation is 27-35 s. Recording CPU time alongside makes the artefact
    detectable: a large wall/cpu ratio means the process was not running, not that the
    model was slow.
    """
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        V.run_batch(_Stub(), ["t0"], prompt_version="v1", out_jsonl=out,
                    images_for=lambda t: [], prompt_text="P", tags=["a"], progress=False)
        row = json.loads(out.read_text().splitlines()[0])
    assert "cpu_s" in row and isinstance(row["cpu_s"], (int, float)), row
    assert row["cpu_s"] >= 0


@check("test_no_backend_is_still_a_stub")
def _():
    """A bundle built while a backend is still a stub packages `raise
    NotImplementedError`, and the GPU session dies on it after the upload and the
    allocation. The guard: refuse to have a stub at all once the bundle step exists.
    """
    src = (Path(__file__).resolve().parent.parent / "scenario_reference" / "vlm.py").read_text()
    for cls in ("MLXBackend", "TransformersBackend"):
        body = src.split(f"class {cls}:", 1)[1].split("\nclass ", 1)[0]
        assert "raise NotImplementedError" not in body, (
            f"{cls} is a stub; build_inference_bundle would ship it and it would fail "
            "on the GPU after the upload")


@check("test_the_shipped_bundle_matches_the_current_source")
def _():
    """A bundle is a build artifact and goes stale silently.

    It sits in gitignored outputs/, so nothing else would notice that the .tar.gz on
    storage predates the fix being waited on. Skipped when no bundle exists.
    """
    import hashlib
    import json as _json

    root = Path(__file__).resolve().parent.parent
    mani = root / "outputs" / "inference_bundle_manifest.json"
    if not (root / "outputs" / "inference_bundle.tar.gz").exists() or not mani.exists():
        print("     (skip: no bundle built)")
        return
    recorded = _json.loads(mani.read_text())["sha256_12"]
    for name, want in recorded.items():
        got = hashlib.sha256((root / name).read_bytes()).hexdigest()[:12]
        assert got == want, (
            f"{name} changed since the bundle was built ({want} -> {got}); "
            "re-run scenario_reference.data.build_inference_bundle() and re-upload")



class _ScriptedBackend:
    """Returns a scripted sequence of raw replies, so the runner's failure handling can
    be exercised without a model. `model_name` is the provenance column run_batch reads."""

    model_name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def generate(self, images, prompt, max_new_tokens=700, text=None):
        r = self.replies[self.calls]
        self.calls += 1
        if isinstance(r, Exception):
            raise r
        return r


_GOOD = '{"a": true}'
_BANG = "!" * 40          # the degenerate all-'!' output, measured 2026-09-15


@check("test_run_batch_aborts_after_consecutive_failures_instead_of_burning_the_run")
def _():
    """Measured: Qwen2.5-VL emits all-'!' when the vision-token count runs too high, at a
    normal latency and with no exception. At 5 images that is EVERY frame, so without
    this the run spends its whole budget producing nothing."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        be = _ScriptedBackend([_BANG] * 10)
        try:
            V.run_batch(be, [f"t{i}" for i in range(10)], "five_frames", out,
                        images_for=lambda t: [], prompt_text="p", tags=["a"],
                        max_consecutive_failures=5, progress=False)
            raise AssertionError("run_batch did not abort on an all-failing run")
        except RuntimeError as e:
            assert "consecutive" in str(e), e
        assert be.calls == 5, f"aborted after {be.calls} calls, expected 5"


@check("test_the_failing_rows_are_written_before_the_abort")
def _():
    """An unparseable reply IS an observation and the parse-failure rate is built from it. A
    guard that aborts and loses the evidence would be worse than no guard, and the run
    must still resume from what it already paid for."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        be = _ScriptedBackend([_BANG] * 10)
        try:
            V.run_batch(be, [f"t{i}" for i in range(10)], "five_frames", out,
                        images_for=lambda t: [], prompt_text="p", tags=["a"],
                        max_consecutive_failures=5, progress=False)
        except RuntimeError:
            pass
        rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
        assert len(rows) == 5, f"{len(rows)} rows survived the abort, expected 5"
        assert all(r["raw"].startswith("!") for r in rows)
        assert V.completed_tokens(out) == {f"t{i}" for i in range(5)}, "resume would redo paid work"


@check("test_scattered_failures_do_not_trip_the_guard")
def _():
    """The measured parse-failure rate is 0.03% over 3,516 calls, and model inference's single
    truncation sat in an otherwise clean run. A guard that fired on isolated failures
    would abort a healthy run."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        replies = [_GOOD, _BANG, _GOOD, _BANG, _GOOD, _BANG, _GOOD, _BANG, _GOOD, _GOOD]
        be = _ScriptedBackend(replies)
        stats = V.run_batch(be, [f"t{i}" for i in range(10)], "camera", out,
                            images_for=lambda t: [], prompt_text="p", tags=["a"],
                            max_consecutive_failures=5, progress=False)
        assert stats["n_run"] == 10, stats
        assert stats["n_parse_fail"] == 4, stats
        assert be.calls == 10


@check("test_a_backend_error_streak_does_NOT_abort_the_run")
def _():
    """The guard counts PARSE failures only, and this is the regression that proves it.

    A first version counted backend errors too and broke
    `test_run_batch_resumes_without_duplicating_rows`, which deliberately simulates a
    session dying partway so every remaining frame writes an error row. That contract is
    required by the resume rule: the rows must exist for the restart to know what to retry.
    And the waste the guard exists to prevent does not occur here -- a dead backend
    raises immediately, so a full run of error rows costs seconds, not quota."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.jsonl"
        be = _ScriptedBackend([RuntimeError("CUDA error")] * 10)
        st = V.run_batch(be, [f"t{i}" for i in range(10)], "camera", out,
                         images_for=lambda t: [], prompt_text="p", tags=["a"],
                         max_consecutive_failures=3, progress=False)
        assert st["n_backend_error"] == 10, st
        assert st["n_parse_fail"] == 0, "a crash is not a parse failure "
        rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
        assert len(rows) == 10, f"{len(rows)} rows; every attempted frame must be recorded"
        assert V.completed_tokens(out) == set(), "error rows must not count as done"


@check("test_the_backend_is_not_hard_wired_to_one_model_family")
def _():
    """A TransformersBackend hard-coded to Qwen2_5_VLForConditionalGeneration cannot
    load Qwen3-VL-8B for the model-sensitivity slice, and the failure would read as
    'the alternative model does not run here'.

    The Auto class dispatches on the checkpoint config. The guard that matters is the
    other half: the DEFAULT model must still resolve to the class the five published arms
    were produced under, or those numbers quietly stop being comparable."""
    src = (Path(__file__).resolve().parent.parent / "scenario_reference" / "vlm.py").read_text()
    assert "Qwen2_5_VLForConditionalGeneration.from_pretrained" not in src, \
        "the loader is hard-wired to one architecture; model comparison cannot run"
    assert "AutoModelForImageTextToText" in src
    assert 'got == "Qwen2_5_VLForConditionalGeneration"' in src, \
        "nothing pins the default model to the class the published arms used"
    assert "torch_dtype=torch.float16" in src, "the T4 is Turing and has no bfloat16"


if __name__ == "__main__":
    for name, ok, err in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"\n        {err}" if err else ""))
    n = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{n}/{len(RESULTS)} VLM checks passed")
    sys.exit(0 if n == len(RESULTS) else 1)
