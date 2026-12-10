"""Paper checks: the paper's generated tables and counts come from the code, not from typing.

Each table is rebuilt into a scratch folder and compared byte for byte with the committed
one, so an edit to a table that bypasses its generator, or a generator change that nobody
rebuilt, fails here. The count the text quotes is compared with the tests it counts.

Run directly:  ./venv/bin/python tests/test_paper.py
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scenario_reference.paper as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _rebuilt(builder, name: str) -> str:
    """Run one table builder against a scratch paper folder and return its text."""
    real = P.PAPER
    with tempfile.TemporaryDirectory() as tmp:
        P.PAPER = Path(tmp)
        try:
            builder()
            return (Path(tmp) / "tables" / name).read_text()
        finally:
            P.PAPER = real


def test_the_tag_and_parameter_tables_match_their_generators():
    for builder, name in ((P.build_schema_table, "schema.tex"),
                          (P.build_params_table, "params.tex"),
                          (P.build_model_table, "models.tex")):
        assert _rebuilt(builder, name) == (ROOT / "paper/tables" / name).read_text(), \
            f"paper/tables/{name} differs from what its generator writes"


def test_the_dataset_table_matches_its_generator_when_the_caches_exist():
    """Needs the ground truth cache and the nuScenes annotations; skipped without them."""
    if not (P.OUT / "ground_truth.parquet").exists() or \
            not (ROOT / "data/nuscenes/v1.0-trainval/sample_annotation.json").exists():
        print("        (skipped: ground truth cache or nuScenes not present)")
        return
    assert _rebuilt(P.build_dataset_table, "dataset.tex") == \
        (ROOT / "paper/tables/dataset.tex").read_text()


def test_the_quoted_check_count_is_the_number_of_checks():
    quoted = re.search(r"\\qcchecks\}\{(\d+)\}", (ROOT / "paper/numbers.tex").read_text())
    assert quoted, "paper/numbers.tex does not define \\qcchecks"
    assert int(quoted.group(1)) == P._qc_count(), \
        f"the paper quotes {quoted.group(1)} checks, the tests hold {P._qc_count()}"


tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}\n        {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} paper checks passed")
    sys.exit(1 if failed else 0)
