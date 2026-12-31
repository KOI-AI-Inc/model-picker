"""Regenerate shared/parity-cases.json from the Python implementation. Review the diff before committing."""
import json
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
from helpers import SHARED, fixture_picker, load, run_case

with tempfile.TemporaryDirectory() as tmp:
    picker = fixture_picker(Path(tmp))
    cases = [{"input": c, "expected": run_case(picker, c)} for c in load("parity-inputs.json")]
(SHARED / "parity-cases.json").write_text(json.dumps(cases, indent=2) + "\n")
for c in cases:
    print(json.dumps(c["input"]), "\n   ->", json.dumps(c["expected"]))
