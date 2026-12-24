"""The website's calculator must give the same verdict as the Python the station runs."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.density import KARAT_DENSITY, assess, nearest_karat

JS = Path(__file__).resolve().parent.parent / "site/assets/js/density.js"
CASES = [(rho / 10, k, e / 100) for rho in range(20, 260) for k in KARAT_DENSITY for e in (2, 8, 25)]

RUN = """
import { readFileSync } from 'node:fs';
const [js, cases] = JSON.parse(readFileSync(0, 'utf8'));
const m = await import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'));
console.log(JSON.stringify([m.KARAT, cases.map(([r, k, e]) => [m.assess(r, 1, k, e).status, m.nearestKarat(r)[0]])]));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_calculator_agrees_with_the_station():
    out = subprocess.run(["node", "--input-type=module", "-e", RUN], check=True, capture_output=True,
                         text=True, encoding="utf-8",
                         input=json.dumps([JS.read_text(encoding="utf-8"), CASES])).stdout
    bands, got = json.loads(out)
    assert {k: tuple(v) for k, v in bands.items()} == KARAT_DENSITY
    want = [[assess(r, 1.0, k, e).status.replace("PASS_WITH_CAVEAT", "PASS"), nearest_karat(r)[0]]
            for r, k, e in CASES]
    assert got == want
