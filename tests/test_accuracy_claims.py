"""Re-derives the headline accuracy from the committed data, and checks that the website
shows the same numbers. If the regressor or the data changes, this says what to update."""
import re
from pathlib import Path

import pytest

from src.regressor import train_real_regressor as trr

ROOT = Path(__file__).resolve().parent.parent
SHIPPED_ANCHOR_WEIGHT = 20


@pytest.fixture(scope="module")
def loo():
    return trr.loo(trr.load(trr.PRIOR_CSV), trr.load(trr.REAL_CSV), SHIPPED_ANCHOR_WEIGHT)


def test_leave_one_object_out_error_on_real_gold(loo):
    assert loo["n"] == 12 and loo["n_abstain"] == 0
    assert loo["median_pct"] == pytest.approx(7.75, abs=0.1)
    assert loo["mean_pct"] == pytest.approx(10.8, abs=0.1)
    assert loo["p90_pct"] == pytest.approx(24.9, abs=0.1)


def test_website_chart_matches_the_data(loo):
    js = (ROOT / "site/assets/js/main.js").read_text(encoding="utf-8")
    table = js[js.index("const LOO = ["):js.index("const MEDIAN")]
    shown = {m[0]: float(m[1]) for m in re.findall(r"\['(\d\d)', '\w+', [\d.]+, ([\d.]+)\]", table)}
    data = {k.removeprefix("realgold_"): v for k, v in loo["per_object_pct"].items()}
    assert shown == pytest.approx(data, abs=0.15)
    assert float(re.search(r"const MEDIAN = ([\d.]+)", js)[1]) == pytest.approx(loo["median_pct"], abs=0.1)


def test_no_script_depends_on_one_computers_drive():
    bad = [str(p.relative_to(ROOT)) for d in ("src", "web", "scripts") for p in (ROOT / d).rglob("*.py")
           if re.search(r"""["'][A-Z]:[/\\]+Spurious-Gold""", p.read_text(encoding="utf-8"))]
    assert not bad
