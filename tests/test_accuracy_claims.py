"""Re-derives the headline accuracy from the committed data, and checks that the website
shows the same numbers. If the regressor or the data changes, this says what to update."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.density import assess
from src.regressor import train_real_regressor as trr

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def loo():
    return trr.loo(trr.load(trr.REAL_CSV))


def test_leave_one_object_out_error_on_real_gold(loo):
    assert loo["n"] == 12 and loo["n_abstain"] == 0
    assert loo["median_pct"] == pytest.approx(9.3, abs=0.1)
    assert loo["mean_pct"] == pytest.approx(10.3, abs=0.1)
    assert loo["p90_pct"] == pytest.approx(14.8, abs=0.1)


def test_error_does_not_hinge_on_tiny_measurement_changes():
    """The correction this replaced swung between 7% and 15% median under the same 1% noise."""
    real, rng = trr.load(trr.REAL_CSV), np.random.default_rng(0)
    medians = [trr.loo(trr.jitter(real, 0.01, rng))["median_pct"] for _ in range(30)]
    assert 8 < min(medians) and max(medians) < 11.5


def test_correction_holds_flat_far_outside_what_it_was_fitted_on():
    real = trr.load(trr.REAL_CSV)
    model = trr.fit(real)
    flattest = min(r["_X"][1] for r in real)
    assert model.predict([[1.0, flattest / 5]])[0] == model.predict([[1.0, flattest / 50]])[0]


def test_every_genuine_piece_passes_when_judged_by_a_fit_that_never_saw_it():
    real = trr.load(trr.REAL_CSV)
    for r in real:
        model = trr.fit([q for q in real if q is not r])
        volume = r["_vh"] * np.exp(model.predict([r["_X"]])[0])
        meta = json.loads((ROOT / "dataset/real" / r["object"][-2:] / "meta.json").read_text())
        assert assess(meta["weight_g"], volume, meta["declared_karat"], vol_rel_err=0.25).status.startswith("PASS")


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
