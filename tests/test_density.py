import math

import pytest

from src.density import KARAT_DENSITY, assess, nearest_karat
from web.pipeline import CAPTURE_VOL_REL_ERR, _apply_density


@pytest.mark.parametrize("karat", KARAT_DENSITY)
@pytest.mark.parametrize("err", [0.0, 0.07, CAPTURE_VOL_REL_ERR])
def test_genuine_piece_passes_its_own_karat(karat, err):
    rho = sum(KARAT_DENSITY[karat]) / 2
    assert assess(rho * 0.3, 0.3, karat, err).status == "PASS_WITH_CAVEAT"
    assert nearest_karat(rho)[0] == karat


@pytest.mark.parametrize("err", [0.07, CAPTURE_VOL_REL_ERR])
def test_plated_brass_fails_even_with_the_wide_phone_band(err):
    assert assess(8.5 * 0.3, 0.3, "22K", err).status == "FAIL"


def test_lead_core_reads_low_not_high():
    v = assess(11.34, 1.0, "22K")
    assert v.status == "FAIL"
    dense = assess(25.0, 1.0, "22K")
    assert dense.status == "SUSPICIOUS"
    assert "lead" not in dense.message.lower()
    assert "lead" not in nearest_karat(25.0)[1].lower()


def test_lead_inside_the_10k_band_is_disclosed():
    v = assess(11.34, 1.0, "10K")
    assert v.status == "PASS_WITH_CAVEAT" and "Lead" in v.message
    assert "Lead" not in assess(17.6, 1.0, "22K").message


def test_tungsten_sold_as_24k_passes_with_the_caveat():
    v = assess(19.25, 1.0, "24K")
    assert v.status == "PASS_WITH_CAVEAT" and "tungsten" in v.message


@pytest.mark.parametrize("w,v", [(0, 1), (-5, 1), (5, 0), (5, -1), (math.nan, 1), (5, math.inf)])
def test_impossible_readings_are_rejected(w, v):
    with pytest.raises(ValueError):
        assess(w, v, "22K")


def test_bad_karat_and_error_are_rejected():
    with pytest.raises(ValueError):
        assess(5, 0.3, "23K")
    with pytest.raises(ValueError):
        assess(5, 0.3, "22K", vol_rel_err=1.0)


def test_wrong_declared_karat_is_flagged():
    d = _apply_density({}, 0.3128, False, 5.51, "24K")["density"]
    assert d["estimated_karat"] == "22K" and "karat_mismatch" in d
    d = _apply_density({}, 0.3128, False, 5.51, "22K")["density"]
    assert "karat_mismatch" not in d


def test_no_karat_gives_an_estimate_and_low_confidence_gives_nothing():
    assert _apply_density({}, 0.3128, False, 5.51, None)["density"]["status"] == "KARAT_ESTIMATE"
    assert "density" not in _apply_density({}, None, True, 5.51, "22K")
