import copy

import pytest

from src.fingerprint import match
from web.turntable import TurntableError, _normalize_base

RING = {"name": "ring", "volume_cm3": 0.31, "weight_g": 5.51,
        "shape": {"bbox_z_cm": 1.1, "bbox_horiz_min_cm": 2.2, "bbox_horiz_max_cm": 2.4,
                  "fill_ratio": 0.1, "flatness": 0.46, "aspect_long": 1.09}}


def changed(**kw):
    fp = copy.deepcopy(RING)
    fp.update(kw)
    return fp


def test_same_piece_matches():
    assert match(RING, changed(volume_cm3=0.32, weight_g=5.53))["status"] == "MATCH"


def test_lighter_look_alike_is_a_mismatch():
    assert match(RING, changed(weight_g=2.66))["status"] == "MISMATCH"


def test_borderline_volume_asks_for_a_rescan():
    assert match(RING, changed(volume_cm3=0.31 * 1.15))["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("raw", ["192.168.1.50", " 192.168.1.50/ ", "http://192.168.1.50/rotate?deg=1"])
def test_turntable_address_is_normalised(raw):
    assert _normalize_base(raw) == "http://192.168.1.50"


def test_empty_turntable_address_is_rejected():
    with pytest.raises(TurntableError):
        _normalize_base("  ")
