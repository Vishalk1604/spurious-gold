"""Density-based screening logic for Spurious-Gold.

    density = weight / volume   (g / cm^3)

compared against the expected band for the DECLARED karat.

This is a SCREENING GATE, not a karat assay. It reliably flags plated
base-metal, hollow, and lead-cored fakes (large density gap), but by physics
it CANNOT detect a tungsten core (tungsten 19.25 ~= gold 19.32) and cannot
resolve karat tightly (alloy bands overlap). Lead (11.34) is far lighter than
18K-24K gold, so a lead core reads LOW there, but it sits inside the 10K band.
See plan.md.
"""
from __future__ import annotations

import dataclasses
import math

# Practical density ranges (g/cm^3) per karat, accounting for common alloys.
KARAT_DENSITY = {
    "24K": (19.00, 19.32),
    "22K": (17.30, 18.00),
    "18K": (15.20, 16.90),   # yellow ~15.2-16.0; white (Pd) up to ~16.9
    "14K": (12.90, 14.60),
    "10K": (11.30, 13.00),
}

# For human-readable messaging only.
REFERENCE = {
    "gold_24k": 19.32, "tungsten": 19.25, "lead": 11.34,
    "silver": 10.49, "steel": 7.9, "brass": 8.5,
}


@dataclasses.dataclass
class Verdict:
    status: str            # GENUINE | PASS_WITH_CAVEAT | SUSPICIOUS | FAIL
    measured_density: float
    density_low: float     # measured density lower bound (from volume error)
    density_high: float    # measured density upper bound
    expected_low: float
    expected_high: float
    message: str


def measured_density(weight_g: float, volume_cm3: float) -> float:
    for name, x in (("weight", weight_g), ("volume", volume_cm3)):
        if not (math.isfinite(x) and x > 0):
            raise ValueError(f"{name} must be a positive number, got {x!r}")
    return weight_g / volume_cm3


def assess(weight_g: float, volume_cm3: float, declared_karat: str,
           vol_rel_err: float = 0.07) -> Verdict:
    """Decide a verdict.

    vol_rel_err: relative 1-sigma error on the estimated volume (e.g. 0.07 = 7%).
    Since density is inversely proportional to volume, this maps to a density band.
    """
    if declared_karat not in KARAT_DENSITY:
        raise ValueError(f"Unknown karat {declared_karat!r}; expected one of {list(KARAT_DENSITY)}")
    if not 0 <= vol_rel_err < 1:
        raise ValueError(f"vol_rel_err must be in [0, 1), got {vol_rel_err!r}")
    lo, hi = KARAT_DENSITY[declared_karat]
    rho = measured_density(weight_g, volume_cm3)
    # Over-estimating volume lowers density and vice-versa.
    rho_high = weight_g / (volume_cm3 * (1.0 - vol_rel_err))
    rho_low = weight_g / (volume_cm3 * (1.0 + vol_rel_err))

    if rho_high < lo * 0.90:
        status = "FAIL"
        msg = ("Density far below the declared-karat band -> likely gold-plated base "
               "metal, hollow, or lighter core. Reject / escalate.")
    elif rho_low > hi * 1.05:
        status = "SUSPICIOUS"
        msg = ("Density ABOVE the declared-karat band -> denser-than-expected core "
               "(such as tungsten) OR the true karat is higher than declared. Investigate.")
    elif rho_low <= hi and rho_high >= lo:
        # Measured band overlaps the expected band.
        status = "PASS_WITH_CAVEAT"
        msg = ("Density is consistent with the declared gold. CAVEAT: a tungsten core "
               "(19.25 g/cm3) cannot be excluded by density alone -- recommend an "
               "eddy-current conductivity check for high-value items.")
        if lo <= REFERENCE["lead"] <= hi:
            msg += (f" Lead (11.34 g/cm3) also falls inside the {declared_karat} band, so a "
                    "gold-plated lead piece would pass too.")
    else:
        status = "SUSPICIOUS"
        msg = "Density only marginally consistent with the declared karat. Re-measure / investigate."

    return Verdict(status, rho, rho_low, rho_high, lo, hi, msg)


# density (g/cm^3), high -> low, for reverse look-up
_KARAT_ORDER = ["24K", "22K", "18K", "14K", "10K"]


def nearest_karat(rho: float):
    """Reverse look-up: which gold karat does a MEASURED density point to?

    Returns (karat|None, label). Used both to name the likely karat when none was declared
    and to flag a declared-karat mismatch. This is a screening hint, not an assay -- alloy
    spread + our volume error make it coarse; karat bands are ~10 % apart in density.
    """
    if rho > KARAT_DENSITY["24K"][1] + 0.13:            # > ~19.45
        return None, (f"denser than pure gold ({rho:.1f} g/cm3) - likely a weight or volume "
                      f"error, so re-measure; a tungsten core cannot be excluded")
    if rho < KARAT_DENSITY["10K"][0] - 0.8:             # < ~10.5
        return None, (f"well below any gold karat ({rho:.1f} g/cm3) - likely gold-plated "
                      f"base metal or a hollow piece")
    for k in _KARAT_ORDER:                              # inside a standard band?
        lo, hi = KARAT_DENSITY[k]
        if lo <= rho <= hi:
            return k, f"consistent with {k} gold"
    mids = {k: sum(KARAT_DENSITY[k]) / 2 for k in _KARAT_ORDER}   # between bands -> nearest
    k = min(_KARAT_ORDER, key=lambda kk: abs(rho - mids[kk]))
    return k, f"closest to {k} (falls between standard karat bands, {rho:.1f} g/cm3)"


if __name__ == "__main__":
    # Quick sanity demo: a 10 cm^3 item declared 22K.
    for name, w in [("solid 22K", 176.0), ("plated brass", 92.0), ("tungsten core", 192.0)]:
        v = assess(weight_g=w, volume_cm3=10.0, declared_karat="22K")
        print(f"{name:14s} rho={v.measured_density:5.2f}  -> {v.status}: {v.message}")
