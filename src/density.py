"""Density-based screening logic for Spurious-Gold.

    density = weight / volume   (g / cm^3)

compared against the expected band for the DECLARED karat.

This is a SCREENING GATE, not a karat assay. It reliably flags plated
base-metal, hollow, and lead-cored fakes (large density gap), but by physics
it CANNOT detect a tungsten core (tungsten 19.25 ~= gold 19.32) and cannot
resolve karat tightly (alloy bands overlap). See plan.md.
"""
from __future__ import annotations

import dataclasses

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
    return weight_g / volume_cm3


def assess(weight_g: float, volume_cm3: float, declared_karat: str,
           vol_rel_err: float = 0.07) -> Verdict:
    """Decide a verdict.

    vol_rel_err: relative 1-sigma error on the estimated volume (e.g. 0.07 = 7%).
    Since density is inversely proportional to volume, this maps to a density band.
    """
    if declared_karat not in KARAT_DENSITY:
        raise ValueError(f"Unknown karat {declared_karat!r}; expected one of {list(KARAT_DENSITY)}")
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
               "(tungsten/lead) OR the true karat is higher than declared. Investigate.")
    elif rho_low <= hi and rho_high >= lo:
        # Measured band overlaps the expected band.
        status = "PASS_WITH_CAVEAT"
        msg = ("Density is consistent with the declared gold. CAVEAT: a tungsten core "
               "(19.25 g/cm3) cannot be excluded by density alone -- recommend an "
               "eddy-current conductivity check for high-value items.")
    else:
        status = "SUSPICIOUS"
        msg = "Density only marginally consistent with the declared karat. Re-measure / investigate."

    return Verdict(status, rho, rho_low, rho_high, lo, hi, msg)


if __name__ == "__main__":
    # Quick sanity demo: a 10 cm^3 item declared 22K.
    for name, w in [("solid 22K", 176.0), ("plated brass", 92.0), ("tungsten core", 192.0)]:
        v = assess(weight_g=w, volume_cm3=10.0, declared_karat="22K")
        print(f"{name:14s} rho={v.measured_density:5.2f}  -> {v.status}: {v.message}")
