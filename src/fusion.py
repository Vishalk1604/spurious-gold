"""Multi-method fusion verdict for Lumina.

"Don't rely on one method." Density screening alone gives a coarse karat band + a fake
screen, and it is blind to tungsten. So we FUSE independent signals, each seeing something
different, and -- crucially -- we report their AGREEMENT. Disagreement is the fraud signal.

Inputs (all optional; use whatever the capture provided):
  density      : src.density.Verdict (weight / volume vs declared-karat band)
  magnet_pull  : bool  -- strong neodymium pull => ferromagnetic core => hard fail
  conductivity : {"status": "gold"|"low"|"base"|"tungsten", "reading": str}  (eddy-current)
  hallmark     : {"karat": "22K", "huid": bool, "text": str}                  (OCR)
  color        : {"karat": "22K", "confidence": float}                        (calibrated colour)
  volume_low_confidence : bool

Output: a FusionVerdict with an overall status, a per-method evidence list (what each said
and whether it agrees), a best-supported karat, and honest caveats.

We NEVER claim a single-method karat assay: near-boundary / conflicting cases resolve to
REFER_TO_ASSAY. See plan.md (fraud family 1 = spurious gold; amalgamation vs plating).
"""
from __future__ import annotations

import dataclasses
from typing import Optional

from src.density import KARAT_DENSITY

KARAT_ORDER = ["10K", "14K", "18K", "22K", "24K"]
# severity: higher wins when several rules fire
_SEV = {"GENUINE": 0, "PASS_WITH_CAVEAT": 1, "LOW_CONFIDENCE": 2,
        "REFER_TO_ASSAY": 3, "SUSPICIOUS": 4, "FAIL": 5}


@dataclasses.dataclass
class FusionVerdict:
    status: str
    headline: str
    karat_estimate: Optional[str]
    evidence: list          # list[dict]: {method, reading, agrees}
    caveats: list           # list[str]

    def to_dict(self):
        return dataclasses.asdict(self)


def karat_from_density(rho: float):
    """Karat band(s) whose density range contains rho (best-supported karat from density)."""
    hits = [k for k, (lo, hi) in KARAT_DENSITY.items() if lo <= rho <= hi]
    if hits:
        return sorted(hits, key=KARAT_ORDER.index)
    # nearest band by distance to its midpoint
    mid = {k: (lo + hi) / 2 for k, (lo, hi) in KARAT_DENSITY.items()}
    return [min(mid, key=lambda k: abs(mid[k] - rho))]


def _karat_gap(a, b):
    if a in KARAT_ORDER and b in KARAT_ORDER:
        return abs(KARAT_ORDER.index(a) - KARAT_ORDER.index(b))
    return None


def fuse(declared_karat=None, density=None, magnet_pull=None, conductivity=None,
         hallmark=None, color=None, volume_low_confidence=False) -> FusionVerdict:
    findings = []          # (status, reason)
    evidence = []
    caveats = []

    # ---- 1. magnet: ferromagnetic => hard fail -----------------------------------
    if magnet_pull is not None:
        if magnet_pull:
            findings.append(("FAIL", "Strong magnetic pull — contains a ferromagnetic metal; gold is not magnetic."))
            evidence.append({"method": "magnet", "reading": "attracts a magnet", "agrees": False})
        else:
            evidence.append({"method": "magnet", "reading": "no magnetic pull", "agrees": True})

    # ---- 2. density band + fake screen -------------------------------------------
    dens_karats = None
    if density is not None:
        rho = density.measured_density
        dens_karats = karat_from_density(rho)
        rd = f"rho={rho:.2f} g/cm3 (band {density.density_low:.2f}-{density.density_high:.2f})"
        if density.status == "FAIL":
            findings.append(("FAIL", "Density far below the declared-karat band — plated/hollow/base-metal fake."))
            evidence.append({"method": "density", "reading": rd + " — far below band", "agrees": False})
        elif density.status == "SUSPICIOUS":
            findings.append(("SUSPICIOUS", "Density inconsistent with declared karat — investigate."))
            evidence.append({"method": "density", "reading": rd + " — outside band", "agrees": False})
        else:  # PASS_WITH_CAVEAT
            evidence.append({"method": "density", "reading": rd + f" — consistent (≈{'/'.join(dens_karats)})", "agrees": True})
            caveats.append("Density alone cannot exclude a tungsten core (19.25 ≈ gold).")

    # ---- 3. conductivity: tungsten + base-metal + karat consistency ---------------
    if conductivity is not None:
        st = conductivity.get("status")
        rr = conductivity.get("reading", st or "")
        if st == "base":
            findings.append(("FAIL", "Conductivity matches a base metal, not gold."))
            evidence.append({"method": "conductivity", "reading": rr, "agrees": False})
        elif st in ("tungsten", "low"):
            findings.append(("SUSPICIOUS", "Conductivity too low for the declared gold — possible dense core (tungsten) or amalgamation."))
            evidence.append({"method": "conductivity", "reading": rr, "agrees": False})
            caveats = [c for c in caveats if "tungsten" not in c.lower()]  # conductivity addresses it
        elif st == "gold":
            evidence.append({"method": "conductivity", "reading": rr, "agrees": True})
            caveats = [c for c in caveats if "tungsten" not in c.lower()]  # tungsten now excluded
        else:
            evidence.append({"method": "conductivity", "reading": rr, "agrees": None})

    # ---- 4. karat cross-check across declared / density / hallmark / colour --------
    claims = {}
    if declared_karat:
        claims["declared"] = declared_karat
    if dens_karats:
        claims["density"] = dens_karats[0]
    if hallmark and hallmark.get("karat"):
        claims["hallmark"] = hallmark["karat"]
        evidence.append({"method": "hallmark",
                         "reading": f"stamped {hallmark.get('text', hallmark['karat'])}"
                                    + (" · HUID present" if hallmark.get("huid") else ""),
                         "agrees": None})
    if color and color.get("karat"):
        claims["color"] = color["karat"]
        evidence.append({"method": "color",
                         "reading": f"colour ≈ {color['karat']} (conf {color.get('confidence', 0):.0%})",
                         "agrees": None})

    ref = claims.get("declared") or claims.get("hallmark")
    if ref:
        for src, k in claims.items():
            gap = _karat_gap(k, ref)
            if gap is not None and gap >= 2:
                findings.append(("SUSPICIOUS", f"Karat conflict: {src} ≈ {k} vs {ref} — declared karat not supported."))
            elif gap == 1:
                findings.append(("REFER_TO_ASSAY", f"Karat borderline: {src} ≈ {k} vs {ref} — one band apart."))
        # mark agreement on the evidence rows
        for e in evidence:
            if e["method"] in ("hallmark", "color") and e["agrees"] is None:
                k = claims.get(e["method"])
                g = _karat_gap(k, ref)
                e["agrees"] = (g == 0) if g is not None else None

    # ---- 5. volume confidence -----------------------------------------------------
    if volume_low_confidence:
        findings.append(("LOW_CONFIDENCE", "Volume estimate is low-confidence (small/degenerate piece or too few clean views)."))

    # ---- resolve ------------------------------------------------------------------
    if not findings:
        status, reason = "PASS_WITH_CAVEAT", "All available checks are consistent with the declared gold."
    else:
        status, reason = max(findings, key=lambda f: _SEV[f[0]])
    # promote a clean pass to GENUINE only when conductivity has excluded tungsten
    if status == "PASS_WITH_CAVEAT" and conductivity and conductivity.get("status") == "gold" \
            and not any(c for c in caveats):
        status, reason = "GENUINE", "Density and conductivity both consistent with the declared gold; tungsten excluded."

    karat = None
    if ref and _SEV[status] < _SEV["SUSPICIOUS"]:
        karat = ref
    elif dens_karats:
        karat = dens_karats[0]

    return FusionVerdict(status=status, headline=reason, karat_estimate=karat,
                         evidence=evidence, caveats=caveats)


if __name__ == "__main__":
    from src.density import assess
    scen = [
        ("genuine 22K, conductivity gold, stamp 22K",
         dict(declared_karat="22K", density=assess(22.3, 1.2636, "22K"),
              magnet_pull=False, conductivity={"status": "gold", "reading": "≈ gold band"},
              hallmark={"karat": "22K", "huid": True, "text": "22K916"})),
        ("plated brass (light)", dict(declared_karat="22K", density=assess(12.0, 1.2636, "22K"), magnet_pull=False)),
        ("magnetic core", dict(declared_karat="22K", density=assess(22.3, 1.2636, "22K"), magnet_pull=True)),
        ("tungsten core (density ok, conductivity low)",
         dict(declared_karat="22K", density=assess(22.3, 1.2636, "22K"),
              conductivity={"status": "tungsten", "reading": "≈ 31% IACS, far below gold"})),
        ("karat mismatch: stamp 22K but density 18K",
         dict(declared_karat="22K", density=assess(20.0, 1.2636, "22K"),
              hallmark={"karat": "22K", "text": "22K"}, color={"karat": "18K", "confidence": 0.8})),
        ("low-confidence volume", dict(declared_karat="22K", volume_low_confidence=True)),
    ]
    for name, kw in scen:
        v = fuse(**kw)
        print(f"\n### {name}\n  => {v.status}: {v.headline}  (karat: {v.karat_estimate})")
        for e in v.evidence:
            mark = {True: "OK", False: "XX", None: "  "}[e["agrees"]]
            print(f"     [{mark}] {e['method']:12s} {e['reading']}")
        for c in v.caveats:
            print(f"     (caveat) {c}")
