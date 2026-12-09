"""Closed-form line calculators. Good to a few percent; the field solver gives final numbers.

``microstrip`` and ``stripline`` take the strip alone over its planes;
``grounded_cpw`` adds same-layer ground on both sides (conductor-backed
coplanar waveguide). Which one applies to a track segment is decided in
:mod:`metaclaw_board.coplanar` from the copper measured beside it.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, DecimalException

C0 = 299792458.0


def microstrip(w, h, eps_r):
    """Hammerstad closed form, zero strip thickness. Returns (Z0 ohm, eps_eff)."""
    u = max(w / h, 1e-6)
    if u <= 1:
        ee = (eps_r + 1) / 2 + (eps_r - 1) / 2 * ((1 + 12 / u) ** -0.5 + 0.04 * (1 - u) ** 2)
        z0 = 60 / math.sqrt(ee) * math.log(8 / u + u / 4)
    else:
        ee = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 12 / u) ** -0.5
        z0 = 120 * math.pi / (math.sqrt(ee) * (u + 1.393 + 0.667 * math.log(u + 1.444)))
    return z0, ee


def k_ratio(m, m1):
    """K(k)/K(k') for a modulus k given as ``m`` = k**2 and ``m1`` = 1 - k**2 = k'**2.

    Both parameters are passed so that neither is formed by the cancellation
    1 - m near k = 1 or k = 0; callers compute them in a stable form.
    ``scipy.special.ellipkm1(p)`` is K at parameter 1 - p, accurate for small p,
    so K(k) = ellipkm1(m1) and K(k') = ellipkm1(m) on the whole range. A
    parameter that underflowed to 0 is clamped to 1e-300; the clamp changes the
    ratio only for k or k' below 1e-150, far outside any board geometry.
    """
    from scipy.special import ellipkm1
    m, m1 = max(float(m), 1e-300), max(float(m1), 1e-300)
    return float(ellipkm1(m1) / ellipkm1(m))


def _log_cosh(x):
    return x + math.log1p(math.exp(-2 * x)) - math.log(2)


def grounded_cpw(w, gap, h, eps_r):
    """Conductor-backed (grounded) coplanar waveguide. Returns (Z0 ohm, eps_eff).

    Quasi-static conformal mapping with zero strip thickness (B. C. Wadell,
    *Transmission Line Design Handbook*, Artech House 1991, coplanar waveguide
    with ground plane; R. N. Simons, *Coplanar Waveguide Circuits, Components,
    and Systems*, Wiley 2001, ch. 2, conductor-backed coplanar waveguide):

        a = w/2, b = w/2 + gap, k = a/b, k1 = tanh(pi a / 2h) / tanh(pi b / 2h)
        q = [K(k1)/K(k1')] / [K(k)/K(k')]
        eps_eff = (1 + eps_r q) / (1 + q)
        Z0 = 60 pi / sqrt(eps_eff) / (K(k)/K(k') + K(k1)/K(k1'))

    Limits: quasi-static (no dispersion), zero copper thickness, side grounds
    of infinite width, equal gaps on both sides, no solder mask, ideal backing
    plane at distance h. The air region is mapped to the coplanar grounds only,
    so the closed form ignores the strip's air fringing to the backing plane: it
    is accurate for gaps below about h and runs above the microstrip value from
    about 1.6 h (eps_eff tends to eps_r, not to the microstrip value, as the gap
    grows). :mod:`metaclaw_board.coplanar` therefore never applies it above the
    microstrip value.
    """
    if not (w > 0 and gap > 0 and h > 0 and eps_r >= 1):
        raise ValueError("grounded_cpw needs w > 0, gap > 0, h > 0 and eps_r >= 1")
    a, b = w / 2, w / 2 + gap
    k = a / b
    m, m1 = k * k, gap * (gap + w) / (b * b)            # 1 - k^2 = (b - a)(b + a) / b^2
    xa, xb = math.pi * a / (2 * h), math.pi * b / (2 * h)
    ta, tb = math.tanh(xa), math.tanh(xb)
    n = (ta / tb) ** 2
    # 1 - k1^2 = (tb - ta)(tb + ta) / tb^2 with tb - ta = sinh(xb - xa) / (cosh xa cosh xb),
    # evaluated in logs so that it neither cancels nor overflows for wide strips.
    d = xb - xa
    log_sinh = d + math.log(-math.expm1(-2 * d)) - math.log(2)
    log_n1 = log_sinh - _log_cosh(xa) - _log_cosh(xb) + math.log(ta + tb) - 2 * math.log(tb)
    if log_n1 < -650:
        # k1' underflows: K(k1) = ln(4/k1'), K(k1') = pi/2 to double precision.
        r1 = (math.log(16) - log_n1) / math.pi
    else:
        r1 = k_ratio(n, math.exp(log_n1))
    r = k_ratio(m, m1)
    q = r1 / r
    eps_eff = (1 + eps_r * q) / (1 + q)
    return 60 * math.pi / math.sqrt(eps_eff) / (r + r1), eps_eff


def stripline(w, b, eps_r):
    """Symmetric stripline between planes b apart, zero strip thickness. Returns (Z0 ohm, eps_eff)."""
    x = w / b
    we = x if x > 0.35 else x - (0.35 - x) ** 2
    return 30 * math.pi / math.sqrt(eps_r) / (max(we, 1e-3) + 0.441), eps_r


def parse_value(text, kind=None):
    """Parse a complete R/L/C value, returning its SI value or ``None``.

    An explicit unit, engineering prefix or R notation is required. Bare
    digits, part numbers, voltage labels and trailing prose are never values.
    ``kind`` is optionally R, C or L and checks any explicit unit; a bare
    prefix (``100n``) inherits that kind. A slash may introduce only a voltage
    rating, as in ``100n/16V``. Nonfinite and underflowing values are refused.
    """
    if kind not in (None, "R", "C", "L"):
        raise ValueError("value kind must be R, C or L")
    if not isinstance(text, str):
        return None
    s = text.strip()
    if "/" in s:
        pieces = s.split("/")
        if len(pieces) != 2 or not re.fullmatch(r"\s*\d+(?:\.\d+)?\s*V\s*", pieces[1]):
            return None
        s = pieces[0].strip()
    # Keep suffix case significant: m and M, f and F have different meanings.
    match = re.fullmatch(
        r"(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s*(?P<prefix>[fpnuµμmkKMGRr]?)\s*(?P<unit>F|H|Ω|[Oo][Hh][Mm][Ss]?)?", s)
    exponent = {"f": -15, "p": -12, "n": -9, "u": -6, "µ": -6,
                "μ": -6, "m": -3, "k": 3, "K": 3, "M": 6, "G": 9,
                "R": 0, "r": 0, "": 0}
    if match:
        number, prefix, unit = match.group("number", "prefix", "unit")
        if not prefix and not unit:
            return None
    else:
        # Decimal-marker notation: 4k7, 4R7, 4n7F, R47.
        match = re.fullmatch(r"(\d*)([fpnuµμmkKMGRr])(\d+)\s*(F|H|Ω|[Oo][Hh][Mm][Ss]?)?", s)
        if not match:
            return None
        whole, prefix, fraction, unit = match.groups()
        number = (whole or "0") + "." + fraction
    explicit_kind = "R" if prefix in ("R", "r") or unit and unit not in ("F", "H") else {"F": "C", "H": "L"}.get(unit)
    if prefix in ("R", "r") and unit in ("F", "H"):
        return None
    if kind is not None and explicit_kind is not None and kind != explicit_kind:
        return None
    try:
        # Build the decimal exponent directly: context-rounded scaleb could
        # erase a nonzero value before the float underflow check below.
        digits = Decimal(number).as_tuple()
        exact = Decimal((digits.sign, digits.digits, digits.exponent + exponent[prefix]))
        value = float(exact)
    except (DecimalException, OverflowError, ValueError):
        return None
    return value if math.isfinite(value) and (value != 0 or exact == 0) else None
