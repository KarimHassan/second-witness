import inspect
import math
import typing

import numpy as np
import pytest

from cellsim.cell.compartments import intracellular_concentration


def _build(cls):
    # The documentation gives no constructor for these inputs. Each required
    # argument is set to 1.0 (or "x" for a string). No expected value below
    # depends on which numbers are used here.
    kwargs = {}
    for name, p in inspect.signature(cls).parameters.items():
        if p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        kwargs[name] = "x" if p.annotation in (str, "str") else 1.0
    return cls(**kwargs)


def _inputs():
    hints = typing.get_type_hints(intracellular_concentration)
    return _build(hints["perm"]), _build(hints["geom"])


def _conc(C_out, t):
    perm, geom = _inputs()
    return intracellular_concentration(C_out, t, perm, geom)


def _half_time():
    # tau has no stated formula, so find the time where C_in = C_out / 2.
    # From the formula, this time is tau * ln(2).
    lo, hi = 1e-30, 1e30
    assert _conc(1.0, lo) < 0.5 < _conc(1.0, hi)
    for _ in range(200):
        mid = math.sqrt(lo) * math.sqrt(hi)
        if _conc(1.0, mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo) * math.sqrt(hi)


def test_zero_time_gives_zero():
    # 0.1 * (1 - exp(0)) = 0.1 * 0 = 0
    assert _conc(0.1, 0.0) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("C_out", [1e-9, 1e-3, 0.15, 2.0])
def test_infinite_time_gives_outside_concentration(C_out):
    # C_out * (1 - exp(-inf)) = C_out * (1 - 0) = C_out
    assert _conc(C_out, math.inf) == pytest.approx(C_out, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "multiple, fraction",
    [
        (0.5, 0.2928932188134525),  # 1 - 2**-0.5 = 1 - 0.7071067811865475
        (1.0, 0.5),                 # 1 - 2**-1
        (2.0, 0.75),                # 1 - 2**-2
        (3.0, 0.875),               # 1 - 2**-3
        (10.0, 0.9990234375),       # 1 - 2**-10 = 1 - 1/1024
    ],
)
def test_follows_single_exponential_approach(multiple, fraction):
    # t = multiple * tau * ln(2), so C_in / C_out = 1 - 2**-multiple
    t_half = _half_time()
    # 0.2 * fraction
    assert _conc(0.2, multiple * t_half) == pytest.approx(0.2 * fraction, rel=1e-9)


def test_early_time_is_linear_in_t():
    t_half = _half_time()
    # x = t / tau = 1e-6 * ln(2) = 6.931471805599453e-7
    # 1 - exp(-x) = x - x**2/2 = 6.931469403e-7
    assert _conc(1.0, 1e-6 * t_half) == pytest.approx(6.931469403e-7, rel=1e-6, abs=0.0)


def test_scales_linearly_with_outside_concentration():
    t = _half_time()
    # 1e-6 * 0.5 = 5e-7
    assert _conc(1e-6, t) == pytest.approx(5e-7, rel=1e-9, abs=0.0)
    # 3.0 * 0.5 = 1.5
    assert _conc(3.0, t) == pytest.approx(1.5, rel=1e-9)


def test_zero_outside_concentration_gives_zero():
    # 0 * (1 - exp(-t/tau)) = 0
    assert _conc(0.0, _half_time()) == 0.0


def test_rises_monotonically_and_stays_within_bounds():
    t_half = _half_time()
    values = np.array([_conc(1.0, m * t_half) for m in np.linspace(0.0, 20.0, 81)])
    assert np.all(np.diff(values) > 0.0)
    # 0 <= 1 - exp(-t/tau) <= 1
    assert np.all((values >= 0.0) & (values <= 1.0))


# NOT SETTLED: the documentation gives no formula for τ, so its absolute value is untested; how is τ calculated from `perm` and `geom` (which volume, area and permeability, in what units)?
