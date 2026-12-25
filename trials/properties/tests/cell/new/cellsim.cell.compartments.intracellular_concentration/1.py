import dataclasses
import enum
import inspect
import math
import typing

import numpy as np
import pytest

from cellsim.cell.compartments import intracellular_concentration


def _build(cls):
    """Build an input object from its constructor, using ordinary positive values."""
    hints = typing.get_type_hints(cls.__init__)
    if dataclasses.is_dataclass(cls):
        hints = {**typing.get_type_hints(cls), **hints}
    kwargs = {}
    for name, param in inspect.signature(cls).parameters.items():
        if param.default is not param.empty or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        hint = hints.get(name, float)
        if isinstance(hint, type) and issubclass(hint, enum.Enum):
            kwargs[name] = next(iter(hint))
        elif hint is str:
            kwargs[name] = "test"
        elif hint is bool:
            kwargs[name] = False
        elif hint is int:
            kwargs[name] = 1
        elif isinstance(hint, type) and hint is not float:
            kwargs[name] = _build(hint)
        else:
            kwargs[name] = 0.5
    return cls(**kwargs)


def _inputs():
    hints = typing.get_type_hints(intracellular_concentration)
    return _build(hints["perm"]), _build(hints["geom"])


def _c_in(c_out, t):
    perm, geom = _inputs()
    return intracellular_concentration(c_out, t, perm, geom)


def _tau():
    """Recover tau from the half-filling time, so no formula or units for tau are assumed."""
    lo, hi = -30.0, 30.0  # log10 of time in seconds
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _c_in(1.0, 10.0**mid) < 0.5:
            lo = mid
        else:
            hi = mid
    # 1 - exp(-t_half/tau) = 0.5  =>  tau = t_half / ln 2
    return 10.0 ** (0.5 * (lo + hi)) / math.log(2.0)


def test_zero_time_gives_zero_concentration():
    # C_out * (1 - exp(0)) = 0.01 * (1 - 1) = 0
    assert _c_in(0.01, 0.0) == pytest.approx(0.0, abs=1e-15)


def test_infinite_time_gives_external_concentration():
    # C_out * (1 - exp(-inf)) = 0.01 * (1 - 0) = 0.01
    assert _c_in(0.01, math.inf) == pytest.approx(0.01, rel=1e-12)


def test_very_long_time_approaches_external_concentration():
    # 0.01 * (1 - exp(-100)) = 0.01 to double precision
    assert _c_in(0.01, 100.0 * _tau()) == pytest.approx(0.01, rel=1e-12)


@pytest.mark.parametrize(
    "multiple, fraction",
    [
        (0.1, 0.09516258196404048),  # 1 - exp(-0.1) = 1 - 0.904837418035960
        (1.0, 0.6321205588285577),   # 1 - exp(-1) = 1 - 0.367879441171442
        (2.0, 0.8646647167633873),   # 1 - exp(-2) = 1 - 0.135335283236613
        (3.0, 0.950212931632136),    # 1 - exp(-3) = 1 - 0.049787068367864
        (5.0, 0.9932620530009145),   # 1 - exp(-5) = 1 - 0.006737946999085
    ],
)
def test_follows_single_exponential(multiple, fraction):
    # C_in(multiple * tau) = 0.01 * fraction
    assert _c_in(0.01, multiple * _tau()) == pytest.approx(0.01 * fraction, rel=1e-8)


@pytest.mark.parametrize("c_out", [1e-9, 1e-3, 0.15, 2.0])
def test_proportional_to_external_concentration(c_out):
    t = _tau()
    # C_out * (1 - exp(-1)) = C_out * 0.6321205588285577
    assert _c_in(c_out, t) == pytest.approx(c_out * 0.6321205588285577, rel=1e-8, abs=0.0)


def test_increases_with_time_and_stays_within_bounds():
    tau = _tau()
    values = np.array([_c_in(0.01, m * tau) for m in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0)])
    # 1 - exp(-t/tau) is strictly increasing and lies in (0, 1) for these times
    assert np.all(np.isfinite(values))
    assert np.all(np.diff(values) > 0)
    assert np.all(values > 0)
    assert np.all(values < 0.01)


# NOT SETTLED: how tau is calculated from `perm` and `geom` (formula and units) is not stated; which expression and units define it?
