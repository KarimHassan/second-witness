import numpy as np
import pytest

from src.quantlib.attribution import BrinsonResult, SectorEffect


def _two_sector_result():
    # R_p = 0.6*0.10 + 0.4*0.03 = 0.072
    # R_b = 0.5*0.08 + 0.5*0.04 = 0.060
    sectors = (
        SectorEffect(
            sector="A",
            portfolio_weight=0.6,
            benchmark_weight=0.5,
            portfolio_return=0.10,
            benchmark_return=0.08,
            allocation=0.002,   # (0.6-0.5)*(0.08-0.06)
            selection=0.010,    # 0.5*(0.10-0.08)
            interaction=0.002,  # (0.6-0.5)*(0.10-0.08)
        ),
        SectorEffect(
            sector="B",
            portfolio_weight=0.4,
            benchmark_weight=0.5,
            portfolio_return=0.03,
            benchmark_return=0.04,
            allocation=0.002,    # (0.4-0.5)*(0.04-0.06)
            selection=-0.005,    # 0.5*(0.03-0.04)
            interaction=0.001,   # (0.4-0.5)*(0.03-0.04)
        ),
    )
    return BrinsonResult(
        sectors=sectors,
        portfolio_return=0.072,
        benchmark_return=0.060,
        active_return=0.012,  # 0.072 - 0.060
        allocation=0.004,     # 0.002 + 0.002
        selection=0.005,      # 0.010 - 0.005
        interaction=0.003,    # 0.002 + 0.001
    )


def _aggregate_result(portfolio_return, benchmark_return, allocation, selection, interaction):
    # One fully invested sector carries the supplied aggregate values.
    sector = SectorEffect(
        sector="Only",
        portfolio_weight=1.0,
        benchmark_weight=1.0,
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        allocation=allocation,
        selection=selection,
        interaction=interaction,
    )
    return BrinsonResult(
        sectors=(sector,),
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        active_return=portfolio_return - benchmark_return,
        allocation=allocation,
        selection=selection,
        interaction=interaction,
    )


def test_total_effect_is_sum_of_three_effects():
    result = _two_sector_result()
    # 0.004 + 0.005 + 0.003 = 0.012
    assert result.total_effect == pytest.approx(0.012, abs=1e-15)


def test_total_effect_equals_active_return():
    result = _two_sector_result()
    # active_return = 0.072 - 0.060 = 0.012
    assert result.total_effect == pytest.approx(result.active_return, abs=1e-15)


def test_total_effect_matches_sum_over_sectors():
    result = _two_sector_result()
    # A: 0.002 + 0.010 + 0.002 = 0.014; B: 0.002 - 0.005 + 0.001 = -0.002
    # total = 0.012
    expected = sum(s.allocation + s.selection + s.interaction for s in result.sectors)
    assert result.total_effect == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize(
    "portfolio_return, benchmark_return, allocation, selection, interaction, expected",
    [
        # 0.25 - 0.125 + 0.0625 = 0.1875
        (0.5, 0.3125, 0.25, -0.125, 0.0625, 0.1875),
        # -0.25 - 0.125 - 0.0625 = -0.4375
        (-0.375, 0.0625, -0.25, -0.125, -0.0625, -0.4375),
        # 0.125 + 0 + 0 = 0.125
        (0.25, 0.125, 0.125, 0.0, 0.0, 0.125),
        # 0 + 0.125 + 0 = 0.125
        (0.25, 0.125, 0.0, 0.125, 0.0, 0.125),
        # 0 + 0 + 0.125 = 0.125
        (0.25, 0.125, 0.0, 0.0, 0.125, 0.125),
        # 0.25 - 0.375 + 0.125 = 0.0
        (0.125, 0.125, 0.25, -0.375, 0.125, 0.0),
    ],
)
def test_total_effect_exact_binary_values(
    portfolio_return, benchmark_return, allocation, selection, interaction, expected
):
    result = _aggregate_result(
        portfolio_return, benchmark_return, allocation, selection, interaction
    )
    assert result.total_effect == expected
    assert result.total_effect == result.active_return


def test_total_effect_random_brinson_fachler_portfolios():
    rng = np.random.default_rng(12345)
    for _ in range(50):
        wp = rng.dirichlet(np.ones(5))
        wb = rng.dirichlet(np.ones(5))
        rp = rng.uniform(-0.2, 0.2, size=5)
        rb = rng.uniform(-0.2, 0.2, size=5)
        total_p = float(np.dot(wp, rp))  # R_p = sum(w_p * r_p)
        total_b = float(np.dot(wb, rb))  # R_b = sum(w_b * r_b)
        allocation = (wp - wb) * (rb - total_b)  # Brinson-Fachler allocation
        selection = wb * (rp - rb)               # selection
        interaction = (wp - wb) * (rp - rb)      # interaction
        sectors = tuple(
            SectorEffect(
                sector=f"S{i}",
                portfolio_weight=float(wp[i]),
                benchmark_weight=float(wb[i]),
                portfolio_return=float(rp[i]),
                benchmark_return=float(rb[i]),
                allocation=float(allocation[i]),
                selection=float(selection[i]),
                interaction=float(interaction[i]),
            )
            for i in range(5)
        )
        result = BrinsonResult(
            sectors=sectors,
            portfolio_return=total_p,
            benchmark_return=total_b,
            active_return=total_p - total_b,
            allocation=float(allocation.sum()),
            selection=float(selection.sum()),
            interaction=float(interaction.sum()),
        )
        # allocation + selection + interaction = R_p - R_b
        assert result.total_effect == pytest.approx(total_p - total_b, abs=1e-12)


# LOOKS WRONG: the three effects are said to sum to active_return "exactly", I would expect "up to floating-point rounding", because separately computed and summed floats need not be bit-identical to R_p - R_b.
