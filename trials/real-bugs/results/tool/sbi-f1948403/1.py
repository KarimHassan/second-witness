import numpy as np
import pytest
import torch
from torch.distributions import Distribution, Independent, Normal

from sbi.samplers.vi.vi_quality_control import proportional_to_joint_diagnostics


class CyclicPoints(Distribution):
    """Deterministic 'distribution': samples cycle through the indices 0..k-1.

    log_prob returns the log of a prescribed density value at each index, so the
    (q, p) pairs entering the linear fit are known exactly.
    """

    def __init__(self, densities):
        super().__init__(event_shape=torch.Size([1]), validate_args=False)
        self.densities = torch.tensor(densities, dtype=torch.float32)
        self.drawn = 0

    def sample(self, sample_shape=torch.Size()):
        shape = torch.Size(sample_shape)
        n = shape.numel()
        self.drawn += n
        idx = torch.arange(n) % len(self.densities)
        return idx.float().reshape(shape + self.event_shape)

    def log_prob(self, value):
        return torch.log(self.densities[value[..., 0].long()])


def table_potential(densities, offset=0.0):
    table = torch.log(torch.tensor(densities, dtype=torch.float32))

    def potential(theta):
        return table[theta[..., 0].long()] + offset

    return potential


def gaussian(loc, scale, dim=2):
    return Independent(
        Normal(loc * torch.ones(dim), scale * torch.ones(dim)), 1
    )


Q_VALUES = [1.0, 1.0, 3.0, 3.0]
P_VALUES = [1.5, 0.5, 3.5, 2.5]
# Fit p against q, with each of the four points equally often.
# mean q = 2, mean p = (1.5 + 0.5 + 3.5 + 2.5) / 4 = 2
# cov = ((-1)(-0.5) + (-1)(-1.5) + (1)(1.5) + (1)(0.5)) / 4 = 1
# var q = 1, so slope = 1 and intercept = 2 - 1 * 2 = 0
# (the line is the same with or without a free intercept)
# residuals = +0.5, -0.5, +0.5, -0.5, so SS_res = 4 * 0.25 = 1
# SS_tot = 0.25 + 2.25 + 2.25 + 0.25 = 5
# R2 = 1 - 1 / 5 = 0.8
EXPECTED_R2 = 0.8


def test_returns_python_float():
    q = CyclicPoints(Q_VALUES)
    result = proportional_to_joint_diagnostics(table_potential(P_VALUES), q, N=4000)
    assert isinstance(result, float)


def test_known_r2_value():
    q = CyclicPoints(Q_VALUES)
    result = proportional_to_joint_diagnostics(table_potential(P_VALUES), q, N=4000)
    # R2 = 1 - 1/5 = 0.8 (derivation above)
    assert result == pytest.approx(EXPECTED_R2, abs=1e-3)


def test_known_r2_value_with_default_N():
    q = CyclicPoints(Q_VALUES)
    result = proportional_to_joint_diagnostics(table_potential(P_VALUES), q)
    # default N = 50000 = 4 * 12500, so each point is equally frequent: R2 = 0.8
    assert result == pytest.approx(EXPECTED_R2, abs=1e-3)


@pytest.mark.parametrize("offset", [-20.0, -3.0, 4.0, 20.0])
def test_r2_ignores_normalizing_constant(offset):
    q = CyclicPoints(Q_VALUES)
    result = proportional_to_joint_diagnostics(
        table_potential(P_VALUES, offset), q, N=4000
    )
    # p is multiplied by exp(offset); R2 of a linear fit is unchanged: 0.8
    assert result == pytest.approx(EXPECTED_R2, abs=1e-3)


def test_exactly_proportional_points_give_one():
    q = CyclicPoints([1.0, 2.0, 3.0, 4.0])
    potential = table_potential([5.0, 10.0, 15.0, 20.0])
    result = proportional_to_joint_diagnostics(potential, q, N=4000)
    # p = 5 * q at every point, so SS_res = 0 and R2 = 1 - 0 = 1
    assert result == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("offset", [-10.0, 0.0, 2.5, 10.0])
def test_perfect_gaussian_approximation_gives_one(offset):
    torch.manual_seed(0)
    q = gaussian(0.0, 1.0)

    def potential(theta):
        return q.log_prob(theta) + offset

    result = proportional_to_joint_diagnostics(potential, q, N=10_000)
    # p = exp(offset) * q, an exact line, so R2 = 1
    assert result == pytest.approx(1.0, abs=1e-4)


def test_good_approximation_scores_higher_than_ok_one():
    target = gaussian(0.0, 1.0)

    torch.manual_seed(0)
    good = proportional_to_joint_diagnostics(
        target.log_prob, gaussian(0.05, 1.0), N=20_000
    )
    torch.manual_seed(0)
    ok = proportional_to_joint_diagnostics(
        target.log_prob, gaussian(0.6, 1.0), N=20_000
    )

    assert ok < good <= 1.0 + 1e-6


def test_explicit_proposal_is_the_source_of_samples():
    class NoSampling(CyclicPoints):
        def sample(self, sample_shape=torch.Size()):
            raise AssertionError("q was sampled although a proposal was given")

    q = NoSampling(Q_VALUES)
    proposal = CyclicPoints(Q_VALUES)
    result = proportional_to_joint_diagnostics(
        table_potential(P_VALUES), q, proposal=proposal, N=4000
    )
    assert proposal.drawn > 0
    # same four points as above: R2 = 0.8
    assert result == pytest.approx(EXPECTED_R2, abs=1e-3)


@pytest.mark.parametrize("N", [400, 4000])
def test_uses_N_samples(N):
    q = CyclicPoints(Q_VALUES)
    proportional_to_joint_diagnostics(table_potential(P_VALUES), q, N=N)
    assert np.isclose(q.drawn, N)


# NOT SETTLED: "fit a line" and "R2" do not say whether the line has a free intercept or passes through the origin (nor how R2 is then centred), so which fit should be used for an imperfect q?
