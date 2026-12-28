import math

import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal

from sbi.samplers.vi.vi_quality_control import proportional_to_joint_diagnostics


def gaussian(mean=0.0, std=1.0, dim=2):
    return Independent(
        Normal(mean * torch.ones(dim), std * torch.ones(dim)), 1
    )


def potential_from(dist, offset=0.0):
    """Log-potential log p(theta, x_o) = log dist(theta) + offset."""

    def potential(theta, *args, **kwargs):
        return dist.log_prob(theta) + offset

    return potential


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
    np.random.seed(0)


def test_returns_python_float():
    q = gaussian()
    result = proportional_to_joint_diagnostics(potential_from(q), q, N=1000)
    assert isinstance(result, float)


@pytest.mark.parametrize("dim", [1, 2, 4])
def test_perfect_posterior_gives_r2_of_one(dim):
    q = gaussian(dim=dim)
    result = proportional_to_joint_diagnostics(potential_from(q), q, N=5000)
    # p = q, so every point (q, p) lies on p = 1 * q. Residuals are 0, R2 = 1.
    assert result == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("offset", [-5.0, -1.0, 2.0, 5.0])
def test_unnormalized_potential_of_perfect_q_gives_one(offset):
    q = gaussian()
    result = proportional_to_joint_diagnostics(
        potential_from(q, offset), q, N=5000
    )
    # p = exp(offset) * q: a line with slope exp(offset), so R2 = 1.
    assert result == pytest.approx(1.0, abs=1e-3)


def test_very_negative_log_potential_of_perfect_q_gives_one():
    q = gaussian()
    result = proportional_to_joint_diagnostics(
        potential_from(q, -1000.0), q, N=5000
    )
    # p = exp(-1000) * q is still exactly proportional to q, so R2 = 1.
    assert result == pytest.approx(1.0, abs=1e-3)


def test_explicit_proposal_with_perfect_q_gives_one():
    q = gaussian()
    proposal = gaussian(mean=0.5, std=1.5)
    result = proportional_to_joint_diagnostics(
        potential_from(q, 1.0), q, proposal=proposal, N=5000
    )
    # p = e^1 * q at every theta, whichever distribution theta came from: R2 = 1.
    assert result == pytest.approx(1.0, abs=1e-3)


def test_samples_are_taken_from_the_given_proposal():
    q = gaussian()
    # Essentially all proposal samples lie near (3, 3).
    proposal = gaussian(mean=3.0, std=0.1)
    seen = []

    def potential(theta, *args, **kwargs):
        seen.append(theta.detach().clone())
        return q.log_prob(theta)

    proportional_to_joint_diagnostics(potential, q, proposal=proposal, N=2000)
    theta = torch.cat([t.reshape(-1, 2) for t in seen])
    # Proposal mean is 3.0 in each coordinate; q's mean would be 0.0.
    assert theta.mean().item() == pytest.approx(3.0, abs=0.05)


@pytest.mark.parametrize("n", [500, 2000])
def test_n_sets_number_of_evaluated_samples(n):
    q = gaussian()
    counts = []

    def potential(theta, *args, **kwargs):
        counts.append(theta.reshape(-1, 2).shape[0])
        return q.log_prob(theta)

    proportional_to_joint_diagnostics(potential, q, N=n)
    # N samples are involved in the test, so N parameter vectors are evaluated.
    assert sum(counts) == n


def test_imperfect_q_gives_r2_below_one():
    q = gaussian()
    target = gaussian(mean=1.0)
    result = proportional_to_joint_diagnostics(potential_from(target), q, N=20000)
    # p / q = exp(theta_1 + theta_2 - 1) is not constant, so no line fits
    # exactly: residuals are nonzero and R2 = 1 - SS_res / SS_tot < 1.
    assert math.isfinite(result)
    assert result < 0.99


def test_good_q_scores_higher_than_ok_q():
    target = gaussian()
    potential = potential_from(target)

    torch.manual_seed(1)
    good = proportional_to_joint_diagnostics(
        potential, gaussian(mean=0.05), N=20000
    )
    torch.manual_seed(1)
    ok = proportional_to_joint_diagnostics(
        potential, gaussian(mean=0.6), N=20000
    )
    # Mean error 0.05 versus 0.6 per coordinate: the documentation says the
    # metric distinguishes "good" from "ok", with higher R2 meaning better.
    assert good > ok


# NOT SETTLED: "fit a line" and "R2 statistic" do not say whether the line has an intercept or is forced through the origin, or which R2 (centered or uncentered) is used; which definition should an imperfect q be scored with?
