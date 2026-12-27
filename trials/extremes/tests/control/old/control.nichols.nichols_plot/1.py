import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.text import Text

import control as ct
from control.nichols import nichols_plot

OMEGA = np.array([0.1, 0.5, 1.0, 2.0, 10.0])

# G(s) = 1/(s+1): |G| in dB = -10*log10(1 + w^2), phase = -atan(w) in degrees
LAG_DB = np.array([
    -0.043214,   # -10*log10(1.01)
    -0.969100,   # -10*log10(1.25)
    -3.010300,   # -10*log10(2)
    -6.989700,   # -10*log10(5)
    -20.043214,  # -10*log10(101)
])
LAG_DEG = np.array([
    -5.710593,   # -atan(0.1)
    -26.565051,  # -atan(0.5)
    -45.0,       # -atan(1)
    -63.434949,  # -atan(2)
    -84.289407,  # -atan(10)
])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def lag(**kwargs):
    return ct.tf([1], [1, 1], **kwargs)


def assert_curve(line, deg, db):
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    assert x.shape == np.shape(deg)
    assert y.shape == np.shape(db)
    # phase is compared modulo 360 degrees
    np.testing.assert_allclose((x - deg + 180) % 360 - 180, 0, atol=1e-4)
    np.testing.assert_allclose(y, db, atol=1e-4)


def artist_count(ax):
    return len(ax.lines) + len(ax.collections) + len(ax.patches)


def all_text(fig):
    return " ".join(t.get_text() for t in fig.findobj(Text))


def test_return_object_structure():
    cplt = nichols_plot(lag(), OMEGA)
    assert cplt.lines.shape == (1, 1)  # one subplot
    assert cplt.axes.shape == (1, 1)
    assert len(cplt.lines[0, 0]) == 1  # one system, one line
    line = cplt.lines[0, 0][0]
    assert isinstance(line, Line2D)
    assert line in cplt.axes[0, 0].get_lines()
    assert cplt.axes[0, 0].figure is cplt.figure


def test_first_order_lag_values():
    cplt = nichols_plot(lag(), OMEGA)
    assert_curve(cplt.lines[0, 0][0], LAG_DEG, LAG_DB)


def test_gain_shifts_magnitude_only():
    cplt = nichols_plot(ct.tf([10], [1, 1]), OMEGA)
    # 20*log10(10) = 20 dB added, phase unchanged
    assert_curve(cplt.lines[0, 0][0], LAG_DEG, LAG_DB + 20)


def test_integrator_values():
    cplt = nichols_plot(ct.tf([1], [1, 0]), [0.1, 1.0, 10.0])
    # |1/(jw)| = 1/w: 20, 0, -20 dB; phase -90 degrees
    assert_curve(cplt.lines[0, 0][0],
                 np.array([-90.0, -90.0, -90.0]),
                 np.array([20.0, 0.0, -20.0]))


def test_third_order_phase_beyond_180():
    cplt = nichols_plot(ct.tf([1], [1, 3, 3, 1]), OMEGA)
    # 1/(s+1)^3: both dB and phase are three times those of 1/(s+1)
    assert_curve(cplt.lines[0, 0][0], 3 * LAG_DEG, 3 * LAG_DB)


def test_frequency_response_data_input():
    omega = np.array([1.0, 2.0, 3.0])
    resp = np.array([10 + 0j, 1j, -0.1j])
    cplt = nichols_plot(ct.frd(resp, omega))
    # 20*log10(10) = 20, 20*log10(1) = 0, 20*log10(0.1) = -20
    # angles: 0, +90, -90 degrees
    assert_curve(cplt.lines[0, 0][0],
                 np.array([0.0, 90.0, -90.0]),
                 np.array([20.0, 0.0, -20.0]))


def test_discrete_time_system():
    sys = ct.tf([0.5], [1, -0.5], 1.0)
    cplt = nichols_plot(sys, [0.0001, np.pi / 2, 3.0])
    line = cplt.lines[0, 0][0]
    # at w = pi/2, z = j: 0.5/(j - 0.5) = -0.2 - 0.4j
    # dB = 10*log10(0.04 + 0.16) = -6.989700
    # phase = atan2(-0.4, -0.2) = -116.565051 degrees
    assert line.get_ydata()[1] == pytest.approx(-6.989700, abs=1e-4)
    diff = (line.get_xdata()[1] + 116.565051 + 180) % 360 - 180
    assert diff == pytest.approx(0, abs=1e-4)


def test_default_omega_points_lie_on_curve():
    cplt = nichols_plot(lag())
    line = cplt.lines[0, 0][0]
    phase = np.radians(np.asarray(line.get_xdata(), dtype=float))
    db = np.asarray(line.get_ydata(), dtype=float)
    assert db.size > 2
    # for 1/(1+jw), |G| = cos(phase)
    np.testing.assert_allclose(10 ** (db / 20), np.cos(phase), atol=1e-6)


def test_omega_end_points():
    cplt = nichols_plot(lag(), [0.1, 10.0])
    line = cplt.lines[0, 0][0]
    x, y = line.get_xdata(), line.get_ydata()
    # end points are w = 0.1 and w = 10 (values as in LAG_DB, LAG_DEG)
    np.testing.assert_allclose([y[0], y[-1]], [-0.043214, -20.043214],
                               atol=1e-4)
    np.testing.assert_allclose([x[0], x[-1]], [-5.710593, -84.289407],
                               atol=1e-4)


def test_list_of_systems_gives_one_line_each_with_legend():
    cplt = nichols_plot([lag(), ct.tf([10], [1, 1])], OMEGA)
    lines = cplt.lines[0, 0]
    assert len(lines) == 2
    assert_curve(lines[0], LAG_DEG, LAG_DB)
    assert_curve(lines[1], LAG_DEG, LAG_DB + 20)  # gain 10 = +20 dB
    legend = cplt.axes[0, 0].get_legend()
    assert legend is not None
    assert cplt.legend[0, 0] is legend
    assert len(legend.get_texts()) == 2


def test_single_response_has_no_legend():
    cplt = nichols_plot(lag(), OMEGA)
    assert cplt.axes[0, 0].get_legend() is None


@pytest.mark.parametrize("kwargs", [{"show_legend": True},
                                    {"legend_loc": "lower right"}])
def test_legend_forced_for_single_response(kwargs):
    cplt = nichols_plot(lag(), OMEGA, **kwargs)
    assert cplt.axes[0, 0].get_legend() is not None


@pytest.mark.parametrize("kwargs", [{"show_legend": False},
                                    {"legend_loc": False}])
def test_legend_suppressed(kwargs):
    cplt = nichols_plot([lag(), ct.tf([10], [1, 1])], OMEGA, **kwargs)
    assert cplt.axes[0, 0].get_legend() is None


def test_custom_labels():
    cplt = nichols_plot([lag(), ct.tf([10], [1, 1])], OMEGA,
                        label=["first", "second"])
    assert [l.get_label() for l in cplt.lines[0, 0]] == ["first", "second"]
    texts = cplt.axes[0, 0].get_legend().get_texts()
    assert [t.get_text() for t in texts] == ["first", "second"]


def test_format_string():
    cplt = nichols_plot(lag(), None, "r--")
    line = cplt.lines[0, 0][0]
    assert to_rgba(line.get_color()) == to_rgba("r")
    assert line.get_linestyle() == "--"


def test_line_keywords():
    cplt = nichols_plot(lag(), OMEGA, color="green", linewidth=4)
    line = cplt.lines[0, 0][0]
    assert to_rgba(line.get_color()) == to_rgba("green")
    assert line.get_linewidth() == 4


def test_rcparams_override():
    cplt = nichols_plot(lag(), OMEGA, rcParams={"lines.linewidth": 7})
    assert cplt.lines[0, 0][0].get_linewidth() == 7


def test_grid_default_is_true_and_can_be_disabled():
    counts = []
    for kwargs in [{}, {"grid": True}, {"grid": False}]:
        fig, ax = plt.subplots()
        nichols_plot(lag(), OMEGA, ax=ax, **kwargs)
        counts.append(artist_count(ax))
    assert counts[0] == counts[1]
    assert counts[1] > counts[2]


def test_grid_config_default(monkeypatch):
    fig1, ax1 = plt.subplots()
    nichols_plot(lag(), OMEGA, ax=ax1, grid=False)
    monkeypatch.setitem(ct.config.defaults, "nichols.grid", False)
    fig2, ax2 = plt.subplots()
    nichols_plot(lag(), OMEGA, ax=ax2)
    assert artist_count(ax2) == artist_count(ax1)


def test_explicit_axes():
    fig, axs = plt.subplots(1, 2)
    cplt = nichols_plot(lag(), OMEGA, ax=axs[1])
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is axs[1]
    assert cplt.lines[0, 0][0] in axs[1].get_lines()


def test_current_single_axes_is_reused():
    fig, ax = plt.subplots()
    cplt = nichols_plot(lag(), OMEGA)
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is ax


def test_new_figure_when_current_has_several_axes():
    fig, axs = plt.subplots(1, 2)
    cplt = nichols_plot(lag(), OMEGA)
    assert cplt.figure is not fig


def test_custom_title():
    cplt = nichols_plot(lag(), OMEGA, title="My special title")
    assert "My special title" in all_text(cplt.figure)


def test_default_title_has_plot_type_and_system_name():
    cplt = nichols_plot(lag(name="plant_alpha"), OMEGA)
    text = all_text(cplt.figure)
    assert "nichols" in text.lower()
    assert "plant_alpha" in text

# LOOKS WRONG: the `label` entry says "If sysdata is a list", I would expect "If data is a list", because the signature has no `sysdata` parameter.

# NOT SETTLED: the phase branch is not stated (the tests compare modulo 360 degrees); should phase be unwrapped, and in which 360-degree interval should the curve start?
# NOT SETTLED: `omega` may be a "list or bounds"; is a two-element input such as [0.1, 10] a pair of limits or two frequencies to evaluate?
