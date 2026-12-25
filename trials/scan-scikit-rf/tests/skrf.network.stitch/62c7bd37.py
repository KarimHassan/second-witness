import numpy as np
import pytest

from skrf.network import Network, stitch


def make_s(npoints, nports, offset):
    """Build a deterministic complex S-array where every entry is distinct."""
    size = npoints * nports * nports
    values = offset + np.arange(size) / (10.0 * size)
    return (values + 1j * (values / 2.0)).reshape(npoints, nports, nports)


def make_network(f, nports=2, offset=0.0, f_unit="Hz", z0=50, name="net"):
    f = np.asarray(f, dtype=float)
    return Network(
        f=f,
        f_unit=f_unit,
        s=make_s(len(f), nports, offset),
        z0=z0,
        name=name,
    )


def test_returns_network():
    a = make_network([1e9, 2e9])
    b = make_network([3e9, 4e9], offset=0.5)

    assert isinstance(stitch(a, b), Network)


def test_frequencies_are_concatenated():
    a = make_network([1e9, 2e9, 3e9])
    b = make_network([4e9, 5e9], offset=0.5)

    c = stitch(a, b)

    # 3 points from a followed by 2 points from b = 5 points
    np.testing.assert_allclose(c.f, [1e9, 2e9, 3e9, 4e9, 5e9])


@pytest.mark.parametrize("nports", [1, 2, 3])
def test_s_parameters_are_concatenated(nports):
    a = make_network([1e9, 2e9, 3e9], nports=nports)
    b = make_network([4e9, 5e9], nports=nports, offset=0.5)

    c = stitch(a, b)

    # shape: (3 + 2, nports, nports)
    assert c.s.shape == (5, nports, nports)
    # rows 0..2 are a's data, built with offset 0.0
    np.testing.assert_allclose(c.s[:3], make_s(3, nports, 0.0))
    # rows 3..4 are b's data, built with offset 0.5
    np.testing.assert_allclose(c.s[3:], make_s(2, nports, 0.5))


def test_single_point_networks():
    a = make_network([1e9])
    b = make_network([2e9], offset=0.5)

    c = stitch(a, b)

    # 1 + 1 = 2 points
    np.testing.assert_allclose(c.f, [1e9, 2e9])
    np.testing.assert_allclose(c.s[0], make_s(1, 2, 0.0)[0])
    np.testing.assert_allclose(c.s[1], make_s(1, 2, 0.5)[0])


def test_inputs_with_different_frequency_units():
    a = make_network([100, 200], f_unit="MHz")
    b = make_network([1, 2], f_unit="GHz", offset=0.5)

    c = stitch(a, b)

    # 100 MHz = 1e8 Hz, 200 MHz = 2e8 Hz, 1 GHz = 1e9 Hz, 2 GHz = 2e9 Hz
    np.testing.assert_allclose(c.f, [1e8, 2e8, 1e9, 2e9])


def test_port_impedance_follows_its_data():
    a = make_network([1e9, 2e9], z0=50)
    b = make_network([3e9, 4e9, 5e9], z0=75, offset=0.5)

    c = stitch(a, b)

    # 2 rows of 50 ohm from a, then 3 rows of 75 ohm from b, 2 ports each
    expected = [[50, 50], [50, 50], [75, 75], [75, 75], [75, 75]]
    np.testing.assert_allclose(c.z0, expected)


def test_documented_adjacent_band_example_shape():
    # synthetic version of the documented example: two 201-point bands
    a = make_network(np.linspace(330, 500, 201), f_unit="GHz", name="wr2p2,line")
    b = make_network(np.linspace(500, 750, 201), f_unit="GHz", offset=0.5,
                     name="wr1p5,line")

    c = stitch(a, b)

    # 201 + 201 = 402 points; the shared 500 GHz point is counted twice
    assert len(c.f) == 402
    assert c.s.shape == (402, 2, 2)
    assert c.nports == 2
    # span is 330 GHz = 3.3e11 Hz to 750 GHz = 7.5e11 Hz
    np.testing.assert_allclose([c.f[0], c.f[-1]], [3.3e11, 7.5e11])
    # the documented output carries the first network's name
    assert c.name == "wr2p2,line"


def test_name_kwarg_is_passed_to_output():
    a = make_network([1e9, 2e9], name="first")
    b = make_network([3e9, 4e9], offset=0.5, name="second")

    c = stitch(a, b, name="stitched")

    assert c.name == "stitched"


def test_comments_kwarg_is_passed_to_output():
    a = make_network([1e9, 2e9])
    b = make_network([3e9, 4e9], offset=0.5)

    c = stitch(a, b, comments="two bands")

    assert c.comments == "two bands"


def test_inputs_are_not_modified():
    a = make_network([1e9, 2e9], name="first")
    b = make_network([3e9, 4e9, 5e9], offset=0.5, name="second")

    stitch(a, b, name="stitched")

    np.testing.assert_allclose(a.f, [1e9, 2e9])
    np.testing.assert_allclose(b.f, [3e9, 4e9, 5e9])
    np.testing.assert_allclose(a.s, make_s(2, 2, 0.0))
    np.testing.assert_allclose(b.s, make_s(3, 2, 0.5))
    assert a.name == "first"
    assert b.name == "second"


# LOOKS WRONG: the example calls `rf.network.stitch` after importing only from `skrf.data`; it should also show `import skrf as rf`, since `rf` is otherwise undefined.

# NOT SETTLED: overlapping, shared or reversed-order frequencies (the example's point count suggests duplicates are kept); should the output keep argument order and all duplicates, or be sorted and de-duplicated?
