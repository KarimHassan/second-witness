import numpy as np
import pytest

from skrf.network import Network

FREQ_HZ = np.array([1e9, 2e9, 3e9])


def make_oneport(values, z0=50, f=FREQ_HZ):
    s = np.array(values, dtype=complex).reshape(-1, 1, 1)
    return Network(f=f, f_unit="Hz", s=s, z0=z0)


def make_inputs(z0=50):
    s11 = make_oneport([0.11 + 0.01j, 0.12 + 0.02j, 0.13 + 0.03j], z0=z0)
    s12 = make_oneport([0.21 - 0.01j, 0.22 - 0.02j, 0.23 - 0.03j], z0=z0)
    s21 = make_oneport([-0.31 + 0.01j, -0.32 + 0.02j, -0.33 + 0.03j], z0=z0)
    s22 = make_oneport([-0.41 - 0.01j, -0.42 - 0.02j, -0.43 - 0.03j], z0=z0)
    return s11, s12, s21, s22


def test_returns_twoport_network():
    result = Network.__module__ and __import__(
        "skrf.network", fromlist=["four_oneports_2_twoport"]
    ).four_oneports_2_twoport(*make_inputs())

    assert isinstance(result, Network)
    # 3 frequency points, 2 output ports, 2 input ports
    assert result.s.shape == (3, 2, 2)


@pytest.mark.parametrize(
    "row, col, expected",
    [
        # S11 is at matrix index (0, 0) and comes from the first argument
        (0, 0, [0.11 + 0.01j, 0.12 + 0.02j, 0.13 + 0.03j]),
        # S12 is at matrix index (0, 1) and comes from the second argument
        (0, 1, [0.21 - 0.01j, 0.22 - 0.02j, 0.23 - 0.03j]),
        # S21 is at matrix index (1, 0) and comes from the third argument
        (1, 0, [-0.31 + 0.01j, -0.32 + 0.02j, -0.33 + 0.03j]),
        # S22 is at matrix index (1, 1) and comes from the fourth argument
        (1, 1, [-0.41 - 0.01j, -0.42 - 0.02j, -0.43 - 0.03j]),
    ],
)
def test_each_oneport_fills_its_matrix_element(row, col, expected):
    from skrf.network import four_oneports_2_twoport

    result = four_oneports_2_twoport(*make_inputs())

    np.testing.assert_allclose(result.s[:, row, col], expected)


def test_keyword_arguments_match_parameter_names():
    from skrf.network import four_oneports_2_twoport

    s11, s12, s21, s22 = make_inputs()
    result = four_oneports_2_twoport(s22=s22, s21=s21, s12=s12, s11=s11)

    # At the first frequency: [[S11, S12], [S21, S22]]
    expected = [[0.11 + 0.01j, 0.21 - 0.01j], [-0.31 + 0.01j, -0.41 - 0.01j]]
    np.testing.assert_allclose(result.s[0], expected)


def test_frequency_is_preserved():
    from skrf.network import four_oneports_2_twoport

    result = four_oneports_2_twoport(*make_inputs())

    # Same three points as every input: 1, 2 and 3 GHz, expressed in Hz
    np.testing.assert_allclose(result.f, [1e9, 2e9, 3e9])


def test_common_reference_impedance_is_preserved():
    from skrf.network import four_oneports_2_twoport

    result = four_oneports_2_twoport(*make_inputs(z0=75))

    # All inputs are referenced to 75 ohm: 3 frequencies x 2 ports
    np.testing.assert_allclose(result.z0, np.full((3, 2), 75))


def test_single_frequency_point():
    from skrf.network import four_oneports_2_twoport

    f = np.array([5e9])
    inputs = [make_oneport([value], f=f) for value in (0.1, 0.2j, -0.3, -0.4j)]
    result = four_oneports_2_twoport(*inputs)

    # One frequency, matrix filled row by row: S11, S12, S21, S22
    np.testing.assert_allclose(result.s, [[[0.1, 0.2j], [-0.3, -0.4j]]])
    np.testing.assert_allclose(result.f, [5e9])


def test_same_oneport_used_for_all_elements():
    from skrf.network import four_oneports_2_twoport

    one = make_oneport([0.5, 0.25j, -0.125])
    result = four_oneports_2_twoport(one, one, one, one)

    # Each 2x2 matrix holds the one-port value in all four positions
    expected = [
        [[0.5, 0.5], [0.5, 0.5]],
        [[0.25j, 0.25j], [0.25j, 0.25j]],
        [[-0.125, -0.125], [-0.125, -0.125]],
    ]
    np.testing.assert_allclose(result.s, expected)


def test_name_keyword_is_passed_to_network():
    from skrf.network import four_oneports_2_twoport

    result = four_oneports_2_twoport(*make_inputs(), name="assembled")

    assert result.name == "assembled"


def test_positional_args_are_passed_to_network():
    from skrf.network import four_oneports_2_twoport

    # Network.__init__ positional order is (file, name, ...)
    result = four_oneports_2_twoport(*make_inputs(), None, "positional")

    assert result.name == "positional"


# LOOKS WRONG: the summary says "from list of four 1-ports", I would expect "from four 1-ports", because the signature takes four separate Network arguments, not a list.

# NOT SETTLED: reference impedance when the one-ports have different z0: which inputs set the z0 of port 1 and port 2, or should values be renormalized or rejected?
