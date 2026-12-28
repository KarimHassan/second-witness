import warnings

import numpy as np
import pytest
from sympy import S, Symbol, cos, lambdify, pi, simplify, sin, symbols
from sympy.physics.mechanics import Point, ReferenceFrame, dynamicsymbols, inertia
from sympy.physics.mechanics.body import Body


def make_body(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Body(*args, **kwargs)


def kinetic_energy(body, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return body.kinetic_energy(frame)


def assert_equal(actual, expected):
    assert simplify(actual - expected) == 0


def test_particle_translation_documented_example():
    m, v = symbols("m v")
    N = ReferenceFrame("N")
    O = Point("O")
    P = make_body("P", masscenter=O, mass=m)
    P.masscenter.set_vel(N, v * N.y)
    # T = m*(v*N.y . v*N.y)/2 = m*v**2/2
    assert_equal(kinetic_energy(P, N), m * v**2 / 2)


def test_default_rigid_body_documented_example():
    v, omega = symbols("v omega")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, omega * b.x)
    P = Point("P")
    P.set_vel(N, v * N.x)
    B = make_body("B", masscenter=P, frame=b)
    # T = B_ixx*omega**2/2 + B_mass*v**2/2
    expected = Symbol("B_ixx") * omega**2 / 2 + Symbol("B_mass") * v**2 / 2
    assert_equal(kinetic_energy(B, N), expected)


def test_rigid_body_full_inertia_general_motion():
    m, u1, u2, u3, w1, w2, w3 = symbols("m u1 u2 u3 w1 w2 w3")
    ixx, iyy, izz, ixy, iyz, izx = symbols("ixx iyy izz ixy iyz izx")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, w1 * b.x + w2 * b.y + w3 * b.z)
    P = Point("P")
    P.set_vel(N, u1 * N.x + u2 * N.y + u3 * N.z)
    I = inertia(b, ixx, iyy, izz, ixy, iyz, izx)
    B = make_body("B", P, m, b, I)
    # translation: m*(u1**2 + u2**2 + u3**2)/2
    translation = m * (u1**2 + u2**2 + u3**2) / 2
    # rotation: w.I.w/2, each off-diagonal term appears twice
    rotation = (ixx * w1**2 + iyy * w2**2 + izz * w3**2
                + 2 * ixy * w1 * w2 + 2 * iyz * w2 * w3
                + 2 * izx * w3 * w1) / 2
    assert_equal(kinetic_energy(B, N), translation + rotation)


def test_rigid_body_numeric_values():
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, 1 * b.x + 2 * b.y + 3 * b.z)
    P = Point("P")
    P.set_vel(N, 4 * N.x - 1 * N.y + 2 * N.z)
    B = make_body("B", P, S(3), b, inertia(b, 5, 6, 7))
    # translation: 3*(16 + 1 + 4)/2 = 63/2
    # rotation: (5*1 + 6*4 + 7*9)/2 = 92/2
    # total: 155/2
    assert_equal(kinetic_energy(B, N), S(155) / 2)


def test_particle_has_no_rotational_energy():
    m, v, w = symbols("m v w")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, w * b.z)
    P = Point("P")
    P.set_vel(N, v * b.x)
    body = make_body("A", masscenter=P, mass=m, frame=b)
    # particle: m*v**2/2, no w term
    assert_equal(kinetic_energy(body, N), m * v**2 / 2)


@pytest.mark.parametrize("mass_only", [True, False])
def test_body_at_rest_has_zero_energy(mass_only):
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, 0 * N.x)
    P = Point("P")
    P.set_vel(N, 0 * N.x)
    if mass_only:
        body = make_body("A", masscenter=P, mass=Symbol("m"), frame=b)
    else:
        body = make_body("A", masscenter=P, frame=b)
    # v = 0 and w = 0, so T = 0
    assert_equal(kinetic_energy(body, N), 0)


def test_body_as_reference_argument():
    m, v, w, izz = symbols("m v w izz")
    ground = make_body("ground")
    b = ReferenceFrame("b")
    b.set_ang_vel(ground.frame, w * b.z)
    P = Point("P")
    P.set_vel(ground.frame, v * ground.frame.x)
    B = make_body("B", P, m, b, inertia(b, 0, 0, izz))
    # T = m*v**2/2 + izz*w**2/2
    expected = m * v**2 / 2 + izz * w**2 / 2
    assert_equal(kinetic_energy(B, ground), expected)
    assert_equal(kinetic_energy(B, ground.frame), expected)


def test_energy_depends_on_reference_frame():
    m, izz, v, u, w, W = symbols("m izz v u w W")
    N = ReferenceFrame("N")
    M = ReferenceFrame("M")
    b = ReferenceFrame("b")
    M.set_ang_vel(N, W * N.z)
    b.set_ang_vel(M, w * M.z)
    P = Point("P")
    P.set_vel(N, u * N.x)
    P.set_vel(M, v * M.x)
    B = make_body("B", P, m, b, inertia(b, 0, 0, izz))
    # in M: v and w
    assert_equal(kinetic_energy(B, M), m * v**2 / 2 + izz * w**2 / 2)
    # in N: u and w + W
    assert_equal(kinetic_energy(B, N), m * u**2 / 2 + izz * (w + W)**2 / 2)


def test_inertia_expressed_in_another_body_fixed_frame():
    m, w, ixx, iyy, izz = symbols("m w ixx iyy izz")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    c = ReferenceFrame("c")
    c.orient_axis(b, b.z, pi / 2)
    b.set_ang_vel(N, w * b.x)
    P = Point("P")
    P.set_vel(N, 0 * N.x)
    B = make_body("B", P, m, b, inertia(c, ixx, iyy, izz))
    # b.x = -c.y, so T = iyy*(-w)**2/2
    assert_equal(kinetic_energy(B, N), iyy * w**2 / 2)


def test_time_varying_motion_numeric():
    q, r = dynamicsymbols("q r")
    qd, rd = dynamicsymbols("q r", 1)
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.orient_axis(N, N.z, q)
    O = Point("O")
    O.set_vel(N, 0 * N.x)
    P = O.locatenew("P", r * b.x)
    P.set_vel(N, P.pos_from(O).dt(N))
    B = make_body("B", P, S(2), b, inertia(b, 1, 1, 3))
    T = kinetic_energy(B, N)
    values = {qd: 0.7, rd: -1.3, q: 0.4, r: 2.5}
    result = lambdify(list(values), T, "numpy")(*values.values())
    # v**2 = rd**2 + (r*qd)**2 = 1.69 + 3.0625 = 4.7525
    # translation: 2*4.7525/2 = 4.7525
    # rotation: 3*0.49/2 = 0.735
    # total: 5.4875
    assert np.isclose(result, 5.4875)


def test_velocity_in_rotated_basis():
    m, v, th = symbols("m v th")
    N = ReferenceFrame("N")
    A = ReferenceFrame("A")
    A.orient_axis(N, N.z, th)
    P = Point("P")
    P.set_vel(N, v * cos(th) * A.x - v * sin(th) * A.y + v * N.z)
    body = make_body("A", masscenter=P, mass=m)
    # |v|**2 = v**2*(cos**2 + sin**2) + v**2 = 2*v**2, so T = m*v**2
    assert_equal(kinetic_energy(body, N), m * v**2)
