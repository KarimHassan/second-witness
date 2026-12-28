import warnings

import numpy as np
import pytest
from sympy import Rational, Symbol, cos, simplify, sin, symbols, sympify

from sympy.physics.mechanics import (Point, ReferenceFrame, dynamicsymbols,
                                     inertia)
from sympy.physics.mechanics.body import Body


def make_body(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return Body(*args, **kwargs)


def assert_equal(actual, expected):
    assert simplify(sympify(actual) - sympify(expected)) == 0


def test_particle_translating_documented_example():
    m, v = symbols("m v")
    N = ReferenceFrame("N")
    P = make_body("P", masscenter=Point("O"), mass=m)
    P.masscenter.set_vel(N, v * N.y)
    # m*|v N.y|^2/2 = m*v^2/2
    assert_equal(P.kinetic_energy(N), m * v**2 / 2)


def test_rigid_body_default_properties_documented_example():
    v, omega = symbols("v omega")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, omega * b.x)
    P = Point("P")
    P.set_vel(N, v * N.x)
    B = make_body("B", masscenter=P, frame=b)
    # B_ixx*omega^2/2 + B_mass*v^2/2
    expected = (Symbol("B_ixx") * omega**2 / 2
                + Symbol("B_mass") * v**2 / 2)
    assert_equal(B.kinetic_energy(N), expected)


def test_particle_three_velocity_components():
    N = ReferenceFrame("N")
    O = Point("O")
    O.set_vel(N, 1 * N.x + 2 * N.y + 3 * N.z)
    P = make_body("P", masscenter=O, mass=4)
    # 4*(1 + 4 + 9)/2 = 28
    assert_equal(P.kinetic_energy(N), 28)


def test_particle_has_no_rotational_energy():
    m, v, w = symbols("m v w")
    N = ReferenceFrame("N")
    A = ReferenceFrame("A")
    A.set_ang_vel(N, w * N.z)
    O = Point("O")
    O.set_vel(N, v * N.x)
    P = make_body("P", masscenter=O, mass=m, frame=A)
    # a particle has only translational energy: m*v^2/2
    assert_equal(P.kinetic_energy(N), m * v**2 / 2)


def test_rigid_body_pure_rotation_full_inertia():
    ixx, iyy, izz, ixy, iyz, izx = symbols("ixx iyy izz ixy iyz izx")
    wx, wy, wz = symbols("wx wy wz")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, wx * b.x + wy * b.y + wz * b.z)
    O = Point("O")
    O.set_vel(N, 0 * N.x)
    I = inertia(b, ixx, iyy, izz, ixy, iyz, izx)
    B = make_body("B", masscenter=O, mass=Symbol("m"), frame=b,
                  central_inertia=I)
    # w.I.w/2, with each product of inertia appearing twice
    expected = (ixx * wx**2 + iyy * wy**2 + izz * wz**2) / 2 \
        + ixy * wx * wy + iyz * wy * wz + izx * wz * wx
    assert_equal(B.kinetic_energy(N), expected)


def test_rigid_body_numeric_against_matrix_form():
    m = 3
    v = np.array([1, -2, 4])
    w = np.array([2, 3, -1])
    I_mat = np.array([[10, 1, 2],
                      [1, 12, 3],
                      [2, 3, 14]])
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.set_ang_vel(N, 2 * b.x + 3 * b.y - 1 * b.z)
    O = Point("O")
    O.set_vel(N, 1 * N.x - 2 * N.y + 4 * N.z)
    I = inertia(b, 10, 12, 14, 1, 3, 2)
    B = make_body("B", masscenter=O, mass=m, frame=b, central_inertia=I)
    # translation: 3*21/2 = 31.5
    # rotation: (10*4 + 12*9 + 14*1 + 2*(1*6 + 3*(-3) + 2*(-2)))/2 = 74
    expected = 0.5 * m * v @ v + 0.5 * w @ I_mat @ w
    assert expected == pytest.approx(105.5)
    assert float(B.kinetic_energy(N)) == pytest.approx(expected)


def test_rigid_body_rotating_about_axis_with_time_varying_coordinates():
    q, x = dynamicsymbols("q x")
    qd, xd = dynamicsymbols("q x", 1)
    m, ixx, iyy, izz = symbols("m ixx iyy izz")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.orient_axis(N, N.z, q)
    O = Point("O")
    O.set_vel(N, xd * N.x)
    B = make_body("B", masscenter=O, mass=m, frame=b,
                  central_inertia=inertia(b, ixx, iyy, izz))
    # m*xd^2/2 + izz*qd^2/2
    assert_equal(B.kinetic_energy(N), m * xd**2 / 2 + izz * qd**2 / 2)


def test_rigid_body_inertia_expressed_in_other_frame():
    q, w, a, c = symbols("q w a c")
    N = ReferenceFrame("N")
    b = ReferenceFrame("b")
    b.orient_axis(N, N.z, q)
    b.set_ang_vel(N, w * N.x)
    O = Point("O")
    O.set_vel(N, 0 * N.x)
    B = make_body("B", masscenter=O, mass=1, frame=b,
                  central_inertia=inertia(b, a, c, 1))
    # N.x = cos(q) b.x - sin(q) b.y
    # KE = w^2*(a*cos(q)^2 + c*sin(q)^2)/2
    expected = w**2 * (a * cos(q)**2 + c * sin(q)**2) / 2
    assert_equal(B.kinetic_energy(N), expected)


def test_body_accepted_as_reference():
    m, v = symbols("m v")
    ground = make_body("ground")
    O = Point("O")
    O.set_vel(ground.frame, v * ground.x)
    P = make_body("P", masscenter=O, mass=m)
    # velocity relative to ground's frame: m*v^2/2
    assert_equal(P.kinetic_energy(ground), m * v**2 / 2)


def test_rigid_body_with_body_as_reference():
    v, w = symbols("v w")
    ground = make_body("ground")
    b = ReferenceFrame("b")
    b.set_ang_vel(ground.frame, w * b.z)
    O = Point("O")
    O.set_vel(ground.frame, v * ground.y)
    B = make_body("B", masscenter=O, mass=2, frame=b,
                  central_inertia=inertia(b, 5, 6, 7))
    # 2*v^2/2 + 7*w^2/2
    assert_equal(B.kinetic_energy(ground), v**2 + Rational(7, 2) * w**2)


def test_energy_depends_on_reference_frame():
    m, u, v = symbols("m u v")
    N = ReferenceFrame("N")
    A = ReferenceFrame("A")
    O = Point("O")
    O.set_vel(N, u * N.x)
    O.set_vel(A, v * A.x)
    P = make_body("P", masscenter=O, mass=m)
    # each frame uses its own velocity: m*u^2/2 and m*v^2/2
    assert_equal(P.kinetic_energy(N), m * u**2 / 2)
    assert_equal(P.kinetic_energy(A), m * v**2 / 2)


# LOOKS WRONG: the class attribute says `inertia` is "around its center of mass", I would expect "about a stated point", because the property says it is about a point and is stored as (Dyadic, Point).
