"""
Quick checks that the Ablate building blocks give the right physics before the long runs.

Run:   python -m pytest test_ablate.py -q        (about 30 s; k-Wave test skipped if not installed)
"""
import numpy as np
import pytest
import ablate_common as A


def test_focused_disc_gain_matches_textbook():
    """A disc of radius a, phased to focus at distance z: p_focus / p0 = k (sqrt(z^2 + a^2) - z)."""
    a = 10.0; z = 60.0
    k = 2 * np.pi / (A.LAM * 1e3)
    el = np.array([[0, 0, -z]])
    p = abs(A.rayleigh_field(el, 2 * a, np.zeros(3), np.zeros((1, 3)), sub=24)[0]) / A.KERF_FILL
    exact = k * (np.sqrt(z ** 2 + a ** 2) - z)
    assert p == pytest.approx(exact, rel=0.05)


def test_bigger_helmet_more_gain():
    small, _ = A.shell_layout([0, 0, 1], R=110, half_angle=50)
    big, _ = A.shell_layout([0, 0, 1], R=120, half_angle=70)
    g = lambda pos: abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)), sub=2)[0])
    assert g(big) > 1.5 * g(small)


def test_layout_on_cap_and_holes_respected():
    axis = A.nrm([0.3, 0.2, 1.0])
    pos, n = A.shell_layout(axis)
    r = np.linalg.norm(pos, axis=1)
    assert np.allclose(r, A.SHELL_R_MM)
    assert (pos @ axis / r >= np.cos(np.deg2rad(A.SHELL_HALF_ANGLE)) - 1e-9).all()
    assert np.allclose((n * pos).sum(1), -r)             # faces point at the focus
    assert 250 < len(pos) < 900


def test_focus_gain_close_to_A01():
    pos, _ = A.shell_layout([0, 0, 1])
    G = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)), sub=3)[0])
    assert 80 < G < 180                                  # A01 found about 128 for this helmet


def test_arc_mask_points_to_row_zero():
    g = np.zeros((600, 600), np.int16)
    m, inside = A.arc_mask(g, 0.5)
    rows = np.nonzero(m)[0]
    assert inside == 0 and rows.max() < 300              # arc sits on the row-0 (helmet) side


def test_add_tumor_volume():
    lab = np.full((80, 80, 80), 2, np.int16)
    out = A.add_tumor(lab, np.array([40.0, 40, 40]), d_mm=30)
    v = (out == 20).sum()
    assert v == pytest.approx(4 / 3 * np.pi * 15 ** 3, rel=0.05)


def test_kwave_sensor_order():
    pytest.importorskip("kwave")
    assert A.sensor_order_2d() in ("C", "F")
