import numpy as np
import pytest

from convection import REFERENCE, Cavity, richardson


@pytest.fixture(scope="module")
def ra1e3():
    cav = Cavity(1e3, 32)
    res = cav.run()
    return cav, res


def test_no_buoyancy_is_pure_conduction():
    cav = Cavity(0.0, 24)
    for _ in range(200):
        cav.step(cav.stable_dt())
    r = cav.result()
    assert abs(r.nu - 1.0) < 1e-10
    assert np.abs(cav.u).max() < 1e-12 and np.abs(cav.v).max() < 1e-12


def test_projection_makes_velocity_divergence_free():
    cav = Cavity(1e5, 32)
    for _ in range(50):
        cav.step(cav.stable_dt())
    assert cav.divergence() < 1e-9


def test_matches_de_vahl_davis_at_ra_1e3(ra1e3):
    _, r = ra1e3
    ref = REFERENCE[1e3]
    assert r.nu == pytest.approx(ref["nu"], rel=5e-3)
    assert r.u_max == pytest.approx(ref["u_max"], rel=1e-2)
    assert r.v_max == pytest.approx(ref["v_max"], rel=1e-2)
    assert r.y_u == pytest.approx(ref["y_u"], abs=0.01)
    assert r.x_v == pytest.approx(ref["x_v"], abs=0.01)


def test_heat_entering_equals_heat_crossing_midplane(ra1e3):
    _, r = ra1e3
    assert r.nu_mid == pytest.approx(r.nu, rel=2e-3)


def test_solution_is_centro_symmetric(ra1e3):
    cav, _ = ra1e3
    T = cav.T
    assert np.abs(T + T[::-1, ::-1] - 1.0).max() < 1e-3


def test_grid_sequencing_preserves_the_solution(ra1e3):
    cav, r = ra1e3
    fine = Cavity.refined_from(cav)
    assert fine.n == 2 * cav.n
    assert fine.result().u_max == pytest.approx(r.u_max, rel=0.02)
    for _ in range(300):                      # near-wall layer relaxes within a few hundred steps
        fine.step(fine.stable_dt())
    assert fine.result().nu == pytest.approx(r.nu, rel=0.01)


def test_richardson_recovers_second_order():
    f = [1.0 + h**2 for h in (0.4, 0.2, 0.1)]
    p, f0 = richardson(*f)
    assert p == pytest.approx(2.0, abs=1e-9)
    assert f0 == pytest.approx(1.0, abs=1e-12)


def test_odd_grids_are_rejected():
    """An odd n has no cell faces at x = 0.5, so u_max would be read beside the mid-plane."""
    with pytest.raises(ValueError):
        Cavity(1e3, 33)
