"""Orakel-Tests (ORACLE-PLAYBOOK §2, §5, §6): jede Kernroutine gegen einen anderen Rechenweg.

* Selbstkonsistenz (Gauß-Legendre + Bisektion)  gegen  scipy.integrate.quad + scipy.optimize.brentq
* Simulation (N Quantile, Heun)  gegen  die Theorie für N → ∞ (Lorentz geschlossen, Gauß über die Selbstkonsistenz mit quad)
* geschlossene Ott–Antonsen-Lösung  gegen  die Simulation (N = 40 000)
* Mittelfeld-Form der Dreier-Kopplung  gegen  die Doppelsumme (N = 6, Zufallsphasen, 1e-12)
* Eigenwerte der Jacobi-Matrix der Doppelsumme (zentrale Differenzen)  gegen  die Raten −(K₁ + 2K₂) und K₁/2
* Heun-Ordnung 2 und Lösung gegen scipy.integrate.solve_ivp (DOP853) für ein System mit 50 Oszillatoren
* Eigenfrequenzen gegen scipy.stats (cauchy.ppf, norm.ppf)
Alle Läufe unter 10 Sekunden; große Läufe (200 Zufallsinstanzen) liefen im Scratch-Ordner, nicht im Repo."""

import math

import numpy as np
import pytest

import kur_algorithm as A
import kur_constants as C

integrate = pytest.importorskip("scipy.integrate")
optimize = pytest.importorskip("scipy.optimize")
stats = pytest.importorskip("scipy.stats")


def _selbstkons_quad(K, g):
    """Dieselbe Gleichung mit adaptiver Quadratur (scipy.integrate.quad) und brentq: der Rechenweg des Plans."""
    def F(r):
        val, _ = integrate.quad(lambda t: math.cos(t) ** 2 * g(K * r * math.sin(t)), -math.pi / 2, math.pi / 2)
        return K * val - 1.0

    try:
        return optimize.brentq(F, 1e-6, 1 - 1e-12)
    except ValueError:
        return 0.0


@pytest.mark.parametrize("K", [1.62, 1.7, 2.0, 2.5, 3.0, 4.0, 6.0])
def test_selbstkonsistenz_gauss_legendre_gegen_quad(K):
    g = lambda w: math.exp(-w * w / 2) / math.sqrt(2 * math.pi)
    assert A.selbstkonsistenz(K, A.dichte_gauss) == pytest.approx(_selbstkons_quad(K, g), abs=1e-6)


@pytest.mark.parametrize("K", [2.1, 3.0, 5.0])
def test_selbstkonsistenz_lorentz_gegen_quad_und_geschlossen(K):
    g = lambda w: (1 / math.pi) / (w * w + 1)
    assert A.selbstkonsistenz(K, A.dichte_lorentz) == pytest.approx(_selbstkons_quad(K, g), abs=1e-6)
    assert _selbstkons_quad(K, g) == pytest.approx(math.sqrt(1 - 2 / K), abs=1e-6)


@pytest.mark.parametrize("K", [2.1, 2.5, 3.0, 4.0, 6.0])
def test_simulation_lorentz_gegen_geschlossene_theorie(K):
    """N = 2000 Quantile, Dauer 200, Mittel über die zweite Hälfte: Abweichung höchstens 0,004 (gemessen höchstens 0,001 bei N = 4000)."""
    n = 2000
    r = A.simuliere(A.frequenzen(n, "Lorentz"), K, A.start_phasen(n, 7), 200.0)["r_mittel"]
    assert r == pytest.approx(math.sqrt(1 - 2 / K), abs=4e-3)


@pytest.mark.parametrize("K", [1.7, 2.0, 3.0, 4.0])
def test_simulation_gauss_gegen_selbstkonsistenz_mit_quad(K):
    n = 2000
    g = lambda w: math.exp(-w * w / 2) / math.sqrt(2 * math.pi)
    r = A.simuliere(A.frequenzen(n, "Gauß"), K, A.start_phasen(n, 7), 200.0)["r_mittel"]
    assert r == pytest.approx(_selbstkons_quad(K, g), abs=2e-3)


@pytest.mark.parametrize("K", [1.0, 1.5])
def test_simulation_unter_der_schwelle_ist_klein_aber_nicht_null(K):
    """Unter K_c: r gleich 1/√N-Größenordnung: r·√N zwischen 0,5 und 3 (N = 2000)."""
    n = 2000
    r = A.simuliere(A.frequenzen(n, "Lorentz"), K, A.start_phasen(n, 7), 200.0)["r_mittel"]
    assert 0.5 < r * math.sqrt(n) < 3.0


def test_ott_antonsen_loesung_gegen_simulation_n_40000():
    """Toleranz je Zeitpunkt (Faktor Simulation/Theorie): t = 2: 17 %, t = 4: 15 %, t = 6: 5 %, t = 8 und 10: 2 % (gemessen über 5 Zufalls-Seeds höchstens 16 %, 11 %, 2,7 %, 1,1 %, 0,4 %)."""
    o = A.oa_lauf(40000, 3.0, 0.05, 3)
    faktor = o["r"] / o["r_theorie"]
    for i, tol in zip(range(1, 6), (0.17, 0.15, 0.05, 0.02, 0.02)):
        assert abs(faktor[i] - 1.0) < tol, (o["t"][i], faktor[i])
    assert o["r"][0] == pytest.approx(0.05, abs=2e-4)


def _doppelsumme(th, om, K1, K2):
    n = len(th)
    out = np.zeros(n)
    for i in range(n):
        s1 = sum(math.sin(th[j] - th[i]) for j in range(n))
        s2 = sum(math.sin(th[j] + th[k] - 2 * th[i]) for j in range(n) for k in range(n))
        out[i] = om[i] + K1 / n * s1 + K2 / n**2 * s2
    return out


@pytest.mark.parametrize("K1, K2", [(1.0, 0.0), (-1.0, 2.0), (2.0, -0.75), (1.3, 3.1)])
def test_mittelfeld_form_gleich_doppelsumme(K1, K2):
    rng = np.random.default_rng(5)
    for _ in range(5):
        th = rng.uniform(0, 2 * math.pi, 6)
        om = rng.standard_normal(6)
        v, _x, _y = A._geschwindigkeit(th, om, K1, K2)
        assert np.max(np.abs(v - _doppelsumme(th, om, K1, K2))) < 1e-12


@pytest.mark.parametrize("K1, K2", [(1.0, 0.0), (-1.0, 2.0), (2.0, -0.75)])
def test_jacobi_eigenwerte_am_gleichlauf_gleich_minus_k1_plus_2_k2(K1, K2):
    """N = 6, ω = 0, Gleichlauf θ = 0: Eigenwerte der Jacobi-Matrix der Doppelsumme (zentrale Differenzen): 0 (einmal) und −(K₁ + 2K₂) (fünfmal)."""
    n = 6
    th0 = np.zeros(n)
    om = np.zeros(n)
    J = np.zeros((n, n))
    e = 1e-6
    for j in range(n):
        p, m = th0.copy(), th0.copy()
        p[j] += e
        m[j] -= e
        J[:, j] = (_doppelsumme(p, om, K1, K2) - _doppelsumme(m, om, K1, K2)) / (2 * e)
    ev = np.sort(np.linalg.eigvals(J).real)
    soll = np.sort([0.0] + [-(K1 + 2 * K2)] * (n - 1))
    assert ev == pytest.approx(soll, abs=1e-4)


def test_wachstumsrate_der_gleichverteilung_gleiche_oszillatoren():
    """ω = 0, K₁ = 1,3 (K₂ = 0): kleine Störung der Gleichverteilung wächst mit der Rate K₁/2 = 0,65 (N = 1000)."""
    n = 1000
    rng = np.random.default_rng(6)
    th = 2 * math.pi * np.arange(n) / n + 1e-4 * rng.standard_normal(n)
    om = np.zeros(n)
    ts, rs = [], []
    for k in range(int(12 / 0.02)):
        th, r = A.heun_schritt(th, om, 1.3, 0.0, 0.02)
        ts.append(k * 0.02)
        rs.append(r)
    ts, rs = np.array(ts), np.array(rs)
    sel = (rs > 1e-6) & (rs < 0.02)
    assert sel.sum() > 50
    assert np.polyfit(ts[sel], np.log(rs[sel]), 1)[0] == pytest.approx(1.3 / 2, abs=5e-3)


def test_zwei_stabile_zustaende_bei_k1_minus_1_k2_2():
    """ω = 0, N = 1000, K₁ = −1, K₂ = 2: Gleichlauf stabil (K₁ + 2K₂ = 3 > 0) und Gleichverteilung stabil (K₁ < 0); bei K₂ = 0,3 zerfällt der Gleichlauf."""
    n = 1000
    om = np.zeros(n)
    rng = np.random.default_rng(6)

    def lauf(th, k1, k2):
        for _ in range(int(60 / 0.02)):
            th, r = A.heun_schritt(th, om, k1, k2, 0.02)
        return A.ordnung(th)

    assert lauf(0.3 * rng.standard_normal(n), -1.0, 2.0) > 0.999
    assert lauf(2 * math.pi * np.arange(n) / n + 1e-3 * rng.standard_normal(n), -1.0, 2.0) < 1e-3
    assert lauf(0.3 * rng.standard_normal(n), -1.0, 0.3) < 1e-3


def test_heun_gegen_solve_ivp_und_ordnung_zwei():
    """50 Oszillatoren (Gauß-Quantile, Kopplung 2,2, K₂ = 0,4), Dauer 2: Fehler der Phasen gegen DOP853 und Verhältnis der Fehler bei halbiertem Schritt."""
    n = 50
    om = A.gauss_frequenzen(n)
    th0 = A.start_phasen(n, 4)
    K1, K2 = 2.2, 0.4

    def f(t, th):
        return A._geschwindigkeit(th, om, K1, K2)[0]

    ref = integrate.solve_ivp(f, (0, 2.0), th0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]

    def fehler(dt):
        th = th0.copy()
        for _ in range(int(round(2.0 / dt))):
            th, _r = A.heun_schritt(th, om, K1, K2, dt)
        return float(np.max(np.abs(th - ref)))

    e1, e2 = fehler(0.02), fehler(0.01)
    assert e1 < 1e-3 and 3.3 < e1 / e2 < 4.7


def test_eigenfrequenzen_gegen_scipy_stats():
    n = 500
    p = (np.arange(n) + 0.5) / n
    assert A.gauss_frequenzen(n) == pytest.approx(stats.norm.ppf(p), abs=1e-9)
    unbegrenzt = stats.cauchy.ppf(p)
    assert A.lorentz_frequenzen(n, clip=1e9) == pytest.approx(unbegrenzt, rel=1e-9)
    assert A.lorentz_frequenzen(n) == pytest.approx(np.clip(unbegrenzt, -C.OMEGA_CLIP, C.OMEGA_CLIP), rel=1e-12)


def test_zwei_oszillatoren_periode_aus_der_integration_gegen_die_formel():
    for dw, K in ((2.0, 1.0), (2.4, 1.2), (1.5, 1.4), (3.7, 0.9)):
        z = A.zwei_oszillatoren(dw, K, 0.0, 200.0)
        assert z["periode"] == pytest.approx(A.periode_wandernd(dw, K), rel=2e-3), (dw, K)
