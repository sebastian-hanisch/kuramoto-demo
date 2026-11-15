"""Einheiten des Kerns an Handbeispielen (DEMO-PLAYBOOK §1b): zwei Oszillatoren, Schwelle K_c, Selbstkonsistenz, Ott–Antonsen-Lösung, Dreier-Kopplung für N = 2.

Der Erwartungswert steht je Test als Rechnung, nicht als abgeschriebene Ausgabe des Codes."""

import math

import numpy as np
import pytest

import kur_algorithm as A
import kur_constants as C
from kur_rng import SplitMix64


def test_zwei_oszillatoren_handwerte(hand):
    assert A.phi_stern(1.0, 2.0) == pytest.approx(math.pi / 6) and A.r_verriegelt(1.0, 2.0) == pytest.approx(math.cos(math.pi / 12))
    assert A.r_verriegelt(1.0, 2.0) == pytest.approx(hand["r"])
    # gleiches Verhältnis Δω/K = 1/2 mit Werten, die keine Zweierpotenzen sind
    assert A.phi_stern(1.2, 2.4) == pytest.approx(math.pi / 6) and A.r_verriegelt(1.2, 2.4) == pytest.approx(hand["r"])


def test_zwei_oszillatoren_wandernd_periode(hand):
    assert A.periode_wandernd(2.0, 1.0) == pytest.approx(2 * math.pi / math.sqrt(3.0)) == pytest.approx(hand["periode"])
    assert A.periode_wandernd(2.4, 1.2) == pytest.approx(hand["periode_variante"], abs=1e-4)
    z = A.zwei_oszillatoren(2.0, 1.0, 0.0, 400.0)
    assert z["periode"] == pytest.approx(hand["periode"], abs=1e-3)


def test_zwei_oszillatoren_integration_landet_im_verriegelten_winkel(hand):
    z = A.zwei_oszillatoren(1.2, 2.4)               # Startwert 2,0 rad, nach 40 Zeiteinheiten verriegelt
    assert z["phi"][-1] == pytest.approx(hand["phi"], abs=1e-6) and z["r"][-1] == pytest.approx(hand["r"], abs=1e-6)
    assert math.isnan(z["periode"])


def test_verriegeln_genau_fuer_betrag_dw_kleiner_gleich_k():
    assert A.verriegelt(1.0, 2.0) and A.verriegelt(-1.0, 2.0) and A.verriegelt(2.4, 2.4) and not A.verriegelt(2.41, 2.4)


def test_schwelle_handwerte():
    assert A.kc("Lorentz") == pytest.approx(2.0) and A.kc("Gauß") == pytest.approx(2 * math.sqrt(2 / math.pi)) == pytest.approx(1.59577, abs=1e-5)
    # g(0) von Hand: Lorentz 1/π, Gauß 1/√(2π): K_c = 2/(π g(0))
    assert 2 / (math.pi * (1 / math.pi)) == pytest.approx(2.0)


def test_lorentz_theorie_handwerte():
    assert A.theorie_lorentz(3.0) == pytest.approx(math.sqrt(1 / 3)) == pytest.approx(0.57735, abs=1e-5)
    assert A.theorie_lorentz(4.0) == pytest.approx(math.sqrt(1 / 2)) and A.theorie_lorentz(2.0) == 0.0 and A.theorie_lorentz(1.0) == 0.0


@pytest.mark.parametrize("K, r", [(1.7, 0.42536), (2.0, 0.71517), (3.0, 0.92518), (4.0, 0.96425)])
def test_selbstkonsistenz_gauss_handwerte_des_plans(K, r):
    """Handbeispiel H3 des Plans (Quadratur mit scipy.integrate.quad und brentq): Gauß mit Standardabweichung 1."""
    assert A.selbstkonsistenz(K, A.dichte_gauss) == pytest.approx(r, abs=5e-5)


def test_selbstkonsistenz_mit_lorentz_dichte_gibt_die_geschlossene_formel():
    for K in (2.5, 3.0, 4.0, 6.0):
        assert A.selbstkonsistenz(K, A.dichte_lorentz) == pytest.approx(math.sqrt(1 - 2 / K), abs=1e-8)


def test_selbstkonsistenz_unter_der_schwelle_ist_null():
    assert A.selbstkonsistenz(1.5, A.dichte_gauss) == 0.0 and A.selbstkonsistenz(1.59, A.dichte_gauss) == 0.0
    assert A.selbstkonsistenz(1.61, A.dichte_gauss) > 0.0


def test_frequenzen_sind_symmetrische_quantile():
    for verteilung in C.VERTEILUNGEN:
        om = A.frequenzen(1000, verteilung)
        assert len(om) == 1000 and np.all(np.diff(om) >= 0) and abs(om.sum()) < 1e-9       # >= wegen der Begrenzung der äußersten Lorentz-Quantile
        assert om == pytest.approx(-om[::-1])
    assert abs(float(np.std(A.gauss_frequenzen(4000))) - 1.0) < 2e-3
    # Lorentz: die Hälfte der Quantile liegt in [-1, 1] (Breite 1)
    assert int(np.sum(np.abs(A.lorentz_frequenzen(4000)) <= 1.0)) == 2000


def test_lorentz_quantile_werden_begrenzt():
    om = A.lorentz_frequenzen(4000)
    assert om.max() == C.OMEGA_CLIP and om.min() == -C.OMEGA_CLIP
    assert np.tan(math.pi * (0.5 / 4000 - 0.5)) < -2000        # ohne Begrenzung wäre das äußerste Quantil bei etwa −2546


def test_ordnungsparameter_handwerte():
    assert A.ordnung(np.array([0.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert A.ordnung(np.array([0.0, math.pi])) == pytest.approx(0.0, abs=1e-15)
    assert A.ordnung(np.array([0.0, math.pi / 2])) == pytest.approx(math.sqrt(2) / 2)       # |1 + i|/2
    assert A.ordnung(np.array([1.3])) == pytest.approx(1.0)
    assert A.ordnung(2 * math.pi * np.arange(12) / 12) == pytest.approx(0.0, abs=1e-15)


def test_zwei_oszillatoren_als_mittelfeld_n_gleich_2():
    """Mini-Instanz: N = 2 mit K/N-Kopplung ist das Zwei-Oszillator-Modell mit φ' = Δω − K sin φ. Δω = 1,2, K = 2,4, φ(0) = 2: nach t = 10 gegen scipy."""
    from scipy.integrate import solve_ivp

    dw, K = 1.2, 2.4
    om = np.array([dw / 2, -dw / 2])
    th = np.array([2.0, 0.0])
    for _ in range(10000):
        th, _r = A.heun_schritt(th, om, K, 0.0, 0.001)
    ref = solve_ivp(lambda t, p: [dw - K * math.sin(p[0])], (0, 10.0), [2.0], method="DOP853", rtol=1e-12, atol=1e-13).y[0, -1]
    assert th[0] - th[1] == pytest.approx(ref, abs=1e-6)


def test_dreier_kopplung_n_gleich_2_von_hand():
    """Von Hand für ω = 0: φ' = −(K₁ + 2 K₂ cos²(φ/2)) sin φ, linearisiert φ' = −(K₁ + 2K₂) φ. (K₁, K₂) = (1; 0,3), φ(0) = 1,2."""
    from scipy.integrate import solve_ivp

    K1, K2 = 1.0, 0.3
    om = np.zeros(2)
    th = np.array([1.2, 0.0])
    for _ in range(5000):
        th, _r = A.heun_schritt(th, om, K1, K2, 0.001)
    ref = solve_ivp(lambda t, p: [-(K1 + 2 * K2 * math.cos(p[0] / 2) ** 2) * math.sin(p[0])], (0, 5.0), [1.2], method="DOP853", rtol=1e-12, atol=1e-13).y[0, -1]
    assert th[0] - th[1] == pytest.approx(ref, abs=1e-6)
    # kleine Abweichung klingt mit der Rate K1 + 2 K2 = 1,6 ab
    th = np.array([1e-4, 0.0])
    for _ in range(1000):
        th, _r = A.heun_schritt(th, om, K1, K2, 0.001)
    assert (th[0] - th[1]) / 1e-4 == pytest.approx(math.exp(-1.6), rel=1e-3)


def test_ott_antonsen_loesung_handwerte():
    """K = 3 (γ = 1): s* = 1/3, a = 1/2, r₀ = 0,05: r(0) = 0,05 und r(∞) = √(1/3)."""
    r = A.oa_loesung(3.0, 0.05, [0.0, 1000.0])
    assert r[0] == pytest.approx(0.05) and r[1] == pytest.approx(math.sqrt(1 / 3))
    # von Hand bei t = 2: s = (1/3) / (1 + (1/3/0,0025 − 1) e^{−2}) mit s₀ = 0,0025
    s = (1 / 3) / (1 + ((1 / 3) / 0.0025 - 1) * math.exp(-2.0))
    assert A.oa_loesung(3.0, 0.05, 2.0) == pytest.approx(math.sqrt(s))


def test_ott_antonsen_loesung_erfuellt_die_differenzialgleichung():
    """r' = (K/2 − γ) r − (K/2) r³ per zentraler Differenz für drei Werte K (über, an und unter der Schwelle)."""
    for K in (3.0, 2.0, 1.5):
        h = 1e-5
        for t in (0.5, 2.0, 5.0):
            r = float(A.oa_loesung(K, 0.1, t))
            dr = (float(A.oa_loesung(K, 0.1, t + h)) - float(A.oa_loesung(K, 0.1, t - h))) / (2 * h)
            assert dr == pytest.approx((K / 2 - 1.0) * r - (K / 2) * r**3, abs=1e-7), (K, t)


def test_oa_start_hat_die_vorgegebene_ordnung_und_ist_vom_seed_abhaengig():
    th = A.oa_start(4000, 0.1, 5)
    assert A.ordnung(th) == pytest.approx(0.1, abs=2e-3)
    assert np.array_equal(th, A.oa_start(4000, 0.1, 5)) and not np.array_equal(th, A.oa_start(4000, 0.1, 6))
    assert sorted(th.tolist()) == sorted(A.oa_start(4000, 0.1, 6).tolist())          # nur die Zuordnung ändert sich


def test_splitmix64_bekannter_erster_wert_und_mischen():
    """Referenzwert des SplitMix64 mit Zufalls-Seed 0 (Vigna, öffentliche Referenzimplementierung): 0xE220A8397B1DCDAF."""
    assert SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF
    items = list(range(50))
    SplitMix64(3).shuffle(items)
    assert sorted(items) == list(range(50)) and items != list(range(50))


def test_startphasen_liegen_in_null_bis_zwei_pi_und_sind_reproduzierbar():
    th = A.start_phasen(500, 9)
    assert th.min() >= 0 and th.max() < 2 * math.pi and np.array_equal(th, A.start_phasen(500, 9))
    assert abs(A.ordnung(th)) < 0.1             # gleichverteilt: r etwa 1/√N = 0,045
