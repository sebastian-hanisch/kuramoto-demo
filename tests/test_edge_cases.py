"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): N = 1, N = 2, K = 0, K genau K_c, ungültige Eingaben, Ausreißer der Eigenfrequenzen."""

import math

import numpy as np
import pytest

import kur_algorithm as A
import kur_constants as C
import kur_evaluation as E


def test_n_gleich_eins_und_n_gleich_zwei():
    assert A.ordnung(np.array([0.4])) == pytest.approx(1.0)
    assert len(A.lorentz_frequenzen(1)) == 1 and A.lorentz_frequenzen(1)[0] == pytest.approx(0.0, abs=1e-12)
    om2 = A.gauss_frequenzen(2)
    assert om2 == pytest.approx([-0.67449, 0.67449], abs=1e-5)             # Quantile bei 1/4 und 3/4 der Normalverteilung
    sim = A.simuliere(om2, 3.0, np.array([0.0, 2.0]), 20.0)
    assert 0.0 <= sim["r_mittel"] <= 1.0


def test_k_gleich_null_ist_reine_dephasierung_und_k_gleich_kc_nur_im_band():
    om = A.frequenzen(1000, "Lorentz")
    th0 = A.start_phasen(1000, 3)
    assert A.simuliere(om, 0.0, th0, 5.0)["theta"] == pytest.approx(th0 + om * 5.0, abs=1e-9)
    # genau K_c = 2: nie auf Gleitkomma-Gleichheit, nur ein Band (Theorie 0, gemessen von der Ordnung 1/√N bis etwa 0,1)
    r = A.simuliere(om, A.kc("Lorentz"), th0, 200.0)["r_mittel"]
    assert 0.0 < r < 0.2
    assert A.theorie(A.kc("Lorentz"), "Lorentz") == 0.0 and A.theorie(A.kc("Gauß") + 1e-9, "Gauß") < 1e-3


def test_alle_eigenfrequenzen_gleich_und_ohne_ausreisser():
    om = np.full(30, 0.5)
    sim = A.simuliere(om, 1.0, A.start_phasen(30, 1), 40.0)
    assert sim["r"][-1] > 0.99
    # bei Lorentz sind die äußersten Quantile auf ±200 begrenzt
    assert np.max(np.abs(A.lorentz_frequenzen(2000))) == C.OMEGA_CLIP


def test_ungueltige_verteilung_und_nur_ein_schritt():
    for f in (lambda: A.frequenzen(10, "Cauchy"), lambda: A.kc("Cauchy"), lambda: A.theorie(3.0, "Cauchy")):
        with pytest.raises(ValueError):
            f()
    sim = A.simuliere(np.zeros(5), 1.0, np.zeros(5), 0.01)
    assert len(sim["r"]) == 1 and sim["r_mittel"] == pytest.approx(1.0)


def test_zwei_oszillatoren_randfaelle():
    assert A.verriegelt(0.0, 0.0) and A.verriegelt(0.0, 3.0)
    z = A.zwei_oszillatoren(0.0, 2.4, 1.0, 20.0)
    assert z["phi"][-1] == pytest.approx(0.0, abs=1e-9) and z["r"][-1] == pytest.approx(1.0, abs=1e-9)       # Δω = 0: Synchronisation mit φ* = 0
    # genau |Δω| = K: verriegelt (φ* = π/2), die Annäherung ist nur algebraisch (nie auf Gleichheit prüfen)
    assert A.phi_stern(2.4, 2.4) == pytest.approx(math.pi / 2) and A.r_verriegelt(2.4, 2.4) == pytest.approx(math.sqrt(2) / 2)
    z = A.zwei_oszillatoren(2.4, 2.4, 0.5, 40.0)
    assert 0.5 < z["phi"][-1] < math.pi / 2 + 1e-6 and math.isnan(z["periode"])


def test_rampe_mit_einem_k_wert_und_negativem_k1():
    om = A.frequenzen(100, "Lorentz")
    r, th = A.rampe(om, [3.0], 0.0, A.start_phasen(100, 1), 5.0)
    assert len(r) == 1 and len(th) == 100
    r, _ = A.rampe(om, [-1.0, -2.0], 0.0, A.start_phasen(100, 1), 5.0)
    assert all(0.0 <= v <= 1.0 for v in r)


def test_reglergrenzen_rechnen():
    for k in (C.K_MIN, C.K_MAX):
        g = E.analyse_gleichtakt(C.N_MIN, k, "Lorentz", 1)
        assert 0.0 <= g.r_mittel <= 1.0
    for dw in (C.DW_MIN, C.DW_MAX):
        z = E.analyse_zwei(dw, C.K_MIN)
        assert len(z.t) == len(z.phi)
    for r0 in (C.R0_MIN, C.R0_MAX):
        zv = E.analyse_zeitverlauf(C.K_MAX, r0, 1)
        assert zv.r_klein[0] == pytest.approx(r0, abs=5e-3)
    for k2 in (C.K2_MIN, C.K2_MAX):
        d = E.analyse_dreier(k2, 1)
        assert len(d.hoch) == len(C.RAMPE_K1)


def test_sprung_und_rueckweg_randfaelle():
    ks = (0.0, 1.0, 2.0, 3.0)
    sp, bl = E.sprung_und_rueckweg(ks, (0.0, 0.0, 0.5, 0.6), (0.0, 0.4, 0.5, 0.6))
    assert (sp, bl) == (2.0, 1.0)
    sp, bl = E.sprung_und_rueckweg(ks, (0.0, 0.0, 0.5, 0.6), (0.5, 0.0, 0.5, 0.6))          # Lücke im Rückweg: zählt nur der durchgehende Teil
    assert bl == 2.0
    sp, bl = E.sprung_und_rueckweg(ks, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    assert math.isnan(sp) and math.isnan(bl)


def test_de_schreibt_nie_minus_null():
    assert E.de(-0.00001, 2) == "0,00" and E.de(-0.00001, 2, plus=True) == "+0,00"
    assert E.de(-1.5, 1) == "−1,5" and E.de(2.25, 2, plus=True) == "+2,25"
