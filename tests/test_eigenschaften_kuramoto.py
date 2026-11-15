"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2): Aussagen, die für das Modell gelten müssen, ohne dass man das richtige Ergebnis kennt.

Alle ω_i um c verschieben ändert r(t) nicht (Bezugssystem dreht sich); Spiegeln (θ, ω) → (−θ, −ω) ändert r nicht; Permutation der Oszillatoren ändert r nicht; r liegt in [0, 1];
K = 0 gibt reine Dephasierung (r(t) exakt aus θ₀ + ω t); Zeitskalierung (ω, K mal c, Zeit durch c) gibt dieselbe Bahn; gleiche Eigenfrequenzen und K > 0: r wächst gegen 1
(60 Zufallsstarts); gleicher Zufalls-Seed gleiche Ausgabe."""

import math

import numpy as np
import pytest

import kur_algorithm as A


def _system(n=200, seed=3):
    return A.frequenzen(n, "Gauß"), A.start_phasen(n, seed)


@pytest.mark.parametrize("c", [0.7, -1.9])
def test_alle_eigenfrequenzen_um_c_verschieben_aendert_r_nicht(c):
    om, th0 = _system()
    a = A.simuliere(om, 2.2, th0, 20.0)["r"]
    b = A.simuliere(om + c, 2.2, th0, 20.0)["r"]
    assert np.max(np.abs(a - b)) < 1e-8


def test_spiegeln_aendert_r_nicht():
    om, th0 = _system()
    a = A.simuliere(om, 2.2, th0, 20.0, k2=0.8)["r"]
    b = A.simuliere(-om, 2.2, -th0, 20.0, k2=0.8)["r"]
    assert np.max(np.abs(a - b)) < 1e-12


def test_permutation_der_oszillatoren_aendert_r_nicht():
    om, th0 = _system()
    perm = np.random.default_rng(2).permutation(len(om))
    a = A.simuliere(om, 2.2, th0, 20.0)["r"]
    b = A.simuliere(om[perm], 2.2, th0[perm], 20.0)["r"]
    assert np.max(np.abs(a - b)) < 1e-10


def test_r_liegt_immer_zwischen_null_und_eins():
    for seed in range(12):
        om = A.frequenzen(100, "Lorentz")
        r = A.simuliere(om, 0.5 + 0.5 * seed, A.start_phasen(100, seed), 10.0, k2=(seed % 3) - 1.0)["r"]
        assert r.min() >= 0.0 and r.max() <= 1.0 + 1e-12


def test_ohne_kopplung_ist_r_reine_dephasierung():
    om, th0 = _system(100)
    sim = A.simuliere(om, 0.0, th0, 10.0)
    for k in (0, 17, 99, 199):
        t = sim["t"][k]
        assert sim["r"][k] == pytest.approx(A.ordnung(th0 + om * t), abs=1e-12)


@pytest.mark.parametrize("c", [1.7, 0.3])
def test_zeitskalierung_gleiche_bahn(c):
    """θ_i' = c ω_i + c K R sin(…) mit Zeit t/c ist dieselbe Bahn: gleiche Schrittzahl, dt/c."""
    om, th0 = _system(100)
    a = A.simuliere(om, 2.2, th0, 10.0, dt=0.05)["r"]
    b = A.simuliere(om * c, 2.2 * c, th0, 10.0 / c, dt=0.05 / c)["r"]
    assert np.max(np.abs(a - b)) < 1e-9


def test_gleiche_eigenfrequenzen_und_kopplung_ordnen_sich_in_60_von_60_laeufen():
    om = np.zeros(50)
    n_geordnet = 0
    for seed in range(60):
        r = A.simuliere(om, 1.3, A.start_phasen(50, seed), 25.0)["r"]
        n_geordnet += int(r[-1] > 0.99)
    assert n_geordnet == 60


def test_gleicher_zufalls_seed_gleiche_ausgabe_und_anderer_seed_andere_bahn():
    om = A.frequenzen(200, "Lorentz")
    a = A.simuliere(om, 3.0, A.start_phasen(200, 5), 5.0)["r"]
    b = A.simuliere(om, 3.0, A.start_phasen(200, 5), 5.0)["r"]
    c = A.simuliere(om, 3.0, A.start_phasen(200, 6), 5.0)["r"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_ein_einzelner_oszillator_hat_immer_r_gleich_eins():
    r = A.simuliere(np.array([0.7]), 3.0, np.array([1.1]), 5.0)["r"]
    assert np.allclose(r, 1.0, atol=1e-12)


def test_k_gleich_null_und_gleichlauf_bleibt_gleichlauf():
    """ω = 0, alle θ gleich, beliebige Kopplung: nichts bewegt sich, r bleibt 1."""
    th0 = np.full(20, 0.8)
    for k1, k2 in ((0.0, 0.0), (2.5, 0.0), (-1.0, 2.0)):
        sim = A.simuliere(np.zeros(20), k1, th0, 5.0, k2=k2)
        assert np.allclose(sim["r"], 1.0, atol=1e-12) and np.allclose(sim["theta"], 0.8, atol=1e-12)


def test_ordnungsparameter_ist_invariant_unter_gemeinsamer_phasenverschiebung():
    th = A.start_phasen(100, 4)
    assert A.ordnung(th + 1.234) == pytest.approx(A.ordnung(th), abs=1e-13)
    assert A.ordnung(th % (2 * math.pi)) == pytest.approx(A.ordnung(th), abs=1e-13)
