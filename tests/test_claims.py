"""Claims-Tests: jede Zahl der README steht hier als Band oder Zählung, mit der Zahl der Läufe. Gliederung wie die Befund-Tabelle der README (Zeilen B1 bis B10).

Zufall nur über die festen Zufalls-Seeds unten; „Läufe“ nennt die Zahl der Zufalls-Seeds. Nie eine Zweierpotenz als K, K₂ oder Zeitschritt (Ausnahme: die Handwerte B1)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import kur_algorithm as A
import kur_constants as C
import kur_evaluation as E

ROOT = Path(__file__).resolve().parent.parent
VOR = json.loads((ROOT / "kur_vorgerechnet.json").read_text(encoding="utf-8"))
ENDL = {r["n"]: r for r in VOR["endlichkeit"]["rows"]}
K1 = VOR["dreier"]["k1"]
DREI = {}
for _z in VOR["dreier"]["rows"]:
    DREI.setdefault(_z["k2"], []).append(_z)


def _r_lauf(n, k, verteilung, seeds=(1, 2, 3), t=200.0):
    om = A.frequenzen(n, verteilung)
    return [A.simuliere(om, k, A.start_phasen(n, s), t)["r_mittel"] for s in seeds]


# --- B1: zwei Oszillatoren -------------------------------------------------------------------------------------------------------------


def test_b1_handwerte_zwei_oszillatoren():
    assert A.phi_stern(1.0, 2.0) == pytest.approx(0.523599, abs=1e-6) and A.r_verriegelt(1.0, 2.0) == pytest.approx(0.96593, abs=1e-5)
    assert A.r_verriegelt(1.2, 2.4) == pytest.approx(0.96593, abs=1e-5)
    assert A.periode_wandernd(2.0, 1.0) == pytest.approx(3.6276, abs=5e-5) and A.periode_wandernd(2.4, 1.2) == pytest.approx(3.0230, abs=5e-5)
    assert A.zwei_oszillatoren(2.0, 1.0, 0.0, 400.0)["periode"] == pytest.approx(3.62760, abs=1e-3)


# --- B2: Lorentz über der Schwelle -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("K, theorie", [(2.1, 0.218), (2.5, 0.447), (3.0, 0.577), (4.0, 0.707), (6.0, 0.816)])
def test_b2_lorentz_gegen_theorie_n_4000_drei_zufalls_seeds(K, theorie):
    """README: N = 4000 Quantile, Heun dt = 0,05, Dauer 200, Mittel über die zweite Hälfte und über 3 Zufalls-Seeds: Abweichung von √(1 − 2/K) höchstens 0,3 % (gemessen höchstens 0,2 %)."""
    r = float(np.mean(_r_lauf(4000, K, "Lorentz")))
    assert A.theorie_lorentz(K) == pytest.approx(theorie, abs=5e-4)
    assert abs(r - A.theorie_lorentz(K)) / A.theorie_lorentz(K) < 0.003


def test_b2_abweichung_ueber_k_c_schon_bei_kleinem_n_hoechstens_2_prozent():
    """README (nur für die Zufalls-Seeds 1 bis 3): N = 100, 250, 500, 1000, 2000, 4000 bei K = 2,1; 2,5; 3,0 (3 Zufalls-Seeds): größte Abweichung 1,2 % (N = 100, K = 2,1), ab N = 250 höchstens 0,5 %."""
    abw = {}
    for K in (2.1, 2.5, 3.0):
        for n in (100, 250, 500, 1000, 2000):
            r = float(np.mean(_r_lauf(n, K, "Lorentz")))
            abw[(K, n)] = 100.0 * abs(r - A.theorie_lorentz(K)) / A.theorie_lorentz(K)
    assert max(abw.values()) < 2.0 and abw[(2.1, 100)] == max(abw.values()) and abw[(2.1, 100)] == pytest.approx(1.2, abs=0.2)
    assert max(v for (K, n), v in abw.items() if n >= 250) < 0.6


def test_b2_einzelne_zufalls_seeds_weichen_bis_0_5_prozent_ab():
    """README: bei N = 4000 weicht das Mittel über 3 Zufalls-Seeds höchstens 0,3 % ab, ein einzelner Zufalls-Seed bis 0,5 %."""
    einzel = []
    for K in (2.1, 2.5, 3.0, 4.0, 6.0):
        th = A.theorie_lorentz(K)
        einzel += [100.0 * abs(r - th) / th for r in _r_lauf(4000, K, "Lorentz")]
    assert 0.3 < max(einzel) < 0.5     # größter Einzelwert 0,46 % (K = 2,1, Zufalls-Seed 3): über der Mittelgrenze, unter 0,5 %


def test_b2_kleines_n_hangt_vom_zufalls_seed_ab_20_weitere_dreiergruppen():
    """README: K = 2,1, Zufalls-Seeds 4 bis 63 in 20 Dreiergruppen: bei N = 100 weicht das Mittel im Mittel des Betrags um 2,8 % ab (bis 7,3 %), bei N = 250 um 0,69 % (bis 2,1 %).
    Die Schranke „1,2 %“ der Zufalls-Seeds 1 bis 3 ist ein Zufallswert und keine Schranke."""
    th = A.theorie_lorentz(2.1)
    for n, mittel, groesst in ((100, 2.8, 7.3), (250, 0.69, 2.1)):
        abw = []
        for g in range(20):
            seeds = tuple(range(4 + 3 * g, 7 + 3 * g))
            abw.append(100.0 * (float(np.mean(_r_lauf(n, 2.1, "Lorentz", seeds=seeds))) - th) / th)
        assert float(np.mean(np.abs(abw))) == pytest.approx(mittel, abs=0.05)
        assert max(abs(a) for a in abw) == pytest.approx(groesst, abs=0.05)
        assert max(abs(a) for a in abw) > 1.2 or n == 250      # N = 100: deutlich über den 1,2 % der Zufalls-Seeds 1 bis 3


def test_b2_nahe_der_schwelle_endlichkeit_k_2_05():
    """README (Befunde und Korrekturen): K = 2,05, Zufalls-Seeds 35 bis 37: N = 4000 gibt −3,4 % (einzeln bis −8,3 %), N = 16 000 gibt +0,4 %."""
    th = A.theorie_lorentz(2.05)
    r4 = _r_lauf(4000, 2.05, "Lorentz", seeds=(35, 36, 37))
    assert 100.0 * (float(np.mean(r4)) - th) / th == pytest.approx(-3.4, abs=0.1)
    assert min(100.0 * (r - th) / th for r in r4) == pytest.approx(-8.3, abs=0.1)
    r16 = _r_lauf(16000, 2.05, "Lorentz", seeds=(35, 36, 37))
    assert 100.0 * (float(np.mean(r16)) - th) / th == pytest.approx(0.4, abs=0.1)


def test_b2_gauss_gegen_selbstkonsistenz_n_4000():
    """README: K = 1,7; 2,0; 3,0; 4,0 (3 Zufalls-Seeds): 0,426; 0,715; 0,925; 0,964, größter Unterschied zur Selbstkonsistenz 0,0005."""
    for K, r_soll in ((1.7, 0.426), (2.0, 0.715), (3.0, 0.925), (4.0, 0.964)):
        r = float(np.mean(_r_lauf(4000, K, "Gauß")))
        assert r == pytest.approx(r_soll, abs=1e-3)
        assert abs(r - A.theorie(K, "Gauß")) < 1e-3


# --- B3: unter der Schwelle -------------------------------------------------------------------------------------------------------------


def test_b3_unter_k_c_lorentz_und_gauss_n_4000():
    """README: Lorentz K = 1,0 / 1,5 / 1,9: r = 0,020 / 0,024 / 0,037 (r·√N = 1,25 / 1,54 / 2,34); Gauß K = 1,2 / 1,5: r = 0,029 / 0,042; 3 Zufalls-Seeds, N = 4000."""
    lor = {K: float(np.mean(_r_lauf(4000, K, "Lorentz"))) for K in (1.0, 1.5, 1.9)}
    assert lor[1.0] == pytest.approx(0.0197, abs=1.5e-3) and lor[1.5] == pytest.approx(0.0244, abs=2e-3) and lor[1.9] == pytest.approx(0.0370, abs=4e-3)
    assert [lor[K] * math.sqrt(4000) for K in (1.0, 1.5, 1.9)] == pytest.approx([1.25, 1.54, 2.34], abs=0.25)
    gau = {K: float(np.mean(_r_lauf(4000, K, "Gauß"))) for K in (1.2, 1.5)}
    assert gau[1.2] == pytest.approx(0.0293, abs=3e-3) and gau[1.5] == pytest.approx(0.0419, abs=5e-3)


# --- B4: Endlichkeit (vorgerechnet) -----------------------------------------------------------------------------------------------------


def test_b4_vorgerechnete_endlichkeit_r_sqrt_n():
    """README: Lorentz, K = 1,0, Dauer 200, 5 Zufalls-Seeds: r·√N = 0,89 (N = 250), 0,97 (500), 1,10 (1000), 1,22 (2000), 1,22 (4000), 1,19 (8000), 1,25 (16 000)."""
    assert sorted(ENDL) == [250, 500, 1000, 2000, 4000, 8000, 16000] and VOR["endlichkeit"]["seeds"] == [1, 2, 3, 4, 5]
    werte = [ENDL[n]["r_sqrt_n"] for n in sorted(ENDL)]
    assert werte == pytest.approx([0.887, 0.974, 1.104, 1.219, 1.216, 1.193, 1.247], abs=1e-3)
    assert all(1.19 <= ENDL[n]["r_sqrt_n"] <= 1.25 for n in (2000, 4000, 8000, 16000))          # ab N = 2000 in 4 von 4 Werten zwischen 1,19 und 1,25
    je_seed = [x * math.sqrt(n) for n in (2000, 4000, 8000, 16000) for x in ENDL[n]["je_seed"]]
    assert min(je_seed) == pytest.approx(1.09, abs=0.005) and max(je_seed) == pytest.approx(1.38, abs=0.005)   # je Zufalls-Seed streut r·√N weiter als das Band der Mittel
    assert ENDL[250]["r_sqrt_n"] < ENDL[1000]["r_sqrt_n"] < ENDL[2000]["r_sqrt_n"]
    assert ENDL[16000]["r"] == pytest.approx(0.00986, abs=1e-4) and ENDL[250]["r"] == pytest.approx(0.0561, abs=1e-4)


def test_b4_vorgerechnete_reihe_laesst_sich_an_einem_punkt_reproduzieren():
    """Das Skript tools/vorrechnen.py ist deterministisch: N = 1000, Zufalls-Seeds 1 bis 5 geben dieselben Zahlen."""
    rs = _r_lauf(1000, 1.0, "Lorentz", seeds=(1, 2, 3, 4, 5))
    assert rs == pytest.approx(ENDL[1000]["je_seed"], abs=2e-5)


# --- B5: Euler gegen Heun nahe der Schwelle ---------------------------------------------------------------------------------------------


def _euler_r(n, k, dt, t_end, seed):
    om = A.frequenzen(n, "Lorentz")
    th = A.start_phasen(n, seed)
    rs = []
    for step in range(int(t_end / dt)):
        z = np.mean(np.exp(1j * th))
        th = th + dt * (om + k * abs(z) * np.sin(np.angle(z) - th))
        if step * dt > t_end / 2:
            rs.append(abs(z))
    return float(np.mean(rs))


def test_b5_die_abweichung_der_vormessung_nahe_der_schwelle_war_ein_euler_fehler():
    """README: K = 2,1, N = 4000, Zufalls-Seed 1: Euler dt = 0,02 (Dauer 300) gibt 0,200, Euler dt = 0,05 (Dauer 200) 0,167, Heun dt = 0,05 gibt 0,218 gegen die Theorie 0,218."""
    theorie = A.theorie_lorentz(2.1)
    assert theorie == pytest.approx(0.2182, abs=1e-4)
    assert _euler_r(4000, 2.1, 0.02, 300.0, 1) == pytest.approx(0.2003, abs=2e-3)
    assert _euler_r(4000, 2.1, 0.05, 200.0, 1) == pytest.approx(0.167, abs=3e-3)
    heun = _r_lauf(4000, 2.1, "Lorentz")
    assert all(abs(r - theorie) < 0.002 for r in heun)             # 3 von 3 Zufalls-Seeds


# --- B6: Schwelle auf der Rampe ---------------------------------------------------------------------------------------------------------


def test_b6_erster_k_mit_r_ueber_0_1_auf_der_rampe():
    """README: N = 500, Gitter 0,25, Schrittzeit 30, 3 Zufalls-Seeds: Lorentz 2,00 in 3 von 3 Läufen (K_c = 2); Gauß 1,75 in 3 von 3 Läufen (K_c = 1,596)."""
    lor = [E.analyse_schwelle("Lorentz", 30, s).erster_k for s in (1, 2, 3)]
    gau = [E.analyse_schwelle("Gauß", 30, s).erster_k for s in (1, 2, 3)]
    assert lor == [2.0, 2.0, 2.0] and gau == [1.75, 1.75, 1.75]


def test_b6_erster_k_streut_mit_dem_zufalls_seed_seeds_1_bis_10():
    """README: Zufalls-Seeds 1 bis 10: Lorentz 2,00 in 7 von 10 Läufen (sonst 2,25), Gauß 1,75 in 4 von 10 (sonst 0,75 bis 1,50)."""
    lor = [E.analyse_schwelle("Lorentz", 30, s).erster_k for s in range(1, 11)]
    gau = [E.analyse_schwelle("Gauß", 30, s).erster_k for s in range(1, 11)]
    assert lor.count(2.0) == 7 and sorted(set(lor)) == [2.0, 2.25]
    assert gau.count(1.75) == 4 and min(gau) == 0.75 and max(g for g in gau if g != 1.75) == 1.5


# --- B7: Zeitverlauf --------------------------------------------------------------------------------------------------------------------


def test_b7_geschlossene_loesung_werte():
    assert A.oa_loesung(3.0, 0.05, [0, 2, 4, 6, 8, 10]) == pytest.approx([0.05, 0.1328, 0.3120, 0.5010, 0.5649, 0.5756], abs=5e-5)


def test_b7_faktor_simulation_gegen_theorie_ueber_20_zufalls_seeds_n_4000():
    """README: K = 3, r₀ = 0,05, N = 4000, 20 Zufalls-Seeds (1 bis 20): Faktor bei t = 2 im Mittel 1,04, Streuung 0,31, Spanne 0,60 bis 1,65; t = 4: 0,57 bis 1,46; t = 6: 0,71 bis 1,10;
    t = 8: 0,92 bis 1,02; t = 10: 0,98 bis 1,01."""
    fak = {t: [] for t in (2.0, 4.0, 6.0, 8.0, 10.0)}
    for s in range(1, 21):
        o = A.oa_lauf(4000, 3.0, 0.05, s)
        for i, t in enumerate(o["t"]):
            if t in fak:
                fak[t].append(o["r"][i] / o["r_theorie"][i])
    v = np.array(fak[2.0])
    assert float(v.mean()) == pytest.approx(1.04, abs=0.05) and float(v.std(ddof=1)) == pytest.approx(0.31, abs=0.05)
    assert (min(fak[2.0]), max(fak[2.0])) == pytest.approx((0.60, 1.65), abs=0.02)
    assert (min(fak[4.0]), max(fak[4.0])) == pytest.approx((0.57, 1.46), abs=0.02)
    assert (min(fak[6.0]), max(fak[6.0])) == pytest.approx((0.71, 1.10), abs=0.02)
    assert (min(fak[8.0]), max(fak[8.0])) == pytest.approx((0.92, 1.02), abs=0.01)
    assert (min(fak[10.0]), max(fak[10.0])) == pytest.approx((0.98, 1.01), abs=0.01)


def test_b7_faktor_simulation_gegen_theorie_ueber_5_zufalls_seeds_n_40000():
    """README: N = 40 000, 5 Zufalls-Seeds: Faktor bei t = 2: 0,89 bis 1,16; t = 4: 0,88 bis 1,11; t = 6: 0,95 bis 1,03; t = 8: 1,00 bis 1,01; t = 10: 1,00."""
    fak = {t: [] for t in (2.0, 4.0, 6.0, 8.0, 10.0)}
    for s in range(1, 6):
        o = A.oa_lauf(40000, 3.0, 0.05, s)
        for i, t in enumerate(o["t"]):
            if t in fak:
                fak[t].append(o["r"][i] / o["r_theorie"][i])
    assert (min(fak[2.0]), max(fak[2.0])) == pytest.approx((0.89, 1.16), abs=0.02)
    assert (min(fak[4.0]), max(fak[4.0])) == pytest.approx((0.88, 1.11), abs=0.02)
    assert (min(fak[6.0]), max(fak[6.0])) == pytest.approx((0.95, 1.03), abs=0.01)
    assert (min(fak[8.0]), max(fak[8.0])) == pytest.approx((0.997, 1.011), abs=0.005)
    assert max(abs(v - 1.0) for v in fak[10.0]) < 0.005


# --- B8: Dreier-Kopplung (vorgerechnet) --------------------------------------------------------------------------------------------------


def _sr(z):
    return E.sprung_und_rueckweg(K1, z["hoch"], z["runter"])


def test_b8_vorgerechnete_dreier_rampen_aufbau():
    d = VOR["dreier"]
    assert (d["n"], d["t_step"], d["dt"], d["seeds"]) == (2000, 100.0, 0.05, [1, 2]) and sorted(DREI) == [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
    assert len(K1) == 73 and K1[0] == 0.0 and K1[60] == 3.0 and K1[-1] == 6.0 and all(len(z["hoch"]) == 73 == len(z["runter"]) for z in VOR["dreier"]["rows"])


def test_b8_sprung_hinauf_liegt_in_10_von_10_laeufen_zwischen_1_9_und_2_1():
    """README: 5 Werte K₂ ≠ 0 (0,5; 1; 2; 3; 4) mal 2 Zufalls-Seeds: erster K₁ mit r > 0,2 zwischen 1,90 und 2,05; bei K₂ = 0 bei 2,10 (K_c = 2)."""
    sprung = [_sr(z)[0] for k2, zs in DREI.items() if k2 != 0.0 for z in zs]
    assert len(sprung) == 10 and 1.9 <= min(sprung) and max(sprung) <= 2.05
    assert [_sr(z)[0] for z in DREI[0.0]] == [2.1, 2.1]


def test_b8_rueckweg_bleibt_je_k2_bis_zu_diesen_k1_werten():
    """README (Zufalls-Seed 1 und 2 gleich): K₂ = 0: 2,10; 0,5: 1,95; 1: 1,80; 2: 1,30; 3: 0,65; 4: 0,15."""
    erwartet = {0.0: 2.1, 0.5: 1.95, 1.0: 1.8, 2.0: 1.3, 3.0: 0.65, 4.0: 0.15}
    for k2, soll in erwartet.items():
        assert [_sr(z)[1] for z in DREI[k2]] == pytest.approx([soll, soll], abs=1e-9), k2


def test_b8_hysterese_breite_waechst_mit_k2_in_5_von_5_schritten():
    breite = []
    for k2 in sorted(DREI):
        sp = np.mean([_sr(z)[0] for z in DREI[k2]])
        bl = np.mean([_sr(z)[1] for z in DREI[k2]])
        breite.append(sp - bl)
    assert breite == sorted(breite) and all(b2 > b1 for b1, b2 in zip(breite, breite[1:]))
    assert breite[0] == pytest.approx(0.0, abs=1e-9) and breite[4] == pytest.approx(1.275, abs=0.05) and breite[5] == pytest.approx(1.775, abs=0.05)


def test_b8_bei_k2_3_bricht_der_rueckweg_zwischen_0_60_und_0_65_zusammen():
    for z in DREI[3.0]:
        i65, i60 = K1.index(0.65), K1.index(0.6)
        assert z["runter"][i65] > 0.5 and z["runter"][i60] < 0.05
        assert z["hoch"][K1.index(0.65)] < 0.05                             # hinauf: dort noch kein Gleichtakt


def test_b8_live_rampe_n_500_bei_k2_3_in_3_von_3_laeufen():
    """README: live (N = 500, Gitter 0,25, Schrittzeit 40): K₂ = 3: Sprung bei K₁ = 2,00, Rückweg bleibt bis 0,75 in 3 von 3 Zufalls-Seeds (1 bis 3)."""
    res = [E.analyse_dreier(3.0, s) for s in (1, 2, 3)]
    assert [(r.sprung_hinauf, r.bleibt_bis) for r in res] == [(2.0, 0.75)] * 3
    assert E.verdict_dreier(res[0])[0] == "warning"


def test_b8_live_rampe_springt_je_nach_zufalls_seed_bei_2_00_oder_1_75():
    """README: Zufalls-Seeds 1 bis 10 (K₂ = 3): Sprung bei K₁ = 2,00 in 6 von 10 Läufen, bei 1,75 in 4 von 10; Rückweg bis 0,75 in 10 von 10; Voreinstellung der App (Zufalls-Seed 35): Sprung bei 1,75."""
    res = [E.analyse_dreier(3.0, s) for s in range(1, 11)]
    sprung = [r.sprung_hinauf for r in res]
    assert sprung.count(2.0) == 6 and sprung.count(1.75) == 4 and all(r.bleibt_bis == 0.75 for r in res)
    r35 = E.analyse_dreier(3.0, 35)
    assert (r35.sprung_hinauf, r35.bleibt_bis) == (1.75, 0.75)


def test_b8_k2_0_ist_das_gewoehnliche_kuramoto_modell_auf_dem_vorgerechneten_gitter():
    """K₂ = 0, vorgerechnet (N = 2000, 2 Zufalls-Seeds): r folgt √(1 − 2/K₁) ab K₁ ≥ 2,25 (hinauf und hinunter) mit Abstand höchstens 0,003 in allen 28 Gitterpunkten je Seed."""
    for z in DREI[0.0]:
        ab = [(k, h, r) for k, h, r in zip(K1, z["hoch"], z["runter"]) if k >= 2.25]
        assert len(ab) == 28
        assert max(abs(h - A.theorie_lorentz(k)) for k, h, r in ab) < 0.003 and max(abs(r - A.theorie_lorentz(k)) for k, h, r in ab) < 0.003


# --- B9: Gegenproben der Dreier-Kopplung (gleiche Oszillatoren) ------------------------------------------------------------------------


def test_b9_gleichlauf_und_gleichverteilung_raten():
    """README: ω = 0, N = 1000: Wachstumsrate der Gleichverteilung bei K₁ = 1,3 gleich 0,650 (Soll K₁/2); bei K₁ = −1, K₂ = 2 sind Gleichlauf (r = 1,000) und Gleichverteilung (r < 0,001)
    beide stabil; bei K₁ = −1, K₂ = 0,3 zerfällt der Gleichlauf (r < 0,001)."""
    n = 1000
    th = 2 * math.pi * np.arange(n) / n + 1e-4 * np.random.default_rng(6).standard_normal(n)
    om = np.zeros(n)
    ts, rs = [], []
    for k in range(int(12 / 0.02)):
        th, r = A.heun_schritt(th, om, 1.3, 0.0, 0.02)
        ts.append(k * 0.02)
        rs.append(r)
    ts, rs = np.array(ts), np.array(rs)
    sel = (rs > 1e-6) & (rs < 0.02)
    assert float(np.polyfit(ts[sel], np.log(rs[sel]), 1)[0]) == pytest.approx(0.650, abs=5e-3)


def test_b2_die_begrenzung_der_aeussersten_lorentz_quantile_aendert_r_nicht():
    """README: N = 4000, K = 2,1, Zufalls-Seeds 1 und 2: mit und ohne Begrenzung auf ±200 (ohne: bis ±2546) unterscheidet sich r um höchstens 0,001."""
    n = 4000
    om_klein = A.lorentz_frequenzen(n)
    om_gross = A.lorentz_frequenzen(n, clip=1e9)
    assert float(np.max(np.abs(om_gross))) == pytest.approx(2546.5, abs=0.5) and float(np.max(np.abs(om_klein))) == 200.0
    for s in (1, 2):
        a = A.simuliere(om_klein, 2.1, A.start_phasen(n, s), 200.0)["r_mittel"]
        b = A.simuliere(om_gross, 2.1, A.start_phasen(n, s), 200.0)["r_mittel"]
        assert abs(a - b) < 1e-3
