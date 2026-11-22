"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Text steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Ergebniszeilen, nicht Zufalls-Seeds. Zahlen im Text sind in deutscher Schreibweise (Komma, „−“)."""

import math

import kur_constants as C
import kur_evaluation as E


def test_de_formatiert_komma_und_minuszeichen():
    assert E.de(0.5774, 3) == "0,577" and E.de(-0.5, 3) == "−0,500" and E.de(0.0053, 4, plus=True) == "+0,0053"


def _zwei(dw, k, ver, phi=float("nan"), r=float("nan"), per_f=float("nan"), per_g=float("nan")):
    return E.Zwei(dw, k, ver, phi, r, per_f, per_g, (0.0,), (0.0,), (1.0,))


def test_verdikt_zwei_verriegelt_mit_winkel_und_r():
    kind, text = E.verdict_zwei(_zwei(1.2, 2.4, True, math.pi / 6, math.cos(math.pi / 12)))
    assert kind == "success"
    assert "|Δω| = 1,20 ≤ K = 2,40: phase-locked bei φ* = 0,5236 rad (0,167·π), r = cos(φ*/2) = 0,966." in text


def test_verdikt_zwei_wandernd_mit_formel_und_integration():
    kind, text = E.verdict_zwei(_zwei(2.0, 1.0, False, per_f=3.6276, per_g=3.62761))
    assert kind == "warning"
    assert "|Δω| = 2,00 > K = 1,00: driftend, nicht phase-locked" in text and "= 3,628 (Integration: 3,628)" in text and "r schwankt zwischen 0 und 1" in text
    kind, text = E.verdict_zwei(_zwei(2.0, 1.0, False, per_f=3.6276))
    assert "Integration" not in text


def test_verdikt_zwei_grenze_dw_gleich_k_ist_verriegelt():
    z = E.analyse_zwei(2.4, 2.4)
    assert z.verriegelt and E.verdict_zwei(z)[0] == "success"
    assert not E.analyse_zwei(2.45, 2.4).verriegelt


def _g(k, r, theorie, kc=2.0, n=1000, verteilung="Lorentz"):
    return E.Gleichtakt(n, k, verteilung, 1, r, (r, r, r), theorie, kc, (0.0,), (r,), (0.0,), (0.0,), 0.1)


def test_verdikt_gleichtakt_ueber_der_schwelle_mit_abweichung():
    kind, text = E.verdict_gleichtakt(_g(3.0, 0.5700, 0.5774))
    assert kind == "success"
    assert "r = 0,570 gegen Theorie 0,577 (Abweichung 1,3 %; Mittel über 3 Zufalls-Seeds, N = 1000; Lorentz, K_c = 2,000)." in text


def test_verdikt_gleichtakt_schwelle_der_abweichung_liegt_bei_zwei_prozent():
    assert E.verdict_gleichtakt(_g(3.0, 0.5774 * 0.981, 0.5774))[0] == "success"           # 1,9 %: Übereinstimmung
    kind, text = E.verdict_gleichtakt(_g(3.0, 0.5774 * 0.979, 0.5774))                       # 2,1 %
    assert kind == "warning" and "Die Abweichung ist größer als 2 %." in text
    assert E.verdict_gleichtakt(_g(3.0, 0.5774 * 1.019, 0.5774))[0] == "success"           # auch nach oben


def test_verdikt_gleichtakt_unter_und_an_der_schwelle():
    kind, text = E.verdict_gleichtakt(_g(1.5, 0.0377, 0.0, n=1000))
    assert kind == "info" and "K = 1,50 ≤ K_c = 2,000: kein Gleichtakt in der Theorie (r = 0); gemessen r = 0,038, r·√N = 1,19 (Mittel über 3 Zufalls-Seeds, N = 1000)" in text
    assert "von der Ordnung 1/√N" in text
    assert E.verdict_gleichtakt(_g(2.0, 0.04, 0.0))[0] == "info"                             # genau K_c: unter oder an der Schwelle
    assert E.verdict_gleichtakt(_g(2.01, 0.04, 0.0707))[0] == "warning"                       # knapp über K_c: Theorie 0,071, gemessen 0,04 (Abweichung 43 %)


def test_verdikt_gleichtakt_gauss_nennt_die_gauss_schwelle():
    kind, text = E.verdict_gleichtakt(_g(2.5, 0.870, 0.870, kc=1.5958, verteilung="Gauß"))
    assert "Gauß, K_c = 1,596" in text and "Abweichung 0,0 %" in text


def _s(erster, kc=2.0, t_step=30, verteilung="Lorentz"):
    return E.Schwelle(verteilung, t_step, 500, (0.5, 1.0, 6.0), (0.0, 0.0, 0.8), (0.0, 0.0, 0.8), kc, erster, 0.1)


def test_verdikt_schwelle_erster_k_wert_mit_gitter():
    kind, text = E.verdict_schwelle(_s(2.25))
    assert kind == "info" and "Erster K-Wert mit r > 0,1: 2,25 (Gitter 0,25, Schrittzeit 30, N = 500, Lorentz); K_c = 2,000 aus der Theorie." in text
    kind, text = E.verdict_schwelle(_s(1.75, kc=1.5958, t_step=60, verteilung="Gauß"))
    assert "Schrittzeit 60" in text and "Gauß" in text and "K_c = 1,596" in text


def test_verdikt_schwelle_ohne_treffer():
    kind, text = E.verdict_schwelle(_s(float("nan")))
    assert kind == "warning" and "Kein K-Wert bis 6,00 mit r > 0,1" in text


def test_verdikt_endlichkeit_nennt_r_und_r_sqrt_n():
    e = E.Endlichkeit(1000, 0.0347, (0.034, 0.035, 0.035), 0.0347 * math.sqrt(1000), 0.1)
    kind, text = E.verdict_endlichkeit(e)
    assert kind == "info" and "K = 1,0 < K_c = 2: r = 0,0347, r·√N = 1,10 bei N = 1000 (Mittel über 3 Zufalls-Seeds)" in text


def _zv(k=3.0, r0=0.05):
    return E.Zeitverlauf(k, r0, (0.0, 2.0, 4.0), (0.05, 0.1328, 0.3120), (0.05, 0.2377, 0.4239), (0.05, 0.1437, 0.3252), 0.1)


def test_verdikt_zeitverlauf_faktor_und_streuung_im_standardfall():
    kind, text = E.verdict_zeitverlauf(_zv())
    assert kind == "info"
    assert "K = 3,00, Start r₀ = 0,05: bei t = 2 ist r = 0,238 (N = 4000, Faktor 1,79) und 0,144 (N = 40000, Faktor 1,08) gegen 0,133" in text
    assert "über 20 Zufalls-Seeds von 0,60 bis 1,65 bei N = 4000, über 5 von 0,89 bis 1,16 bei N = 40 000" in text


def test_verdikt_zeitverlauf_ohne_standardfall_keine_spannen():
    kind, text = E.verdict_zeitverlauf(_zv(k=2.4, r0=0.08))
    assert "K = 2,40, Start r₀ = 0,08" in text and "über 20 Zufalls-Seeds" not in text and "streut mit dem Zufalls-Seed" in text


def _d(k2, hoch, runter):
    ks = (0.0, 0.5, 1.0, 1.5)
    sp, bl = E.sprung_und_rueckweg(ks, hoch, runter)
    return E.Dreier(k2, ks, tuple(hoch), tuple(runter), sp, bl, 500, 0.1)


def test_verdikt_dreier_hysterese_keine_hysterese_und_schwelle():
    kind, text = E.verdict_dreier(_d(3.0, (0.0, 0.0, 0.0, 0.7), (0.0, 0.6, 0.65, 0.7)))
    assert kind == "warning" and "K₂ = 3,00: hinauf springt r über 0,2 bei K₁ = 1,50, der Rückweg bleibt bis K₁ = 0,50 darüber: Hysterese (Gitter 0,25 in K₁" in text
    assert "Eigene Modellwahl nach Art der Dreier-Kopplung, keine gelesene Quelle." in text
    kind, text = E.verdict_dreier(_d(0.0, (0.0, 0.0, 0.0, 0.7), (0.0, 0.0, 0.0, 0.7)))
    assert kind == "success" and "hinauf über 0,2 ab K₁ = 1,50, der Rückweg endet bei K₁ = 1,50: keine Hysterese" in text


def test_verdikt_dreier_ohne_sprung():
    kind, text = E.verdict_dreier(_d(-1.0, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))
    assert kind == "info" and "weder hinauf noch hinunter ein Gleichtakt" in text
    kind, text = E.verdict_dreier(_d(-1.0, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.5, 0.5)))
    assert kind == "warning" and "hinauf kein Gleichtakt bis K₁ = 1,50, aber beim Rückweg bleibt r bis K₁ = 1,00" in text


def test_verdikt_dreier_schwelle_r_sprung_ist_exklusiv():
    assert E.sprung_und_rueckweg((0.0, 1.0), (0.0, E.R_SPRUNG), (0.0, 0.0))[0] != 1.0
    assert E.sprung_und_rueckweg((0.0, 1.0), (0.0, E.R_SPRUNG * 1.01), (0.0, 0.0))[0] == 1.0


def test_jedes_preset_nennt_seine_hauptaussage_im_verdikt():
    """Preset-Fazits sind Behauptungen (DEMO-PLAYBOOK §11a Punkt 7): jedes Preset durchläuft sein erwartetes Verdikt."""
    s0 = E.Settings(**C.PRESETS["Über der Schwelle (Voreinstellung)"])
    g = E.analyse_gleichtakt(s0.n, s0.k, s0.verteilung, s0.seed)
    kind, text = E.verdict_gleichtakt(g)
    assert kind == "success" and "gegen Theorie 0,577" in text
    hand = E.Settings(**C.PRESETS["Von Hand"])
    assert "r = cos(φ*/2) = 0,966" in E.verdict_zwei(E.analyse_zwei(hand.dw, hand.k))[1]
    unter = E.Settings(**C.PRESETS["Unter der Schwelle"])
    kind, text = E.verdict_gleichtakt(E.analyse_gleichtakt(unter.n, unter.k, unter.verteilung, unter.seed))
    assert kind == "info" and "kein Gleichtakt in der Theorie" in text
    gauss = E.Settings(**C.PRESETS["Gauß"])
    kind, text = E.verdict_gleichtakt(E.analyse_gleichtakt(gauss.n, gauss.k, gauss.verteilung, gauss.seed))
    assert kind == "success" and "gegen Theorie 0,870" in text and "Gauß, K_c = 1,596" in text
    drei = E.Settings(**C.PRESETS["Dreier-Kopplung"])
    kind, text = E.verdict_dreier(E.analyse_dreier(drei.k2, drei.seed))
    assert kind == "warning" and "Hysterese" in text
