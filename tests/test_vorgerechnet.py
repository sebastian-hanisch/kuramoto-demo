"""Die eingefrorenen Messreihen (kur_vorgerechnet.json, erzeugt von tools/vorrechnen.py): Aufbau, Laden und Übereinstimmung mit der Live-Rechnung an je einem Punkt."""

import json
from pathlib import Path

import pytest

import kur_algorithm as A
import kur_evaluation as E

ROOT = Path(__file__).resolve().parent.parent
DATEN = json.loads((ROOT / "kur_vorgerechnet.json").read_text(encoding="utf-8"))


def test_aufbau_und_parameter_der_vorgerechneten_reihen():
    assert DATEN["schnell"] is False
    e, d = DATEN["endlichkeit"], DATEN["dreier"]
    assert (e["k"], e["t"], e["dt"]) == (1.0, 200.0, 0.05) and [r["n"] for r in e["rows"]] == [250, 500, 1000, 2000, 4000, 8000, 16000]
    for r in e["rows"]:
        assert len(r["je_seed"]) == 5 and abs(sum(r["je_seed"]) / 5 - r["r"]) < 2e-5
    assert (d["n"], d["t_step"], d["anteil_mittel"]) == (2000, 100.0, 0.2)
    assert [(z["k2"], z["seed"]) for z in d["rows"]] == [(k2, s) for k2 in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0) for s in (1, 2)]


def test_lade_vorgerechnet_und_fehlende_datei():
    assert E.lade_vorgerechnet()["dreier"]["n"] == 2000
    assert E.lade_vorgerechnet(ROOT / "gibt_es_nicht.json") is None
    assert E.dreier_vorgerechnet(None, 3.0) is None
    assert E.dreier_vorgerechnet(DATEN, 3.5) is None
    z = E.dreier_vorgerechnet(DATEN, 3.0)
    assert len(z["zeilen"]) == 2 and len(z["hoch"]) == len(z["k1"]) == 73


def test_vorgerechnete_rampe_laesst_sich_an_den_ersten_fuenf_werten_reproduzieren():
    """Das Skript tools/vorrechnen.py ist deterministisch: die ersten fünf K₁-Werte (0 bis 0,2) der Rampe mit N = 2000, Schrittzeit 100, K₂ = 3, Zufalls-Seed 1
    geben dieselben Zahlen wie die Datei (die Rampe trägt den Zustand von Wert zu Wert, also genügt der Anfang)."""
    zeile = next(z for z in DATEN["dreier"]["rows"] if z["k2"] == 3.0 and z["seed"] == 1)
    ks = DATEN["dreier"]["k1"][:5]
    assert ks == [0.0, 0.05, 0.1, 0.15, 0.2]
    hoch, _ = A.rampe(A.lorentz_frequenzen(2000), ks, 3.0, A.start_phasen(2000, 1), 100.0)
    assert hoch == pytest.approx(zeile["hoch"][:5], abs=1e-4)
