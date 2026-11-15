"""Rechnet die schweren Messreihen vor und schreibt sie nach kur_vorgerechnet.json (die App liest nur diese Datei).

Aufruf (im Repo-Ordner, Python des Test- oder Laufzeit-venv): python tools/vorrechnen.py [--schnell]
Dauer ohne --schnell auf einem Büro-Rechner etwa 6 Minuten (die Rampen der Dreier-Kopplung dominieren). Das Ergebnis ist deterministisch: die Zufalls-Seeds stehen unten.

Inhalt:
* "endlichkeit": Lorentz, K = 1,0 (unter K_c = 2), N = 250 ... 16 000, 5 Zufalls-Seeds der Startphasen, Dauer 200, r = Mittel über die zweite Hälfte; dazu r·sqrt(N).
* "dreier": Dreier-Kopplung (Modell mit K2), Lorentz, N = 2000, Schrittzeit 100, Heun dt = 0,05; Rampe in K1 hinauf (aus zufälligen Startphasen) und hinunter, für K2 = 0 ... 4,
  K1-Gitter in Schritten von 0,05 von 0 bis 3 und von 0,25 darüber bis 6, zwei Zufalls-Seeds. Das ist die Feinmessung, die der Plan vor jeder Schwellenzahl im Text verlangte.
Beide Reihen sind in der App als „vorgerechnet“ gekennzeichnet."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import kur_algorithm as A  # noqa: E402

AUSGABE = ROOT / "kur_vorgerechnet.json"
SEEDS_ENDL = (1, 2, 3, 4, 5)
SEEDS_DREI = (1, 2)
K1_GITTER = [round(0.05 * i, 2) for i in range(0, 61)] + [round(3.0 + 0.25 * i, 2) for i in range(1, 13)]


def endlichkeit(schnell: bool) -> dict:
    ns = [250, 500, 1000, 2000, 4000, 8000, 16000]
    seeds = SEEDS_ENDL
    if schnell:
        ns, seeds = [250, 1000], (1, 2)
    rows = []
    for n in ns:
        om = A.lorentz_frequenzen(n)
        rs = [A.simuliere(om, 1.0, A.start_phasen(n, s), 200.0)["r_mittel"] for s in seeds]
        rows.append({"n": n, "r": round(float(np.mean(rs)), 5), "std": round(float(np.std(rs, ddof=1)), 5),
                     "r_sqrt_n": round(float(np.mean(rs)) * float(np.sqrt(n)), 4), "je_seed": [round(float(v), 5) for v in rs]})
        print(f"  N = {n}: r = {rows[-1]['r']} +- {rows[-1]['std']}, r sqrt(N) = {rows[-1]['r_sqrt_n']}", flush=True)
    return {"rows": rows, "k": 1.0, "t": 200.0, "dt": A.C.DT, "seeds": list(seeds)}


def dreier(schnell: bool) -> dict:
    k2s = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
    seeds = SEEDS_DREI
    gitter = K1_GITTER
    n, t_step = 2000, 100.0
    if schnell:
        k2s, seeds, gitter, n, t_step = [0.0, 3.0], (1,), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], 400, 30.0
    om = A.lorentz_frequenzen(n)
    rows = []
    for k2 in k2s:
        for seed in seeds:
            t0 = time.time()
            hoch, runter = A.rampe_hin_und_zurueck(om, gitter, k2, seed, t_step)
            rows.append({"k2": k2, "seed": seed, "hoch": [round(float(v), 4) for v in hoch], "runter": [round(float(v), 4) for v in runter]})
            print(f"  K2 = {k2}, Zufalls-Seed {seed}: {time.time() - t0:.1f} s", flush=True)
    return {"rows": rows, "k1": gitter, "n": n, "t_step": t_step, "dt": A.C.DT, "seeds": list(seeds), "anteil_mittel": A.C.RAMPE_MITTEL_ANTEIL}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schnell", action="store_true", help="kleine Fassung zum Ausprobieren (ändert die Zahlen; nur zum Testen des Skripts)")
    args = ap.parse_args()
    t0 = time.time()
    print("Endlichkeit ...", flush=True)
    endl = endlichkeit(args.schnell)
    print("Dreier-Kopplung ...", flush=True)
    dre = dreier(args.schnell)
    daten = {"schnell": args.schnell, "endlichkeit": endl, "dreier": dre, "dauer_s": round(time.time() - t0, 1)}
    ziel = AUSGABE if not args.schnell else ROOT / "kur_vorgerechnet_schnell.json"
    ziel.write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"geschrieben: {ziel.name} nach {daten['dauer_s']} s")


if __name__ == "__main__":
    main()
