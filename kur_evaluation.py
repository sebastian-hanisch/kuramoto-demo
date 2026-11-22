"""Kennzahlen und Verdikte der sechs Experimente. Jedes Verdikt ist eine reine Funktion (Art, Text); die App ruft st.<Art>(Text).

Zahlen im Text: deutsche Schreibweise (Komma, Minuszeichen „−“), siehe `de`."""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import kur_algorithm as A
import kur_constants as C

VORGERECHNET = Path(__file__).resolve().parent / "kur_vorgerechnet.json"
LAEUFE = 3            # Zahl der Zufalls-Seeds je Live-Messung (seed, seed + 1, seed + 2)


def de(x: float, nd: int = 2, plus: bool = False) -> str:
    """Zahl mit Dezimalkomma und echtem Minuszeichen; `plus`: Vorzeichen immer zeigen; nie „−0,00“."""
    s = f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"
    if float(s.replace("+", "").replace("-", "")) == 0.0:
        s = s.lstrip("+-")
        s = ("+" + s) if plus else s
    return s.replace(".", ",").replace("-", "−")


@dataclass(frozen=True)
class Settings:
    k: float = C.DEFAULT_K
    verteilung: str = C.DEFAULT_VERTEILUNG
    dw: float = C.DEFAULT_DW
    n: int = C.DEFAULT_N
    t_step: int = C.DEFAULT_T_STEP
    n_endl: int = C.DEFAULT_N_ENDL
    r0: float = C.DEFAULT_R0
    k2: float = C.DEFAULT_K2
    seed: int = C.DEFAULT_SEED


def _duenn(a, jede: int):
    return tuple(np.asarray(a)[::jede].tolist())


# ---------------------------------------------------------------------------------------------------------------------------------------
# Experiment 1: zwei Oszillatoren
# ---------------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Zwei:
    dw: float
    k: float
    verriegelt: bool
    phi_stern: float          # nan, wenn wandernd
    r_stern: float            # nan, wenn wandernd
    periode_formel: float     # nan, wenn verriegelt
    periode_gemessen: float
    t: tuple
    phi: tuple
    r: tuple


def analyse_zwei(dw: float, k: float) -> Zwei:
    z = A.zwei_oszillatoren(dw, k)
    ver = A.verriegelt(dw, k)
    return Zwei(dw, k, ver, A.phi_stern(dw, k) if ver else float("nan"), A.r_verriegelt(dw, k) if ver else float("nan"),
                float("nan") if ver else A.periode_wandernd(dw, k), z["periode"], tuple(z["t"].tolist()), tuple(z["phi"].tolist()), tuple(z["r"].tolist()))


def verdict_zwei(z: Zwei) -> tuple[str, str]:
    """Verdikt Experiment 1: phase-locked genau für |Δω| ≤ K (dann φ* und r = cos(φ*/2)), sonst driftend mit der Periode 2π/√(Δω² − K²)."""
    if z.verriegelt:
        return "success", (f"|Δω| = {de(abs(z.dw), 2)} ≤ K = {de(z.k, 2)}: phase-locked bei φ* = {de(z.phi_stern, 4)} rad ({de(z.phi_stern / math.pi, 3)}·π), "
                           f"r = cos(φ*/2) = {de(z.r_stern, 3)}.")
    gem = f" (Integration: {de(z.periode_gemessen, 3)})" if math.isfinite(z.periode_gemessen) else ""
    return "warning", (f"|Δω| = {de(abs(z.dw), 2)} > K = {de(z.k, 2)}: driftend, nicht phase-locked; Periode von φ = 2π/√(Δω² − K²) = {de(z.periode_formel, 3)}{gem}, "
                       "r schwankt zwischen 0 und 1.")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Experiment 2: Gleichtakt
# ---------------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gleichtakt:
    n: int
    k: float
    verteilung: str
    seed: int
    r_mittel: float           # Mittel über LAEUFE Läufe
    r_je_lauf: tuple
    theorie: float
    kc: float
    t: tuple                  # r(t) des ersten Laufs (ausgedünnt)
    r_t: tuple
    theta_end: tuple          # Endphasen des ersten Laufs (Bogenmaß, 0..2π)
    omega: tuple              # zugehörige Eigenfrequenzen (nur für die Färbung)
    rechenzeit: float


def analyse_gleichtakt(n: int, k: float, verteilung: str, seed: int) -> Gleichtakt:
    t0 = time.perf_counter()
    om = A.frequenzen(n, verteilung)
    laeufe = [A.simuliere(om, k, A.start_phasen(n, seed + i), C.T_SIM) for i in range(LAEUFE)]
    zeit = time.perf_counter() - t0
    erster = laeufe[0]
    jede = max(1, len(erster["t"]) // 400)
    return Gleichtakt(n, k, verteilung, seed, float(np.mean([r["r_mittel"] for r in laeufe])), tuple(float(r["r_mittel"]) for r in laeufe),
                      A.theorie(k, verteilung), A.kc(verteilung), _duenn(erster["t"], jede), _duenn(erster["r"], jede),
                      tuple((erster["theta"] % (2 * math.pi)).tolist()), tuple(om.tolist()), zeit)


def verdict_gleichtakt(g: Gleichtakt) -> tuple[str, str]:
    """Verdikt Experiment 2: oberhalb von K_c r gegen die Theorie mit Abweichung in Prozent (bis 2 % gilt als Übereinstimmung, darüber „größer als erwartet“); darunter r·√N."""
    mitt = f"Mittel über {LAEUFE} Zufalls-Seeds, N = {g.n}"
    if g.k <= g.kc:
        return "info", (f"K = {de(g.k, 2)} ≤ K_c = {de(g.kc, 3)}: kein Gleichtakt in der Theorie (r = 0); gemessen r = {de(g.r_mittel, 3)}, r·√N = {de(g.r_mittel * math.sqrt(g.n), 2)} "
                        f"({mitt}). Unter K_c ist r kein Nullwert, sondern von der Ordnung 1/√N.")
    abw = 100.0 * abs(g.r_mittel - g.theorie) / g.theorie
    text = f"r = {de(g.r_mittel, 3)} gegen Theorie {de(g.theorie, 3)} (Abweichung {de(abw, 1)} %; {mitt}; {g.verteilung}, K_c = {de(g.kc, 3)})."
    if abw > ABWEICHUNG_GRENZE:
        return "warning", text + f" Die Abweichung ist größer als {de(ABWEICHUNG_GRENZE, 0)} %."
    return "success", text


ABWEICHUNG_GRENZE = 2.0     # Prozent: darüber meldet Experiment 2 „größer als erwartet“ (Zufalls-Seeds 1 bis 3: höchstens 1,2 % bei N = 100; bei anderen Zufalls-Seeds im Mittel des Betrags 2,8 %, bis 7,3 %, siehe B2 der README; bei kleinem N kann die Warnung also zu Recht erscheinen)


# ---------------------------------------------------------------------------------------------------------------------------------------
# Experiment 3: Schwelle (Rampe)
# ---------------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Schwelle:
    verteilung: str
    t_step: int
    n: int
    ks: tuple
    r: tuple
    theorie: tuple
    kc: float
    erster_k: float           # erster K-Wert mit r > R_SCHWELLE (nan: keiner)
    rechenzeit: float


def analyse_schwelle(verteilung: str, t_step: int, seed: int) -> Schwelle:
    t0 = time.perf_counter()
    om = A.frequenzen(C.RAMPE_N, verteilung)
    r, _ = A.rampe(om, C.RAMPE_K, 0.0, A.start_phasen(C.RAMPE_N, seed), float(t_step))
    zeit = time.perf_counter() - t0
    erster = next((k for k, v in zip(C.RAMPE_K, r) if v > C.R_SCHWELLE), float("nan"))
    return Schwelle(verteilung, int(t_step), C.RAMPE_N, tuple(C.RAMPE_K), tuple(float(v) for v in r), tuple(A.theorie(k, verteilung) for k in C.RAMPE_K),
                    A.kc(verteilung), float(erster), zeit)


def verdict_schwelle(s: Schwelle) -> tuple[str, str]:
    """Verdikt Experiment 3: erster K-Wert mit r > 0,1 auf dem Gitter (nie „genau“: Gitterweite und Schrittzeit stehen dabei) gegen K_c."""
    gitter = f"Gitter 0,25, Schrittzeit {s.t_step}, N = {s.n}, {s.verteilung}"
    if not math.isfinite(s.erster_k):
        return "warning", f"Kein K-Wert bis {de(s.ks[-1], 2)} mit r > {de(C.R_SCHWELLE, 1)} ({gitter}); K_c = {de(s.kc, 3)}."
    return "info", f"Erster K-Wert mit r > {de(C.R_SCHWELLE, 1)}: {de(s.erster_k, 2)} ({gitter}); K_c = {de(s.kc, 3)} aus der Theorie."


# ---------------------------------------------------------------------------------------------------------------------------------------
# Experiment 4: Endlichkeit
# ---------------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Endlichkeit:
    n: int
    r_mittel: float
    r_je_lauf: tuple
    r_sqrt_n: float
    rechenzeit: float


def analyse_endlichkeit(n: int, seed: int) -> Endlichkeit:
    t0 = time.perf_counter()
    om = A.lorentz_frequenzen(n)
    rs = [A.simuliere(om, C.K_ENDL, A.start_phasen(n, seed + i), C.T_SIM_ENDL)["r_mittel"] for i in range(LAEUFE)]
    zeit = time.perf_counter() - t0
    m = float(np.mean(rs))
    return Endlichkeit(int(n), m, tuple(float(v) for v in rs), m * math.sqrt(n), zeit)


def verdict_endlichkeit(e: Endlichkeit) -> tuple[str, str]:
    """Verdikt Experiment 4: r·√N bei dem gewählten N; unter K_c ist r kein Nullwert, sondern von der Ordnung 1/√N (K = 1 < K_c = 2)."""
    return "info", (f"K = {de(C.K_ENDL, 1)} < K_c = 2: r = {de(e.r_mittel, 4)}, r·√N = {de(e.r_sqrt_n, 2)} bei N = {e.n} (Mittel über {LAEUFE} Zufalls-Seeds). "
                    "Unter K_c ist r kein Nullwert, sondern von der Ordnung 1/√N.")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Experiment 5: Zeitverlauf
# ---------------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Zeitverlauf:
    k: float
    r0: float
    t: tuple
    r_theorie: tuple
    r_klein: tuple            # N = 4000
    r_gross: tuple            # N = 40 000
    rechenzeit: float


def analyse_zeitverlauf(k: float, r0: float, seed: int) -> Zeitverlauf:
    t0 = time.perf_counter()
    a = A.oa_lauf(4000, k, r0, seed)
    b = A.oa_lauf(C.N_OA_GROSS, k, r0, seed)
    zeit = time.perf_counter() - t0
    return Zeitverlauf(k, r0, tuple(a["t"].tolist()), tuple(a["r_theorie"].tolist()), tuple(a["r"].tolist()), tuple(b["r"].tolist()), zeit)


def verdict_zeitverlauf(z: Zeitverlauf) -> tuple[str, str]:
    """Verdikt Experiment 5: r bei t = 2 gegen die geschlossene Lösung, für N = 4000 und N = 40 000 (Faktor = Simulation / Theorie). Der Faktor streut mit dem Zufalls-Seed:
    die Spannen aus 20 bzw. 5 Zufalls-Seeds stehen nur beim Standardfall K = 3, r₀ = 0,05 dabei (dort gemessen, README)."""
    i = 1                                                                # t = 2
    th = z.r_theorie[i]
    f_klein, f_gross = z.r_klein[i] / th, z.r_gross[i] / th
    kopf = (f"K = {de(z.k, 2)}, Start r₀ = {de(z.r0, 2)}: bei t = {de(z.t[i], 0)} ist r = {de(z.r_klein[i], 3)} (N = 4000, Faktor {de(f_klein, 2)}) "
            f"und {de(z.r_gross[i], 3)} (N = {C.N_OA_GROSS}, Faktor {de(f_gross, 2)}) gegen {de(th, 3)} aus der geschlossenen Lösung (ein Zufalls-Seed).")
    if abs(z.k - 3.0) < 1e-9 and abs(z.r0 - 0.05) < 1e-9:
        return "info", kopf + " Der Faktor bei t = 2 streut mit dem Zufalls-Seed: über 20 Zufalls-Seeds von 0,60 bis 1,65 bei N = 4000, über 5 von 0,89 bis 1,16 bei N = 40 000."
    return "info", kopf + " Der Faktor streut mit dem Zufalls-Seed (README: Messung bei K = 3, r₀ = 0,05); andere Zufalls-Seeds in der Seitenleiste ausprobieren."


# ---------------------------------------------------------------------------------------------------------------------------------------
# Experiment 6: Dreier-Kopplung
# ---------------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Dreier:
    k2: float
    ks: tuple
    hoch: tuple
    runter: tuple
    sprung_hinauf: float      # erster K1-Wert mit r > 0,2 beim Hinaufdrehen (nan: keiner)
    bleibt_bis: float         # kleinster K1, bis zu dem r beim Rückweg über 0,2 bleibt (nan: keiner)
    n: int
    rechenzeit: float


R_SPRUNG = 0.2


def sprung_und_rueckweg(ks, hoch, runter) -> tuple[float, float]:
    """(erster K1 mit r > 0,2 hinauf, kleinster K1, ab dem r hinunter bis ganz oben durchgehend über 0,2 liegt)."""
    sprung = next((k for k, v in zip(ks, hoch) if v > R_SPRUNG), float("nan"))
    bleibt = float("nan")
    for k, v in list(zip(ks, runter))[::-1]:
        if v > R_SPRUNG:
            bleibt = k
        else:
            break
    return float(sprung), float(bleibt)


def analyse_dreier(k2: float, seed: int) -> Dreier:
    t0 = time.perf_counter()
    om = A.lorentz_frequenzen(C.RAMPE_N)
    hoch, runter = A.rampe_hin_und_zurueck(om, C.RAMPE_K1, k2, seed, float(C.RAMPE_T_STEP_DREI))
    zeit = time.perf_counter() - t0
    sp, bl = sprung_und_rueckweg(C.RAMPE_K1, hoch, runter)
    return Dreier(k2, tuple(C.RAMPE_K1), tuple(float(v) for v in hoch), tuple(float(v) for v in runter), sp, bl, C.RAMPE_N, zeit)


def verdict_dreier(d: Dreier) -> tuple[str, str]:
    """Verdikt Experiment 6 (eigenes Modell): Sprung beim Hinaufdrehen und Rückweg; Hysterese, wenn der Rückweg unter dem Sprung bleibt (Gitter 0,25 in K₁)."""
    modell = "Eigene Modellwahl nach Art der Dreier-Kopplung, keine gelesene Quelle."
    gitter = f"Gitter 0,25 in K₁, Schrittzeit {C.RAMPE_T_STEP_DREI}, N = {d.n}"
    if not math.isfinite(d.sprung_hinauf):
        if math.isfinite(d.bleibt_bis):
            return "warning", (f"K₂ = {de(d.k2, 2)}: hinauf kein Gleichtakt bis K₁ = {de(d.ks[-1], 2)}, aber beim Rückweg bleibt r bis K₁ = {de(d.bleibt_bis, 2)} über "
                               f"{de(R_SPRUNG, 1)} ({gitter}). {modell}")
        return "info", f"K₂ = {de(d.k2, 2)}: weder hinauf noch hinunter ein Gleichtakt (r über {de(R_SPRUNG, 1)}) bis K₁ = {de(d.ks[-1], 2)} ({gitter}). {modell}"
    if math.isfinite(d.bleibt_bis) and d.bleibt_bis < d.sprung_hinauf:
        return "warning", (f"K₂ = {de(d.k2, 2)}: hinauf springt r über {de(R_SPRUNG, 1)} bei K₁ = {de(d.sprung_hinauf, 2)}, der Rückweg bleibt bis K₁ = {de(d.bleibt_bis, 2)} darüber: "
                           f"Hysterese ({gitter}). {modell}")
    return "success", (f"K₂ = {de(d.k2, 2)}: hinauf über {de(R_SPRUNG, 1)} ab K₁ = {de(d.sprung_hinauf, 2)}, der Rückweg endet bei K₁ = {de(d.bleibt_bis, 2)}: keine Hysterese "
                       f"bei dieser Auflösung ({gitter}). {modell}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Vorgerechnete Reihen
# ---------------------------------------------------------------------------------------------------------------------------------------


def lade_vorgerechnet(pfad: Path = VORGERECHNET) -> dict | None:
    """Die eingefrorenen Messreihen (tools/vorrechnen.py); None, wenn die Datei fehlt."""
    try:
        return json.loads(pfad.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def dreier_vorgerechnet(daten: dict | None, k2: float):
    """Die vorgerechneten Rampen zu K₂ (Mittel über die Zufalls-Seeds) oder None, wenn K₂ nicht im Gitter steht."""
    if daten is None:
        return None
    zeilen = [z for z in daten["dreier"]["rows"] if abs(z["k2"] - k2) < 1e-9]
    if not zeilen:
        return None
    hoch = np.mean([z["hoch"] for z in zeilen], axis=0)
    runter = np.mean([z["runter"] for z in zeilen], axis=0)
    return {"k1": daten["dreier"]["k1"], "hoch": hoch.tolist(), "runter": runter.tolist(), "zeilen": zeilen}
