"""Kern: Kuramoto-Modell (alle mit allen), Selbstkonsistenz, Ott-Antonsen-Lösung, zwei Oszillatoren, Dreier-Kopplung (numpy, scipy).

Modell:  theta_i' = omega_i + K1 R sin(psi - theta_i) + K2 R^2 sin(2 (psi - theta_i)),   R e^{i psi} = z = (1/N) sum_j e^{i theta_j}.

* K2 = 0 ist das gewöhnliche Kuramoto-Modell mit Kopplung K1/N je Paar (Konvention: K/N, nicht K).
* Der K2-Term ist die Mittelfeld-Form von (K2/N^2) sum_{j,k} sin(theta_j + theta_k - 2 theta_i); das ist eine **eigene Modellwahl nach Art der Dreier-Kopplung**
  (`tests/test_oracle_kuramoto.py` prüft die Mittelfeld-Form gegen die Doppelsumme; Skardal und Arenas, arXiv:1909.08057, verwenden sin(2 theta_j - theta_k - theta_i)).
* Eigenfrequenzen sind deterministische Quantile (Lorentz mit Breite 1, Gauß mit Standardabweichung 1); der Zufall steckt nur in den Startphasen (SplitMix64).
* Heun-Verfahren; die Geschwindigkeit nutzt Y cos(theta) - X sin(theta) mit z = X + i Y statt Im(z e^{-i theta}), und für K2 die Doppelwinkel-Formeln, damit je Stufe nur ein Sinus
  und ein Kosinus berechnet werden müssen."""

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ndtri

import kur_constants as C
from kur_rng import SplitMix64

# ---------------------------------------------------------------------------------------------------------------------------------------
# Eigenfrequenzen und Startphasen
# ---------------------------------------------------------------------------------------------------------------------------------------


def lorentz_frequenzen(n: int, clip: float = C.OMEGA_CLIP) -> np.ndarray:
    """n Quantile der Lorentz-Verteilung (Breite 1): omega_i = tan(pi ((i + 1/2)/n - 1/2)), die äußersten auf ±clip begrenzt."""
    return np.clip(np.tan(math.pi * ((np.arange(n) + 0.5) / n - 0.5)), -clip, clip)


def gauss_frequenzen(n: int) -> np.ndarray:
    """n Quantile der Normalverteilung mit Standardabweichung 1 (scipy.special.ndtri)."""
    return ndtri((np.arange(n) + 0.5) / n)


def frequenzen(n: int, verteilung: str) -> np.ndarray:
    if verteilung == "Lorentz":
        return lorentz_frequenzen(n)
    if verteilung == "Gauß":
        return gauss_frequenzen(n)
    raise ValueError(f"unbekannte Verteilung: {verteilung}")


def kc(verteilung: str) -> float:
    """Kopplungsschwelle K_c = 2 / (pi g(0)): Lorentz (Breite 1) 2, Gauß (Standardabweichung 1) 2 sqrt(2/pi) = 1,5958."""
    if verteilung == "Lorentz":
        return 2.0 / (math.pi * (1.0 / math.pi))
    if verteilung == "Gauß":
        return 2.0 / (math.pi * (1.0 / math.sqrt(2.0 * math.pi)))
    raise ValueError(f"unbekannte Verteilung: {verteilung}")


def start_phasen(n: int, seed: int) -> np.ndarray:
    """n gleichverteilte Startphasen in [0, 2 pi) (SplitMix64)."""
    rng = SplitMix64(int(seed))
    return np.array([2.0 * math.pi * rng.random() for _ in range(n)])


# ---------------------------------------------------------------------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------------------------------------------------------------------


def _geschwindigkeit(th, om, k1, k2):
    """theta' und der Mittelwert z = X + i Y der aktuellen Phasen."""
    c, s = np.cos(th), np.sin(th)
    x, y = float(c.mean()), float(s.mean())
    v = om + k1 * (y * c - x * s)
    if k2 != 0.0:
        c2, s2 = c * c - s * s, 2.0 * c * s
        v = v + k2 * (2.0 * x * y * c2 - (x * x - y * y) * s2)
    return v, x, y


def heun_schritt(th: np.ndarray, om: np.ndarray, k1: float, k2: float, dt: float):
    """Ein Heun-Schritt; zweiter Rückgabewert ist R zu Beginn des Schritts."""
    v1, x, y = _geschwindigkeit(th, om, k1, k2)
    v2, _, _ = _geschwindigkeit(th + dt * v1, om, k1, k2)
    return th + 0.5 * dt * (v1 + v2), math.hypot(x, y)


def ordnung(th: np.ndarray) -> float:
    """Ordnungsparameter r = |(1/N) sum e^{i theta}|."""
    return float(abs(np.exp(1j * th).mean()))


def simuliere(om: np.ndarray, k1: float, th0: np.ndarray, t_end: float, dt: float = C.DT, k2: float = 0.0, mittel_ab: float = 0.5) -> dict:
    """Lauf der Dauer `t_end`; r(t) zu Beginn jedes Schritts, `r_mittel` ist das Mittel über den Teil des Laufs ab `mittel_ab` (Anteil der Dauer).

    Rückgabe: {"t": Zeiten, "r": r(t), "r_mittel": Mittel, "theta": Endphasen}."""
    n_steps = max(1, int(round(t_end / dt)))
    th = np.array(th0, dtype=float)
    r = np.empty(n_steps)
    for k in range(n_steps):
        th, r[k] = heun_schritt(th, om, k1, k2, dt)
    start = min(n_steps - 1, int(mittel_ab * n_steps))
    return {"t": np.arange(n_steps) * dt, "r": r, "r_mittel": float(r[start:].mean()), "theta": th}


def rampe(om: np.ndarray, ks, k2: float, th0: np.ndarray, t_step: float, dt: float = C.DT, anteil: float = C.RAMPE_MITTEL_ANTEIL):
    """K1 schrittweise durch `ks` (jeweils `t_step` Zeiteinheiten halten, Zustand wird mitgenommen); r am Ende jedes Schritts = Mittel über das letzte `anteil` der Schrittzeit.

    Rückgabe: (Liste der r, Endphasen)."""
    th = np.array(th0, dtype=float)
    n_steps = max(1, int(round(t_step / dt)))
    n_mittel = max(1, int(round(anteil * n_steps)))
    out = []
    for k1 in ks:
        acc = 0.0
        for k in range(n_steps):
            th, r = heun_schritt(th, om, float(k1), k2, dt)
            if k >= n_steps - n_mittel:
                acc += r
        out.append(acc / n_mittel)
    return out, th


def rampe_hin_und_zurueck(om: np.ndarray, ks, k2: float, seed: int, t_step: float, dt: float = C.DT):
    """Rampe hinauf (aus zufälligen Startphasen bei der kleinsten Kopplung) und danach hinunter (aus dem Zustand am oberen Ende)."""
    th0 = start_phasen(len(om), seed)
    hoch, th = rampe(om, ks, k2, th0, t_step, dt)
    runter, _ = rampe(om, list(ks)[::-1], k2, th, t_step, dt)
    return hoch, runter[::-1]


# ---------------------------------------------------------------------------------------------------------------------------------------
# Theorie
# ---------------------------------------------------------------------------------------------------------------------------------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)


def theorie_lorentz(k: float) -> float:
    """Lorentz (Breite 1): r = sqrt(1 - 2/K) für K > 2, sonst 0."""
    return math.sqrt(1.0 - 2.0 / k) if k > 2.0 else 0.0


def selbstkonsistenz(k: float, g) -> float:
    """r aus r = K r ∫_{-π/2}^{π/2} cos²t g(K r sin t) dt (positive Lösung; 0, wenn es keine gibt), Gauß-Legendre mit 96 Stützstellen und Bisektion.

    `g` ist die Dichte der Eigenfrequenzen (vektorisierbar). Eine andere Quadratur (scipy.integrate.quad) steht im Orakel-Test."""
    t = 0.5 * math.pi * _GL_X
    w = 0.5 * math.pi * _GL_W
    c2 = np.cos(t) ** 2
    st = np.sin(t)

    def f(r):
        return k * float(np.sum(w * c2 * g(k * r * st))) - 1.0

    if f(1e-9) <= 0.0:
        return 0.0
    return brentq(f, 1e-9, 1.0 - 1e-12, xtol=1e-14)


def dichte_gauss(w):
    return np.exp(-0.5 * np.asarray(w) ** 2) / math.sqrt(2.0 * math.pi)


def dichte_lorentz(w):
    return (1.0 / math.pi) / (np.asarray(w) ** 2 + 1.0)


def theorie(k: float, verteilung: str) -> float:
    """Theorie für unendlich viele Oszillatoren: Lorentz geschlossen, Gauß über die Selbstkonsistenz."""
    if verteilung == "Lorentz":
        return theorie_lorentz(k)
    if verteilung == "Gauß":
        return selbstkonsistenz(k, dichte_gauss)
    raise ValueError(f"unbekannte Verteilung: {verteilung}")


def oa_start(n: int, r0: float, seed: int) -> np.ndarray:
    """Startphasen auf der Ott-Antonsen-Mannigfaltigkeit (Poisson-Kern) mit Ordnungsparameter r0, zufällig den Eigenfrequenzen zugeordnet.

    theta = 2 arctan(c tan((u - pi)/2)), c = (1 - r0)/(1 + r0), u gleichverteilt (Quantile); der Schwerpunkt liegt bei 0."""
    u = 2.0 * math.pi * (np.arange(n) + 0.5) / n
    c = (1.0 - r0) / (1.0 + r0)
    th = 2.0 * np.arctan(c * np.tan((u - math.pi) / 2.0))
    idx = list(range(n))
    SplitMix64(int(seed)).shuffle(idx)
    return th[idx]


def oa_loesung(k: float, r0: float, t, gamma: float = C.GAMMA) -> np.ndarray:
    """Geschlossene Lösung der Ott-Antonsen-Gleichung r' = (K/2 - gamma) r - (K/2) r^3 (Lorentz-Breite gamma): s = r², s* = 1 - 2 gamma/K, a = K/2 - gamma,
    s(t) = s* / (1 + (s*/s0 - 1) e^{-2 a t}); bei a = 0 (K = 2 gamma): s = s0 / (1 + K s0 t)."""
    t = np.asarray(t, dtype=float)
    s0 = r0 * r0
    a = 0.5 * k - gamma
    if abs(a) < 1e-12:
        return np.sqrt(s0 / (1.0 + k * s0 * t))
    s_stern = 1.0 - 2.0 * gamma / k
    return np.sqrt(s_stern / (1.0 + (s_stern / s0 - 1.0) * np.exp(-2.0 * a * t)))


def oa_lauf(n: int, k: float, r0: float, seed: int, t_end: float = C.T_OA, dt: float = C.DT_OA, stuetz: float = 2.0) -> dict:
    """Simulation (Lorentz, N Quantile) ab der Ott-Antonsen-Mannigfaltigkeit; r bei t = 0, `stuetz`, 2 `stuetz`, ... und die geschlossene Lösung dazu."""
    om = lorentz_frequenzen(n)
    th = oa_start(n, r0, seed)
    per = max(1, int(round(stuetz / dt)))
    n_steps = int(round(t_end / dt))
    ts, rs = [], []
    for k_ in range(n_steps + 1):
        if k_ % per == 0:
            ts.append(k_ * dt)
            rs.append(ordnung(th))
        th, _ = heun_schritt(th, om, k, 0.0, dt)
    ts = np.array(ts)
    return {"t": ts, "r": np.array(rs), "r_theorie": oa_loesung(k, r0, ts)}


# ---------------------------------------------------------------------------------------------------------------------------------------
# Zwei Oszillatoren
# ---------------------------------------------------------------------------------------------------------------------------------------


def verriegelt(dw: float, k: float) -> bool:
    """Zwei Oszillatoren theta_i' = omega_i + (K/2) sin(theta_j - theta_i): mit phi = theta_1 - theta_2 ist phi' = d_omega - K sin(phi); Fixpunkt genau für |d_omega| <= K."""
    return abs(dw) <= k


def phi_stern(dw: float, k: float) -> float:
    """Verriegelter Winkel phi* = arcsin(d_omega / K) (nur für |d_omega| <= K)."""
    return math.asin(dw / k)


def r_verriegelt(dw: float, k: float) -> float:
    """Ordnungsparameter der zwei verriegelten Oszillatoren: r = |cos(phi*/2)| = cos(phi*/2)."""
    return math.cos(phi_stern(dw, k) / 2.0)


def periode_wandernd(dw: float, k: float) -> float:
    """Periode des wandernden Winkels (|d_omega| > K): 2 pi / sqrt(d_omega^2 - K^2)."""
    return 2.0 * math.pi / math.sqrt(dw * dw - k * k)


def zwei_oszillatoren(dw: float, k: float, phi0: float = C.PHI0, t_end: float = C.ZWEI_OSZ_T, n_punkte: int = 800) -> dict:
    """phi(t) aus phi' = d_omega - K sin(phi) (scipy.integrate.solve_ivp, DOP853, rtol 1e-10) und r(t) = |cos(phi/2)|.

    `periode` (nur wandernd, sonst nan): mittlerer Abstand der Durchgänge von phi durch Vielfache von 2 pi."""
    t = np.linspace(0.0, t_end, n_punkte)
    sol = solve_ivp(lambda _t, p: [dw - k * math.sin(p[0])], (0.0, t_end), [phi0], method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
    phi = sol.sol(t)[0]
    periode = float("nan")
    if abs(dw) > k:
        fein = np.linspace(0.0, t_end, 40001)
        ph = sol.sol(fein)[0]
        idx = np.where(np.diff(np.floor(ph / (2.0 * math.pi))) != 0)[0]
        if len(idx) > 2:
            periode = float(np.mean(np.diff(fein[idx])))
    return {"t": t, "phi": phi, "r": np.abs(np.cos(phi / 2.0)), "periode": periode}
