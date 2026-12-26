"""Kuramoto – wann laufen viele Oszillatoren im Takt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Gekoppelte Oszillatoren (alle mit allen): zwei Oszillatoren von Hand, der Ordnungsparameter r gegen die Theorie (Lorentz, Gauß), die Schwelle K_c,
der Finite-Size-Effekt (endliches N), der Zeitverlauf gegen die geschlossene Lösung und als Tab eine Dreier-Kopplung mit Hysterese. Aufbau nach DEMO-PLAYBOOK §2.

Lauffähig mit: streamlit run app.py
"""

import math

import streamlit as st

import kur_constants as C
import kur_evaluation as E
from kur_layout import dunkles_design, kopf_css
from kur_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from kur_visualization import (
    build_dreier,
    build_endlichkeit,
    build_gleichtakt_zeit,
    build_kreis,
    build_schwelle,
    build_zeitverlauf,
    build_zwei_phi,
    build_zwei_r,
)

st.set_page_config(page_title="Kuramoto – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _zwei(dw, k):
    return E.analyse_zwei(dw, k)


@st.cache_data(show_spinner=False)
def _gleichtakt(n, k, verteilung, seed):
    return E.analyse_gleichtakt(n, k, verteilung, seed)


@st.cache_data(show_spinner=False)
def _schwelle(verteilung, t_step, seed):
    return E.analyse_schwelle(verteilung, t_step, seed)


@st.cache_data(show_spinner=False)
def _endlichkeit(n, seed):
    return E.analyse_endlichkeit(n, seed)


@st.cache_data(show_spinner=False)
def _zeitverlauf(k, r0, seed):
    return E.analyse_zeitverlauf(k, r0, seed)


@st.cache_data(show_spinner=False)
def _dreier(k2, seed):
    return E.analyse_dreier(k2, seed)


@st.cache_data(show_spinner=False)
def _vorgerechnet():
    return E.lade_vorgerechnet()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kur_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌀 Kuramoto – wann laufen viele Oszillatoren im Takt")
st.markdown(
    """
Viele Oszillatoren mit **verschiedenen Eigenfrequenzen**, die jeder mit jedem gleich stark gekoppelt sind, laufen erst ab einer **Kopplungsschwelle $K_c$** im Gleichtakt:
$K_c = 2/(\\pi g(0))$ mit der Dichte $g$ der Eigenfrequenzen, bei der Lorentz-Verteilung der Breite 1 gleich 2 und mit $r = \\sqrt{1 - 2/K}$ darüber, bei der Gauß-Verteilung
(Standardabweichung 1) gleich 1,596. Gemessen wird der **Ordnungsparameter** $r$ (0: Phasen gleichmäßig verteilt, 1: alle gleich). Bei $K$ nicht zu nahe an $K_c$ (gemessen: Lorentz ab $K = 2{,}1$, Gauß ab $K = 1{,}7$) stimmen die Simulationen
mit den Formeln für große $N$ überein; unter $K_c$ ist $r$ kein Nullwert, sondern von der Ordnung $1/\\sqrt{N}$. Der Tab am Ende zeigt in einem eigenen Modell
(Dreier-Kopplung) einen Sprung beim Hinaufdrehen und eine Hysterese beim Rückweg. Alles gilt in diesem Modell: alle mit allen, Kopplung $K/N$, $N$ Quantile der Verteilung.

Weiter unten: sechs Abschnitte **🔬 Experiment** (zwei Oszillatoren, Gleichtakt, Schwelle, Finite-Size-Effekt, Zeitverlauf, Dreier-Kopplung), **🚧 Wo die Annahmen enden** und der Expander
**📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/synchronisation-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich viele Metronome vor, jedes mit einem eigenen, leicht abweichenden Tempo. Man koppelt sie so, dass jedes sich ein wenig zum gemeinsamen Takt aller anderen hinziehen lässt. Ist die Kopplung schwach, ticken die Metronome weiter durcheinander. Erst ab einer **Kopplungsschwelle** fangen einige an, im Takt zu laufen, und weil jedes Metronom, das mitmacht, den Zug auf die übrigen verstärkt, wächst der Gleichlauf weiter an. Die Demo rechnet statt Metronomen allgemeine Schwinger (Oszillatoren) und misst den Gleichlauf mit dem **Ordnungsparameter** r, einer Zahl von null (alle durcheinander) bis eins (alle im Gleichschritt). Sie vergleicht ihn mit einer Formel. Es ist ein stark vereinfachtes Modell: Die Tempi sind gewählt, nicht gemessen, und jeder ist mit jedem gekoppelt. Über echte Systeme sagt die Demo nichts.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/synchronisation-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Synchronisation", expanded=True):
    st.markdown(
        """
1. **Jeder Oszillator hat eine Phase $\\theta_i$ und seine eigene Frequenz $\\omega_i$.** Ohne Kopplung läuft jeder für sich, die Phasen sind gleichmäßig verteilt, $r \\approx 0$.
2. **Die Kopplung zieht jeden zum Mittelwert aller Phasen:** $\\dot\\theta_i = \\omega_i + K\\,r\\,\\sin(\\psi - \\theta_i)$ mit $r e^{i\\psi} = \\frac1N\\sum_j e^{i\\theta_j}$. Je größer $r$, desto stärker der Zug: eine Rückkopplung.
3. **Zwei Oszillatoren** sind genau dann phase-locked, wenn $|\\Delta\\omega| \\le K$ ist (Experiment 1). Bei vielen Oszillatoren sind erst die mit kleinem $|\\omega_i|$ phase-locked, ab $K_c$ ist der Gleichtakt stabil.
4. **Die Schwelle** folgt aus der Dichte bei null: $K_c = 2/(\\pi g(0))$; darüber löst die Selbstkonsistenz $r = K r \\int \\cos^2\\theta\\, g(K r \\sin\\theta)\\,d\\theta$ den Wert von $r$.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Kopplung und Eigenfrequenzen**")
    k = st.slider("Kopplung K", *bounds("k_slider"), step=C.K_STEP, key="k_slider", format="%.2f",
                  help="Gilt für die Experimente 1, 2 und 5; die Schwelle K_c ist 2 (Lorentz) bzw. 1,596 (Gauß).")
    verteilung = st.radio("Verteilung der Eigenfrequenzen", C.VERTEILUNGEN, key="verteilung_radio", horizontal=True,
                          help="Lorentz: Breite 1. Gauß: Standardabweichung 1. Gilt für die Experimente 2 und 3 (Experiment 5 ist immer Lorentz, Experiment 6 ebenfalls).")
    st.markdown("**Zufall**")
    seed = st.number_input("Zufalls-Seed der Startphasen", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)

k = float(k)
seed = int(seed)

vorausberechnet = _vorgerechnet()

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
n_haupt = int(st.session_state.get("n_slider", C.DEFAULT_N))
with st.spinner("Rechnet die Simulation …"):
    g = _gleichtakt(n_haupt, k, verteilung, seed)
m1, m2, m3 = st.columns(3)
m1.metric("Ordnungsparameter r (Simulation)", E.de(g.r_mittel, 3), delta=f"Mittel über {E.LAEUFE} Zufalls-Seeds, N = {g.n}", delta_color="off")
m2.metric("Theorie (N → ∞)", E.de(g.theorie, 3), delta=f"{verteilung}, K_c = {E.de(g.kc, 3)}", delta_color="off")
m3.metric("Abstand zur Schwelle K − K_c", E.de(k - g.kc, 2, plus=True), delta="über K_c: Gleichtakt" if k > g.kc else "unter K_c: kein Gleichtakt", delta_color="off")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(build_kreis(g), width="stretch", key="main_kreis")
with c2:
    st.plotly_chart(build_gleichtakt_zeit(g), width="stretch", key="main_chart")
st.caption("Links die Phasen am Ende des ersten Laufs auf dem Einheitskreis (gefärbt nach dem Betrag der Eigenfrequenz); rechts r(t) dieses Laufs. Anzahl N: Regler in Experiment 2.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viele Oszillatoren müssen mitmachen, damit ein Kollektiv entsteht?")
kind, text = E.verdict_gleichtakt(g)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Zwei Oszillatoren von Hand")
st.caption("$\\dot\\theta_1 = \\omega_1 + \\frac{K}{2}\\sin(\\theta_2 - \\theta_1)$ und ebenso für $\\theta_2$; mit $\\varphi = \\theta_1 - \\theta_2$ ist $\\dot\\varphi = \\Delta\\omega - K\\sin\\varphi$. "
           f"Kopplung K aus der Seitenleiste, Startwert φ = {E.de(C.PHI0, 1)} rad.")
dw = st.slider("Frequenzunterschied Δω", *bounds("dw_slider"), step=C.DW_STEP, key="dw_slider", format="%.2f")
zwei = _zwei(float(dw), k)
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(build_zwei_phi(zwei), width="stretch", key="zwei_phi")
with c2:
    st.plotly_chart(build_zwei_r(zwei), width="stretch", key="zwei_r")
kind, text = E.verdict_zwei(zwei)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie stark ist der Gleichtakt?")
st.caption(f"Heun mit $dt = {E.de(C.DT, 2)}$, Dauer {int(C.T_SIM)}, r ist das Mittel über die zweite Hälfte und über {E.LAEUFE} Zufalls-Seeds. Kopplung, Verteilung und Zufalls-Seed aus der Seitenleiste.")
n = st.slider("Zahl der Oszillatoren N", *bounds("n_slider"), step=C.N_STEP, key="n_slider")
with st.spinner("Rechnet die Simulation …"):
    g2 = _gleichtakt(int(n), k, verteilung, seed)
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(build_kreis(g2), width="stretch", key="g2_kreis")
with c2:
    st.plotly_chart(build_gleichtakt_zeit(g2), width="stretch", key="g2_zeit")
kind, text = E.verdict_gleichtakt(g2)
getattr(st, kind)(text)
st.caption(f"Rechenzeit dieser Messung beim ersten Aufruf: {E.de(g2.rechenzeit, 2)} s. Eigenfrequenzen: N deterministische Quantile der Verteilung; die äußersten Lorentz-Quantile (bis zu ±{int(2 * int(n) / math.pi)}) werden auf ±{int(C.OMEGA_CLIP)} begrenzt.")

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Die Schwelle (Rampe in K)")
st.caption(f"K wird in Schritten von 0,25 von {E.de(C.RAMPE_K[0], 1)} bis {E.de(C.RAMPE_K[-1], 1)} hinaufgedreht ({C.RAMPE_N} Oszillatoren, der Zustand wird mitgenommen); r am Ende eines Schrittes ist das Mittel des letzten Fünftels. "
           "Verteilung und Zufalls-Seed aus der Seitenleiste.")
t_step = st.select_slider("Schrittzeit je K-Wert", options=C.T_STEP_OPTIONEN, key="t_step_select",
                          help="Länger gehalten heißt näher am Gleichgewicht, besonders nahe der Schwelle.")
with st.spinner("Rechnet die Rampe …"):
    sch = _schwelle(verteilung, int(t_step), seed)
st.plotly_chart(build_schwelle(sch), width="stretch", key="schwelle_chart")
kind, text = E.verdict_schwelle(sch)
getattr(st, kind)(text)
st.caption(f"Rechenzeit dieser Messung beim ersten Aufruf: {E.de(sch.rechenzeit, 2)} s.")

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Finite-Size-Effekt – unter K_c ist r kein Nullwert")
st.caption(f"Lorentz, K = {E.de(C.K_ENDL, 1)} < K_c = 2, Dauer {int(C.T_SIM_ENDL)}; der Punkt ist die Live-Messung (Mittel über {E.LAEUFE} Zufalls-Seeds), die Kurve die vorgerechnete Reihe (5 Zufalls-Seeds, bis N = 16 000).")
n_endl = st.select_slider("Zahl der Oszillatoren N (live)", options=C.N_ENDL_OPTIONEN, key="n_endl_select")
with st.spinner("Rechnet die Simulation …"):
    endl = _endlichkeit(int(n_endl), seed)
if vorausberechnet is not None:
    st.plotly_chart(build_endlichkeit(vorausberechnet, endl), width="stretch", key="endl_chart")
kind, text = E.verdict_endlichkeit(endl)
getattr(st, kind)(text)
if vorausberechnet is not None:
    zeilen = vorausberechnet["endlichkeit"]["rows"]
    st.caption("**Vorgerechnet** (tools/vorrechnen.py): r·√N = " + ", ".join(f"{E.de(z['r_sqrt_n'], 2)} (N = {z['n']})" for z in zeilen) + f"; Dauer {int(vorausberechnet['endlichkeit']['t'])}, Mittel über 5 Zufalls-Seeds.")

st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Zeitverlauf gegen die geschlossene Lösung")
st.caption("Lorentz (Breite 1), Start auf der Ott–Antonsen-Mannigfaltigkeit (Poisson-Kern) mit Ordnungsparameter $r_0$, zufällig den Frequenzen zugeordnet; $r(t)$ gegen die geschlossene Lösung "
           "$r^2 = s^*/(1 + (s^*/s_0 - 1)e^{-2at})$ mit $s^* = 1 - 2/K$, $a = K/2 - 1$. Kopplung K und Zufalls-Seed aus der Seitenleiste.")
r0 = st.slider("Anfangsordnung r₀", *bounds("r0_slider"), step=C.R0_STEP, key="r0_slider", format="%.2f")
with st.spinner(f"Rechnet N = 4000 und N = {C.N_OA_GROSS} …"):
    zv = _zeitverlauf(k, float(r0), seed)
st.plotly_chart(build_zeitverlauf(zv), width="stretch", key="zv_chart")
kind, text = E.verdict_zeitverlauf(zv)
getattr(st, kind)(text)
st.caption(f"Rechenzeit dieser Messung beim ersten Aufruf: {E.de(zv.rechenzeit, 2)} s (beide Zahlen N zusammen).")

st.markdown("---")

# --- Experiment 6 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 6: Tab Dreier-Kopplung (eigenes Modell)")
st.caption("$\\dot\\theta_i = \\omega_i + K_1 R\\sin(\\psi - \\theta_i) + K_2 R^2\\sin(2(\\psi - \\theta_i))$: der $K_2$-Term ist die Mittelfeld-Form der Dreier-Summe "
           "$\\frac{K_2}{N^2}\\sum_{j,k}\\sin(\\theta_j + \\theta_k - 2\\theta_i)$. **Eigene Modellwahl nach Art der Dreier-Kopplung**; Skardal und Arenas ([arXiv:1909.08057](https://arxiv.org/abs/1909.08057)) verwenden für Dreiergruppen eine andere Form, $\\sin(2\\theta_j - \\theta_k - \\theta_i)$. "
           f"Lorentz (Breite 1); live: {C.RAMPE_N} Oszillatoren, K₁ von 0 bis 6 in Schritten von 0,25, Schrittzeit {C.RAMPE_T_STEP_DREI}, hinauf und danach hinunter.")
k2 = st.slider("Dreier-Kopplung K₂", *bounds("k2_slider"), step=C.K2_STEP, key="k2_slider", format="%.2f")
with st.spinner("Rechnet die Rampen hinauf und hinunter …"):
    dr = _dreier(float(k2), seed)
voraus_dreier = E.dreier_vorgerechnet(vorausberechnet, float(k2))
st.plotly_chart(build_dreier(dr, voraus_dreier), width="stretch", key="dreier_chart")
kind, text = E.verdict_dreier(dr)
getattr(st, kind)(text)
st.caption(f"Rechenzeit dieser Messung beim ersten Aufruf: {E.de(dr.rechenzeit, 2)} s. Gegenproben (gleiche Oszillatoren, ω = 0): Kleine Abweichungen vom Gleichlauf klingen mit der Rate K₁ + 2K₂ ab "
           "(stabil für K₁ + 2K₂ > 0), kleine Abweichungen von der Gleichverteilung wachsen mit der Rate K₁/2 (stabil für K₁ < 0).")
if voraus_dreier is not None:
    st.caption("**Vorgerechnet** (gepunktet, N = 2000, Schrittzeit 100, K₁-Gitter in Schritten von 0,05 bis 3 und von 0,25 darüber bis 6, Mittel über 2 Zufalls-Seeds) liegt zu diesem K₂ hinter den Live-Linien.")
else:
    st.caption("Zu diesem K₂ gibt es keine vorgerechnete Reihe (vorgerechnet: K₂ = 0; 0,5; 1; 2; 3; 4).")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Alle mit allen, gleiche Kopplung, N groß** | Mit endlichem N ist r unter $K_c$ kein Nullwert (Ordnung $1/\\sqrt{N}$, Experiment 4); über $K_c$ weicht r bei N = 100 (K = 2,1) im Mittel des Betrags um 2,8 % von der Theorie ab, je nach Zufalls-Seed bis 7,3 %, bei N = 250 um 0,69 % (bis 2,1 %) (Experiment 2, README B2). Auf einem Netz mit wenigen Nachbarn gilt die Formel nicht. | – |
| **Eine Verteilung der Eigenfrequenzen, symmetrisch und unimodal** | Gezeigt sind Lorentz und Gauß. Andere Verteilungen (bimodal) sind nicht gemessen. | – |
| **Dreier-Kopplung ist ein eigenes Modell** | Die Hysterese bei $K_2 = 3$ ist eine Messung in diesem Modell (Mittelfeld-Form), keine Aussage über die Literatur zur Kopplung höherer Ordnung. | – |
| **Phasenkreis statt Zustandsgrößen** | Die Schwelle ist stetig (r wächst wie $\\sqrt{K - K_c}$ bei Lorentz); Kipppunkte mit Sattelknoten und Hysterese bei einer Größe sind etwas anderes. | [Kipppunkt (Bifurkation)](https://github.com/sebastian-hanisch/kipppunkt-bifurkation-demo) |
| **Hopf eines einzelnen Fixpunkts** | Die Instabilität der Gleichverteilung der Phasen hat keinen Gleichgewichtspunkt; das Gegenstück bei einer Größe mit Verzögerung steht in der Demo zur Hopf-Grenze. | [Verzögerung und Hopf-Grenze](https://github.com/sebastian-hanisch/verzoegerung-hopf-demo) |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/synchronisation-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $N$ Oszillatoren mit Eigenfrequenzen $\omega_i$ (Quantile einer Verteilung mit Dichte $g$) und die Kopplung $K$ (bzw. $K_1$, $K_2$); alle Phasen starten zufällig gleichverteilt. Gesucht ist der Ordnungsparameter $r$ im Lauf der Zeit und im Gleichgewicht.

| Symbol | Bedeutung |
|---|---|
| $\theta_i$, $\omega_i$ | Phase und Eigenfrequenz des Oszillators $i$ |
| $z = r e^{i\psi}$ | komplexer Ordnungsparameter $z = \frac1N\sum_j e^{i\theta_j}$; $r = \lvert z\rvert \in [0, 1]$ |
| $K$, $K_1$, $K_2$ | Kopplung (Paarkopplung $K/N$; Dreier-Kopplung $K_2$) |
| $g(\omega)$ | Dichte der Eigenfrequenzen (Lorentz: $\frac{1}{\pi(\omega^2 + 1)}$; Gauß: $\frac{1}{\sqrt{2\pi}}e^{-\omega^2/2}$) |
| $K_c$ | Kopplungsschwelle $2/(\pi g(0))$ |
| $\Delta\omega$, $\varphi$ | Frequenzunterschied und Phasendifferenz zweier Oszillatoren |
| $s$, $a$ | $s = r^2$ und $a = K/2 - \gamma$ in der geschlossenen Lösung (Lorentz-Breite $\gamma = 1$) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/synchronisation-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind $N$ Oszillatoren mit Eigenfrequenzen $\omega_i$ (Quantile einer Verteilung mit Dichte $g$) und die Kopplung $K$ (bzw. $K_1$, $K_2$); alle Phasen starten zufällig gleichverteilt. Gesucht ist der Ordnungsparameter $r$ im Lauf der Zeit und im Gleichgewicht.

| Symbol | Bedeutung |
|---|---|
| $\theta_i$, $\omega_i$ | Phase und Eigenfrequenz des Oszillators $i$ |
| $z = r e^{i\psi}$ | komplexer Ordnungsparameter $z = \frac1N\sum_j e^{i\theta_j}$; $r = \lvert z\rvert \in [0, 1]$ |
| $K$, $K_1$, $K_2$ | Kopplung (Paarkopplung $K/N$; Dreier-Kopplung $K_2$) |
| $g(\omega)$ | Dichte der Eigenfrequenzen (Lorentz: $\frac{1}{\pi(\omega^2 + 1)}$; Gauß: $\frac{1}{\sqrt{2\pi}}e^{-\omega^2/2}$) |
| $K_c$ | Kopplungsschwelle $2/(\pi g(0))$ |
| $\Delta\omega$, $\varphi$ | Frequenzunterschied und Phasendifferenz zweier Oszillatoren |
| $s$, $a$ | $s = r^2$ und $a = K/2 - \gamma$ in der geschlossenen Lösung (Lorentz-Breite $\gamma = 1$) |

**Modell** (Mittelfeld-Form, alle mit allen):
$$\dot\theta_i = \omega_i + K_1\,r\,\sin(\psi - \theta_i) + K_2\,r^2\,\sin\bigl(2(\psi - \theta_i)\bigr), \qquad z = \frac1N\sum_{j=1}^{N} e^{i\theta_j}.$$
$K_2 = 0$ ist das gewöhnliche Kuramoto-Modell. Der $K_2$-Term ist die Mittelfeld-Form von $\frac{K_2}{N^2}\sum_{j,k}\sin(\theta_j + \theta_k - 2\theta_i)$ und eine eigene Modellwahl.

**Zwei Oszillatoren.** Mit $\varphi = \theta_1 - \theta_2$ ist $\dot\varphi = \Delta\omega - K\sin\varphi$. Es gibt genau dann einen Fixpunkt (die beiden sind phase-locked), wenn $\lvert\Delta\omega\rvert \le K$ ist, mit $\sin\varphi^* = \Delta\omega/K$ und $r = \cos(\varphi^*/2)$. Sonst driftet $\varphi$ mit der Periode $2\pi/\sqrt{\Delta\omega^2 - K^2}$.

**Gleichgewicht für große $N$.** Für $K > K_c = 2/(\pi g(0))$ löst $r > 0$ die Selbstkonsistenz
$$r = K\,r\int_{-\pi/2}^{\pi/2}\cos^2\theta\; g(K\,r\sin\theta)\,d\theta .$$
Für die Lorentz-Verteilung mit Breite 1 ist das $r = \sqrt{1 - 2/K}$.

**Ott–Antonsen (nur Lorentz).** Auf der Mannigfaltigkeit der Poisson-Kerne gilt $\dot r = (K/2 - \gamma)\,r - (K/2)\,r^3$; mit $s = r^2$ und $s^* = 1 - 2\gamma/K$ lautet die Lösung
$$s(t) = \frac{s^*}{1 + (s^*/s_0 - 1)\,e^{-2at}}, \qquad a = \frac K2 - \gamma .$$

**Dreier-Kopplung, gleiche Oszillatoren ($\omega_i = 0$).** Kleine Abweichungen vom Gleichlauf klingen mit der Rate $K_1 + 2K_2$ ab; die Gleichverteilung wächst mit der Rate $K_1/2$.

**Verfahren.** Heun: $\theta^{n+1} = \theta^n + \frac{dt}{2}(v_1 + v_2)$ mit $v_1 = f(\theta^n)$ und $v_2 = f(\theta^n + dt\,v_1)$; Zeitschritt $dt = 0{,}05$ (Zeitverlauf: $0{,}02$). Eigenfrequenzen: $\omega_i = F^{-1}\bigl((i - \tfrac12)/N\bigr)$ mit der Verteilungsfunktion $F$ (Lorentz: $\tan(\pi((i-\tfrac12)/N - \tfrac12))$, die äußersten Werte auf $\pm 200$ begrenzt).

*Modellgrenze:* Dies ist die vollständige Beschreibung der Gleichungen und Verfahren, wie die Demo sie rechnet; Beweise der Schwellenformel, der Ott–Antonsen-Reduktion und der Hysterese stehen hier nicht.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Dynamische Systeme: Ruhepunkt, Kreislauf, Chaos](https://sebastianhanisch.net/konzepte-dynamische-systeme.html)."
)

sync_query_params({
    "k_slider": k, "verteilung_radio": verteilung, "dw_slider": float(dw), "n_slider": int(n), "t_step_select": int(t_step),
    "n_endl_select": int(n_endl), "r0_slider": float(r0), "k2_slider": float(k2), "seed_input": seed,
})
