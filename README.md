# Kuramoto – wann laufen viele Oszillatoren im Takt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-kuramoto-demo.streamlit.app/)**

Teil der Linie **Dynamische Systeme** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“: gekoppelte Oszillatoren. Die frühen Demos der Linie haben eine oder wenige Zustandsgrößen; hier ist die Frage, wie viele von vielen Oszillatoren mitmachen müssen, damit ein Kollektiv entsteht. Dort erzeugt eine Regel Unordnung ([Chaos messen](https://github.com/sebastian-hanisch/lyapunov-chaos-demo)), hier erzeugt eine Kopplung Ordnung aus Unterschieden. Verwandt sind [Verzögerung und Hopf-Grenze](https://github.com/sebastian-hanisch/verzoegerung-hopf-demo) (Hopf-Instabilität eines einzelnen Fixpunkts) und [Kipppunkt (Bifurkation)](https://github.com/sebastian-hanisch/kipppunkt-bifurkation-demo) (Hysterese bei einer Größe).

## Warum dieses Problem

Viele Oszillatoren mit verschiedenen Eigenfrequenzen, die jeder mit jedem gleich stark gekoppelt sind, laufen erst ab einer **Kopplungsschwelle** $K_c = 2/(\pi g(0))$ im Gleichtakt ($g$ ist die Dichte der Eigenfrequenzen). Bei der Lorentz-Verteilung der Breite 1 ist $K_c = 2$ und $r = \sqrt{1 - 2/K}$ darüber, bei der Gauß-Verteilung (Standardabweichung 1) ist $K_c = 1{,}596$. Kernfrage: Wie stark ist der Gleichtakt (der Ordnungsparameter $r$), wo setzt er ein, und was davon ist ein Effekt der endlichen Zahl $N$ und des Rechenverfahrens?

## Modell

$$\dot\theta_i = \omega_i + K_1\,r\,\sin(\psi - \theta_i) + K_2\,r^2\,\sin\bigl(2(\psi - \theta_i)\bigr), \qquad r e^{i\psi} = \frac1N\sum_{j=1}^{N} e^{i\theta_j}.$$

* **Kuramoto-Modell** ist $K_2 = 0$: alle mit allen, Kopplung $K/N$ je Paar (die Konvention ist $K/N$, nicht $K$). Eigenfrequenzen sind **deterministische Quantile** der Verteilung (Lorentz mit Breite 1 oder Gauß mit Standardabweichung 1); die äußersten Lorentz-Quantile (bei $N = 4000$ bis ±2546) werden auf ±200 begrenzt (B2: das ändert $r$ um höchstens 0,001). Zufall steckt nur in den Startphasen (SplitMix64, Zufalls-Seed in der Seitenleiste).
* **Zwei Oszillatoren:** mit $\varphi = \theta_1 - \theta_2$ ist $\dot\varphi = \Delta\omega - K\sin\varphi$; phase-locked genau für $|\Delta\omega| \le K$.
* **Selbstkonsistenz** für große $N$: $r = K r \int \cos^2\theta\; g(K r \sin\theta)\,d\theta$ (positive Lösung).
* **Ott–Antonsen (nur Lorentz):** $s = r^2$, $s^* = 1 - 2/K$, $a = K/2 - 1$, $s(t) = s^*/(1 + (s^*/s_0 - 1)e^{-2at})$ (die Tests prüfen die Lösung gegen ihre Differenzialgleichung).
* **Dreier-Kopplung (Tab):** der $K_2$-Term ist die Mittelfeld-Form von $\frac{K_2}{N^2}\sum_{j,k}\sin(\theta_j + \theta_k - 2\theta_i)$. **Eigene Modellwahl nach Art der Dreier-Kopplung.** Skardal und Arenas (siehe Literatur) verwenden für Dreiergruppen eine andere Form, $\sin(2\theta_j - \theta_k - \theta_i)$; ihre Messwerte lassen sich mit denen hier nicht vergleichen.

Alle Aussagen gelten **in diesem Modell** (alle mit allen, Kopplung $K/N$, $N$ Quantile der Verteilung, Heun mit $dt = 0{,}05$).

## Methodik

* **Heun-Verfahren** mit $dt = 0{,}05$ (Zeitverlauf: 0,02). Die Vormessung rechnete mit Euler und $dt = 0{,}02$; der Vergleich beider Verfahren ist B6 und ändert eine Aussage der Vormessung.
* **r** ist das Mittel über die zweite Hälfte eines Laufs der Dauer 200 und, in der App, über 3 Zufalls-Seeds (der gewählte und die zwei folgenden).
* **Theorie:** Lorentz geschlossen; Gauß über die Selbstkonsistenz (Gauß-Legendre mit 96 Stützstellen und Bisektion; das Orakel ist `scipy.integrate.quad` mit `brentq`).
* **Rampe (Experiment 3 und 6):** $K$ wird schrittweise geändert, der Zustand wird mitgenommen; $r$ am Ende eines Schritts ist das Mittel über das letzte Fünftel der Schrittzeit. Live mit $N = 500$ (Gitter 0,25 in $K$), vorgerechnet mit $N = 2000$ (Gitter 0,05 bis $K = 3$, darüber 0,25 bis 6).
* **Vorgerechnet** (nicht live): $r$ gegen $N$ bei $K = 1$ bis $N = 16\,000$ und die Rampen der Dreier-Kopplung; `tools/vorrechnen.py` (etwa 6 Minuten) schreibt `kur_vorgerechnet.json`, die App kennzeichnet beide Reihen als vorgerechnet.
* **Rechengeschwindigkeit:** je Heun-Stufe ein Sinus und ein Kosinus (die Geschwindigkeit steht als $Y\cos\theta - X\sin\theta$ mit $z = X + iY$); die App zeigt die gemessene Rechenzeit jeder Live-Messung selbst an.

## Befunde (gemessen, keine Behauptungen)

Zahl → Test: die Tests stehen in `tests/test_claims.py` (Band oder Zählung), Handwerte und Orakel in `tests/test_algorithm.py` und `tests/test_oracle_kuramoto.py`. „Zufalls-Seeds“ sind die Seeds der Startphasen.

| Nr | Frage | Befund | Test |
|---|---|---|---|
| B1 | Zwei Oszillatoren | Δω = 1, K = 2: φ\* = π/6 = 0,5236, r = cos(π/12) = 0,96593; dasselbe Verhältnis Δω/K = 1/2 mit Δω = 1,2 und K = 2,4 (Preset „Von Hand“). Driftend: Periode 2π/√(Δω² − K²) = 3,6276 (Δω = 2, K = 1) und 3,0230 (Δω = 2,4, K = 1,2); die Integration mit `scipy` gibt 3,6276. | `test_b1_*` |
| B2 | Lorentz über der Schwelle | N = 4000, 3 Zufalls-Seeds, Dauer 200: r = 0,218; 0,446; 0,577; 0,707; 0,816 bei K = 2,1; 2,5; 3,0; 4,0; 6,0, Theorie √(1 − 2/K) = 0,218; 0,447; 0,577; 0,707; 0,816: Abweichung des Mittels über 3 Zufalls-Seeds höchstens 0,3 % (gemessen höchstens 0,2 %); einzelne Zufalls-Seeds weichen bis 0,5 % ab. Bei N = 100 und K = 2,1 liegt das Mittel der Zufalls-Seeds 1 bis 3 um 1,2 % neben der Theorie, ab N = 250 (K = 2,1; 2,5; 3,0) um höchstens 0,6 %; das gilt für diese Zufalls-Seeds. Bei 20 weiteren Dreiergruppen von Zufalls-Seeds (4 bis 63, K = 2,1) weicht das Mittel bei N = 100 im Mittel des Betrags um 2,8 % ab (bis 7,3 %), bei N = 250 um 0,69 % (bis 2,1 %). | `test_b2_*` |
| B3 | Gauß | N = 4000, 3 Zufalls-Seeds: r = 0,426; 0,715; 0,925; 0,964 bei K = 1,7; 2,0; 3,0; 4,0; Unterschied zur Selbstkonsistenz höchstens 0,0005 (Schwelle $K_c$ = 1,5958). | `test_b2_gauss_*` |
| B4 | Unter der Schwelle | N = 4000, 3 Zufalls-Seeds: Lorentz r = 0,020; 0,024; 0,037 bei K = 1,0; 1,5; 1,9 (r·√N = 1,25; 1,54; 2,34); Gauß r = 0,029; 0,042 bei K = 1,2; 1,5. Unter $K_c$ ist r kein Nullwert; der Faktor vor 1/√N wächst zur Schwelle hin. | `test_b3_*` |
| B5 | Finite-Size-Effekt (vorgerechnet) | Lorentz, K = 1,0, Dauer 200, 5 Zufalls-Seeds: r·√N = 0,89 (N = 250), 0,97 (500), 1,10 (1000), 1,22 (2000), 1,22 (4000), 1,19 (8000), 1,25 (16 000); ab N = 2000 liegen die 4 Mittel über 5 Zufalls-Seeds zwischen 1,19 und 1,25 (je Zufalls-Seed streut r·√N bei N = 2000 bis 16 000 zwischen 1,09 und 1,38), das ist mit einem konstanten r·√N verträglich, aber nicht bewiesen; darunter steigt r·√N mit N. Die Reihe lässt sich bei N = 1000 mit den Zufalls-Seeds 1 bis 5 bis 2e-5 reproduzieren. | `test_b4_*` |
| B6 | Euler gegen Heun nahe der Schwelle | K = 2,1, N = 4000, Zufalls-Seed 1: **Euler** mit dt = 0,02 und Dauer 300 gibt r = 0,200, Euler mit dt = 0,05 gibt 0,167, **Heun** mit dt = 0,05 gibt 0,218 gegen die Theorie 0,218 (3 von 3 Zufalls-Seeds innerhalb 0,002). | `test_b5_*` |
| B7 | Schwelle auf der Rampe | N = 500, Gitter 0,25, Schrittzeit 30, 3 Zufalls-Seeds: der erste K-Wert mit r > 0,1 ist bei Lorentz 2,00 (3 von 3; $K_c$ = 2) und bei Gauß 1,75 (3 von 3; $K_c$ = 1,596). Bei den Zufalls-Seeds 1 bis 10 ist er bei Lorentz in 7 von 10 Läufen 2,00 (sonst 2,25) und bei Gauß in 4 von 10 Läufen 1,75 (sonst 0,75 bis 1,50). Das ist eine Gitterangabe, kein Schwellenwert. | `test_b6_*` |
| B8 | Zeitverlauf (K = 3, r₀ = 0,05) | Geschlossene Lösung r(t) = 0,050; 0,133; 0,312; 0,501; 0,565; 0,576 bei t = 0, 2, …, 10. Faktor Simulation/Theorie, N = 4000, 20 Zufalls-Seeds: bei t = 2 im Mittel 1,04, Streuung 0,31, Spanne 0,60 bis 1,65; t = 4: 0,57 bis 1,46; t = 6: 0,71 bis 1,10; t = 8: 0,92 bis 1,02; t = 10: 0,98 bis 1,01. N = 40 000, 5 Zufalls-Seeds: t = 2: 0,89 bis 1,16; t = 4: 0,88 bis 1,11; t = 6: 0,95 bis 1,03; t = 8: 1,00 bis 1,01; t = 10: 1,00. | `test_b7_*` |
| B9 | Dreier-Kopplung (vorgerechnet) | N = 2000, Lorentz, Schrittzeit 100, K₁-Gitter in Schritten von 0,05 bis 3 und von 0,25 darüber bis 6, 2 Zufalls-Seeds. **Sprung hinauf** (erster K₁ mit r > 0,2): in 10 von 10 Läufen (K₂ = 0,5; 1; 2; 3; 4) zwischen 1,90 und 2,05; bei K₂ = 0 bei 2,10. **Rückweg bleibt über 0,2 bis** K₁ = 2,10 (K₂ = 0), 1,95 (0,5), 1,80 (1), 1,30 (2), 0,65 (3), 0,15 (4), je Zufalls-Seed gleich. Die Breite der Hysterese (Sprung minus Rückweg) wächst mit K₂ in 5 von 5 Schritten. Bei K₂ = 3 bricht der Rückweg zwischen K₁ = 0,65 (r > 0,5) und 0,60 (r < 0,05) zusammen. Bei K₂ = 0 folgt r der Formel √(1 − 2/K₁) ab 2,25 in allen 28 Gitterpunkten je Seed auf 0,003, hinauf und hinunter. | `test_b8_*` |
| B10 | Dreier-Kopplung live | N = 500, Gitter 0,25, Schrittzeit 40, 3 Zufalls-Seeds: bei K₂ = 3 springt r über 0,2 bei K₁ = 2,00, der Rückweg bleibt bis 0,75 (3 von 3 bei den Zufalls-Seeds 1 bis 3). Bei den Zufalls-Seeds 1 bis 10 springt r in 6 von 10 Läufen bei K₁ = 2,00 und in 4 von 10 schon bei 1,75 (unter $K_c$, so auch bei der Voreinstellung der App, Zufalls-Seed 35); der Rückweg bleibt in 10 von 10 Läufen bis 0,75. | `test_b8_live_*` |
| B11 | Gegenproben der Dreier-Kopplung | Mittelfeld-Form gegen Doppelsumme (N = 6, Zufallsphasen): 1e-12; Eigenwerte der Jacobi-Matrix am Gleichlauf (N = 6, ω = 0): 0 und −(K₁ + 2K₂) auf 1e-4; Wachstumsrate der Gleichverteilung bei K₁ = 1,3 gleich 0,650 (Soll K₁/2); bei K₁ = −1, K₂ = 2 sind Gleichlauf (r > 0,999) und Gleichverteilung (r < 0,001) beide stabil, bei K₂ = 0,3 zerfällt der Gleichlauf. | `test_b9_*`, Orakel |

„Jede Zahl steht in den Tests“ gilt für diese Tabelle; die Zahlen der Abschnitte „Befunde und Korrekturen“ und „Ehrliche Grenzen“ stehen, wo nicht anders genannt, in denselben Tests.

## Befunde und Korrekturen gegenüber dem Plan

* **Die Abweichung von 8 % bei K = 2,1 war ein Euler-Fehler, kein Finite-Size-Effekt.** Die Vormessung nannte bei K = 2,1 und N = 4000 r = 0,200 gegen 0,218 und las daraus „Endlichkeit zählt nahe der Schwelle“. Euler mit dt = 0,02 reproduziert die 0,200 (B6); Heun mit dt = 0,05 liegt in 3 von 3 Zufalls-Seeds auf der Theorie. Das Verdikt „nahe der Schwelle: Endlichkeit zählt“ ist deshalb für K = 2,1 nicht Teil der App. Noch näher an $K_c$ gibt es doch einen Finite-Size-Effekt: bei K = 2,05 und N = 4000 liegt r (Mittel der Zufalls-Seeds 35 bis 37) 3,4 % unter der Theorie, bei N = 16 000 0,4 % darüber; einzelne Zufalls-Seeds weichen bei N = 4000 bis 8,3 % ab. Finite-Size-Effekte zeigen sich also unter $K_c$ (B4, B5), bei sehr kleinem N (B2: bei N = 100 im Mittel des Betrags 2,8 %) und nahe an $K_c$ (K = 2,05).
* **Der Zeitverlauf ist seed-abhängig.** Der Plan nannte bei N = 4000 „Faktor 1,8 bei t = 2“ aus einer einzelnen Zuordnung von Phasen zu Frequenzen; über 20 Zufalls-Seeds ist der Faktor im Mittel 1,04 mit der Spanne 0,60 bis 1,65 (B8). Bei N = 40 000 lag die Abweichung des Plans bei 8 %; über 5 Zufalls-Seeds sind es bis zu 16 % bei t = 2. Die App nennt die Spannen im Verdikt.
* **Die Hysterese bei K₂ = 1 ist aufgelöst.** Der Plan sah bei Gitter 0,25 und N = 2000 „keine Hysterese bei dieser Auflösung“; mit Gitter 0,05 bleibt der Rückweg bis K₁ = 1,80, der Sprung hinauf liegt bei 1,95 bis 2,05 (B9). Bei K₂ = 3 bestätigt sich die Spanne des Plans (Rückweg 0,5 bis 0,75): 0,65. Der Sprung hinauf liegt bei 1,90 bis 1,95, etwas unter dem Planwert 2,0 (Gitter 0,25).
* **Unter der Schwelle** nannte der Plan r = 0,017; 0,023; 0,023 bei K = 1,0; 1,5; 1,9 (N = 4000, ein Zufalls-Seed, Euler); der Bau misst 0,020; 0,024; 0,037 (3 Zufalls-Seeds, Heun). Bei K = 1,9 liegt r nahe an $K_c$ deutlich höher (r·√N = 2,34).
* **Finite-Size-Effekt:** r·√N = 0,84; 1,08; 1,24; 1,22 (Plan, 3 Startphasen) gegen 0,89; 1,10; 1,22; 1,25 (Bau, 5 Zufalls-Seeds, N = 250; 1000; 4000; 16 000).
* **Presets:** der Plan sah Δω = 1, K = 2 vor; K = 2 ist eine Zweierpotenz und zugleich $K_c$. Das Preset „Von Hand“ nimmt Δω = 1,2 und K = 2,4 (dasselbe Verhältnis); die Handwerte Δω = 1, K = 2 stehen in den Tests. Voreingestellt sind K = 3,0 und Δω = 1,3.
* **Live-Rampen** haben N = 500 statt 2000 und eine Schrittzeit von 30 bzw. 40 statt 100, damit jede Eingabe in unter zwei Sekunden rechnet; die feine Rampe (N = 2000, Gitter 0,05) ist vorgerechnet und liegt in Experiment 6 gepunktet hinter den Live-Linien.

## Ehrliche Grenzen

* **Ein Modell:** alle mit allen, gleiche Kopplung, $N$ Quantile der Verteilung; auf einem Netz mit wenigen Nachbarn gilt die Formel nicht. Gezeigt sind nur Lorentz und Gauß (symmetrisch, unimodal); bimodale Verteilungen sind nicht gemessen.
* **Dreier-Kopplung ist ein eigenes Modell** (Mittelfeld-Form, Lorentz mit Breite 1, ein N und eine Schrittzeit je Reihe); die Hysterese ist eine Messung in diesem Modell. Dass die Ott–Antonsen-Reduktion für die zweite Harmonische nicht ohne Weiteres geschlossen bleibt, ist hier nicht verfolgt; die Schwelle $K_c = 2$ beim Hinaufdrehen folgt aus der Linearisierung der Gleichverteilung (der $K_2$-Term kommt dort nur in zweiter Ordnung vor), die Lage des Rückwegs nicht.
* **Der Sprung hinauf bei K₂ ≠ 0** liegt in allen 10 gemessenen Läufen bei 1,90 bis 2,05, also bei oder knapp unter $K_c = 2$; ob ein subkritischer Übergang dort durch Rauschen früher springt, ist bei dieser Auflösung nicht getrennt.
* **Die Schwelle in Experiment 3** ist eine Gitterangabe (Schrittweite 0,25 in K, begrenzte Schrittzeit); nahe der Schwelle stellt sich das Gleichgewicht langsam ein.
* **Finite-Size-Effekte:** das vorgerechnete Bild hat 5 Zufalls-Seeds je N und eine Dauer von 200; ob r·√N für N über 16 000 konstant bleibt, ist nicht gemessen.
* **Nicht mit echtem Mausklick im Browser getestet:** die Diagramme haben keine Auswahl; die App wurde mit Streamlits AppTest und einem Start auf Skriptfehler geprüft.

## Verifikation

* **Kern:** zwei Oszillatoren gegen Handwerte und `scipy.integrate.solve_ivp`; $K_c$ (2 und 1,5958); Selbstkonsistenz (Gauß, Handwerte des Plans); Lorentz-Quantile symmetrisch; Ordnungsparameter an Handbeispielen; $N = 2$ der Mittelfeld-Form gegen die Zwei-Oszillator-Gleichung und, für die Dreier-Kopplung, gegen $\dot\varphi = -(K_1 + 2K_2\cos^2(\varphi/2))\sin\varphi$ (von Hand hergeleitet); Ott–Antonsen-Lösung gegen ihre Differenzialgleichung; SplitMix64 gegen den Referenzwert der Startausgabe.
* **Orakel** (`tests/test_oracle_kuramoto.py`, anderer Rechenweg): Selbstkonsistenz mit Gauß-Legendre gegen `scipy.integrate.quad` und `brentq` (7 Gauß-Werte, 3 Lorentz-Werte); Simulation gegen die Theorie (Lorentz geschlossen, Gauß über `quad`); geschlossene Ott–Antonsen-Lösung gegen die Simulation mit N = 40 000; Mittelfeld-Form gegen die Doppelsumme; Jacobi-Eigenwerte der Doppelsumme; Wachstumsrate der Gleichverteilung; zwei stabile Zustände; Heun gegen DOP853 und Ordnung 2; Eigenfrequenzen gegen `scipy.stats.cauchy.ppf` und `norm.ppf`; Periode der Integration gegen die Formel.
* **Eigenschaften** (`tests/test_eigenschaften_kuramoto.py`): Verschieben aller ω, Spiegeln, Permutation, r in [0, 1], K = 0 als reine Dephasierung, Zeitskalierung, gleiche Eigenfrequenzen ordnen sich in 60 von 60 Läufen, gleicher Zufalls-Seed gleiche Ausgabe, N = 1.
* **Randfälle** (`tests/test_edge_cases.py`): N = 1 und 2, K = 0, K genau $K_c$ nur im Band, alle ω gleich, ungültige Verteilung, Δω = 0 und Δω = K, Rampe mit einem Wert, Reglergrenzen.
* **Verdikte** (`tests/test_verdicts.py`): jede Schwelle und jede Zahl im Text an handgesetzten Zeilen; jedes Preset durchläuft sein erwartetes Verdikt.
* **Oberfläche:** AppTest (jeder Button, jeder Regler am Minimum und Maximum, jedes Preset mit seiner Hauptaussage, Permalink inklusive Begrenzung), Layout (Schnellstart in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben, Experiment-Regler im Hauptbereich), Footer, Laufzeit-Importe.
* **Testzahl:** 162 Tests (`pytest --collect-only -q tests`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (sechs Experimente, Kernfrage, Grenzen, Formeln) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt): streamlit, numpy, scipy, plotly |
| `kur_algorithm.py` | Kern: Eigenfrequenzen, Heun-Integration, Rampen, Selbstkonsistenz, Ott–Antonsen, zwei Oszillatoren |
| `kur_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `kur_evaluation.py` | Kennzahlen und Verdikte der sechs Experimente, Laden der vorgerechneten Reihen |
| `kur_layout.py` | Fester Kopf (Stylesheet) |
| `kur_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `kur_rng.py` | SplitMix64 (kopiert aus `saal-abstand-demo`) |
| `kur_visualization.py` | Plotly-Abbildungen (Achsen gesperrt, Polardiagramm für die Phasen) |
| `kur_vorgerechnet.json` | vorgerechnete Reihen (Endlichkeit, Rampen der Dreier-Kopplung) |
| `tools/vorrechnen.py` | erzeugt `kur_vorgerechnet.json` (`--schnell` nur zum Ausprobieren) |
| `tests/` | Handbeispiele, Orakel, Eigenschaften, Claims, Randfälle, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe, vorgerechnete Reihen |

## Bewusst nicht umgesetzt

* **PDF-Export** (die Demo ist ein Experimentierfeld ohne einzelnes Ergebnisblatt).
* **Netzwerke statt „alle mit allen“** und andere Kopplungen (Phasenverschiebung nach Sakaguchi, Rauschen): andere Modelle.
* **Ott–Antonsen-Reduktion der zweiten Harmonischen** und ein Zahlenvergleich mit der Literatur zur Kopplung höherer Ordnung.
* **Bimodale Frequenzverteilungen** und eine Messung von r·√N über N = 16 000 hinaus.

## Literatur

* F. A. Rodrigues, T. K. DM. Peron, P. Ji, J. Kurths: [The Kuramoto model in complex networks](https://arxiv.org/abs/1511.07139), Physics Reports 610, 2016 (gelesen: Abschnitt 2 der arXiv-Fassung): Kuramoto-Modell, Ordnungsparameter, Selbstkonsistenz und die Schwelle $2/(\pi g(0))$ für symmetrische, eingipflige Dichten und große $N$. Die Arbeiten von Kuramoto selbst werden nach dieser Übersicht zitiert.
* E. Ott, T. M. Antonsen: [Low dimensional behavior of large systems of globally coupled oscillators](https://arxiv.org/abs/0806.0004), Chaos 18, 037113, 2008 (gelesen: arXiv-Fassung): die Reduktion und die geschlossene Zeitlösung für die Lorentz-Verteilung.
* P. S. Skardal, A. Arenas: [Higher-order interactions in complex networks of phase oscillators promote abrupt synchronization switching](https://arxiv.org/abs/1909.08057), arXiv:1909.08057 (gelesen: arXiv-Fassung): Kopplungen aus Dreier- und Vierergruppen mit sprunghaften Übergängen und Hysterese, in anderer Form als hier.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die vorgerechneten Reihen neu erzeugen: `python tools/vorrechnen.py` (etwa 6 Minuten).

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Dynamische Systeme: Ruhepunkt, Kreislauf, Chaos](https://sebastianhanisch.net/konzepte-dynamische-systeme.html).
