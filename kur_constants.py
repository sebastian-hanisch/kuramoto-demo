"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Keine Voreinstellung ist eine Zweierpotenz (Rechner-Artefakt, siehe die Demo „Gleitkomma-Chaos“): K = 3,0; Δω = 1,3; das Preset „Von Hand“ nimmt Δω = 1,2 und K = 2,4,
die dasselbe Verhältnis Δω/K = 1/2 haben wie das Handbeispiel Δω = 1, K = 2 (φ = π/6, r = 0,96593)."""

# --- Reglergrenzen und Voreinstellungen ---------------------------------------------------------------------------------------------------
K_MIN, K_MAX, K_STEP, DEFAULT_K = 0.10, 6.00, 0.05, 3.00           # Kopplungsstärke K (Seitenleiste)
VERTEILUNGEN = ("Lorentz", "Gauß")                                     # Verteilung der Eigenfrequenzen (Seitenleiste)
DEFAULT_VERTEILUNG = "Lorentz"
SEED_MAX, DEFAULT_SEED = 999999, 35                                    # Zufalls-Seed der Startphasen (Seitenleiste)
DW_MIN, DW_MAX, DW_STEP, DEFAULT_DW = 0.10, 4.00, 0.05, 1.30         # Experiment 1: Frequenzunterschied Δω der zwei Oszillatoren
N_MIN, N_MAX, N_STEP, DEFAULT_N = 100, 4000, 100, 1000               # Experiment 2: Zahl der Oszillatoren
T_STEP_OPTIONEN = (10, 20, 30, 40, 60)                                 # Experiment 3: Schrittzeit der Rampe
DEFAULT_T_STEP = 30
N_ENDL_OPTIONEN = (250, 500, 1000, 2000, 4000)                         # Experiment 4: live wählbare N (das vorgerechnete Bild reicht bis 16 000)
DEFAULT_N_ENDL = 1000
R0_MIN, R0_MAX, R0_STEP, DEFAULT_R0 = 0.02, 0.30, 0.01, 0.05        # Experiment 5: Anfangsordnung auf der Ott-Antonsen-Mannigfaltigkeit
K2_MIN, K2_MAX, K2_STEP, DEFAULT_K2 = -1.00, 4.00, 0.25, 0.00      # Experiment 6: Dreier-Kopplung K₂

# --- feste Annahmen der Rechnung ---------------------------------------------------------------------------------------------------------
GAMMA = 1.0                 # Breite der Lorentz-Verteilung (K_c = 2); Standardabweichung der Gauß-Verteilung ist 1 (K_c = 2 sqrt(2/pi))
KC_LORENTZ = 2.0 * GAMMA
OMEGA_CLIP = 200.0          # äußerste Lorentz-Quantile (bis zu ±2500 bei N = 4000) werden auf ±200 begrenzt (in der README genannt)
DT = 0.05                   # Heun-Zeitschritt aller Läufe außer Experiment 5
DT_OA = 0.02                # Heun-Zeitschritt in Experiment 5 (Zeitverlauf, wie die Vormessung)
T_SIM = 200.0               # Dauer eines Laufs in Experiment 2; r ist das Mittel über die zweite Hälfte
T_SIM_ENDL = 200.0          # Dauer in Experiment 4 (wie die Vormessung K2)
N_OA_GROSS = 40000          # zweites N in Experiment 5
T_OA = 10.0                 # Länge des Zeitverlaufs in Experiment 5
K_ENDL = 1.0                # Kopplung in Experiment 4 (unter beiden Schwellen)
RAMPE_N = 500               # Zahl der Oszillatoren der Live-Rampe in Experiment 3 und 6
RAMPE_T_STEP_DREI = 40      # Schrittzeit der Live-Rampe in Experiment 6
RAMPE_K = tuple(round(0.5 + 0.25 * i, 2) for i in range(23))          # K von 0,5 bis 6,0 in Schritten von 0,25 (Experiment 3)
RAMPE_K1 = tuple(round(0.25 * i, 2) for i in range(25))              # K₁ von 0 bis 6,0 in Schritten von 0,25 (Experiment 6)
RAMPE_MITTEL_ANTEIL = 0.2   # r am Ende eines Rampenschritts: Mittel über das letzte Fünftel der Schrittzeit
R_SCHWELLE = 0.1            # „erster K-Wert mit r > 0,1“ (Experiment 3)
ZWEI_OSZ_T = 40.0           # Länge des Zwei-Oszillator-Laufs
PHI0 = 2.0                  # Startwert von φ (rad) im Zwei-Oszillator-Lauf

# --- Farben ---------------------------------------------------------------------------------------------------------------------------------
COLOR_MAIN = "#2F6B65"
COLOR_ALT = "#c0504d"
COLOR_LINE = "#4c78a8"
COLOR_GREY = "rgba(130,130,130,0.8)"
COLOR_BAND = "rgba(76,120,168,0.18)"

# --- Presets (jedes legt alle Regler fest) -----------------------------------------------------------------------------------------------
_BASIS = {"k": DEFAULT_K, "verteilung": DEFAULT_VERTEILUNG, "dw": DEFAULT_DW, "n": DEFAULT_N, "t_step": DEFAULT_T_STEP,
          "n_endl": DEFAULT_N_ENDL, "r0": DEFAULT_R0, "k2": DEFAULT_K2, "seed": DEFAULT_SEED}
PRESETS = {
    "Über der Schwelle (Voreinstellung)": dict(_BASIS),
    "Von Hand": {**_BASIS, "k": 2.4, "dw": 1.2},
    "Unter der Schwelle": {**_BASIS, "k": 1.5},
    "Gauß": {**_BASIS, "k": 2.5, "verteilung": "Gauß"},
    "Dreier-Kopplung": {**_BASIS, "k2": 3.0},
}
PRESET_HELP = {
    "Über der Schwelle (Voreinstellung)": "K = 3,0 liegt über der Kopplungsschwelle K_c = 2 der Lorentz-Verteilung: der Ordnungsparameter ist r = √(1 − 2/K) = 0,577 (Theorie für unendlich viele Oszillatoren).",
    "Von Hand": "Δω = 1,2 und K = 2,4: dasselbe Verhältnis wie das Handbeispiel Δω = 1, K = 2. Zwei Oszillatoren sind phase-locked bei φ = π/6, r = cos(π/12) = 0,966.",
    "Unter der Schwelle": "K = 1,5 liegt unter K_c = 2 (Lorentz) und unter 1,596 (Gauß): kein Gleichtakt, r bleibt von der Ordnung 1/√N.",
    "Gauß": "Gauß-Verteilung mit Standardabweichung 1, K = 2,5: die Schwelle ist K_c = 2·√(2/π) = 1,596, r folgt der Selbstkonsistenzgleichung.",
    "Dreier-Kopplung": "K₂ = 3,0: Experiment 6 zeigt den Sprung beim Hinaufdrehen und das Bestehenbleiben beim Rückweg (Hysterese).",
}
