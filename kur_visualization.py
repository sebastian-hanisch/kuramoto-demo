"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Deutsche Zahlenschreibweise in den Achsen (`separators=",."`); die Phasen auf dem Kreis sind ein Polardiagramm (gleiche Maßstäbe ohne `scaleanchor`)."""

import math

import numpy as np
import plotly.graph_objects as go

import kur_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)", separators=",.",
                      legend=dict(orientation="h", y=-0.22) if legend else dict(visible=False), showlegend=legend)
    return lock_axes(fig)


def build_zwei_phi(z):
    """Experiment 1, links: φ(t) = θ₁ − θ₂ (verriegelt: Linie bei φ*)."""
    fig = go.Figure(go.Scatter(x=list(z.t), y=list(z.phi), mode="lines", line=dict(color=C.COLOR_MAIN, width=3), name="φ(t)", hovertemplate="t = %{x:.2f}: φ = %{y:.4f}<extra></extra>"))
    if z.verriegelt:
        fig.add_hline(y=z.phi_stern, line=dict(color=C.COLOR_ALT, dash="dash"), annotation_text="φ*", annotation_position="top right")
    fig.update_xaxes(title_text="Zeit t")
    fig.update_yaxes(title_text="φ = θ₁ − θ₂ (rad)")
    return _base(fig, legend=False)


def build_zwei_r(z):
    """Experiment 1, rechts: r(t) = |cos(φ/2)| (verriegelt: Linie bei cos(φ*/2))."""
    fig = go.Figure(go.Scatter(x=list(z.t), y=list(z.r), mode="lines", line=dict(color=C.COLOR_LINE, width=3), name="r(t)", hovertemplate="t = %{x:.2f}: r = %{y:.4f}<extra></extra>"))
    if z.verriegelt:
        fig.add_hline(y=z.r_stern, line=dict(color=C.COLOR_ALT, dash="dash"), annotation_text="cos(φ*/2)", annotation_position="bottom right")
    fig.update_xaxes(title_text="Zeit t")
    fig.update_yaxes(title_text="Ordnungsparameter r", range=[0, 1.05])
    return _base(fig, legend=False)


def build_kreis(g):
    """Experiment 2, links: die Phasen am Ende des ersten Laufs auf dem Einheitskreis, gefärbt nach der Eigenfrequenz (Betrag, begrenzt auf 0 bis 3)."""
    om = np.abs(np.array(g.omega))
    fig = go.Figure(go.Scatterpolar(r=[1.0] * len(g.theta_end), theta=list(np.degrees(g.theta_end)), mode="markers",
                                    marker=dict(size=5, color=np.minimum(om, 3.0), colorscale="Viridis", cmin=0, cmax=3, opacity=0.65,
                                                colorbar=dict(title=dict(text="|ω|", side="top"), thickness=10, len=0.6, tickvals=[0, 1, 2, 3])), hoverinfo="skip", name="Phasen"))
    fig.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1.05]), angularaxis=dict(rotation=0, direction="counterclockwise", tickvals=[0, 90, 180, 270],
                                                                                                    ticktext=["0", "π/2", "π", "3π/2"])),
                      height=340, margin=dict(l=20, r=20, t=10, b=10), showlegend=False, separators=",.")
    return fig


def build_gleichtakt_zeit(g):
    fig = go.Figure(go.Scatter(x=list(g.t), y=list(g.r_t), mode="lines", line=dict(color=C.COLOR_MAIN, width=1.8), name="r(t) (erster Lauf)", hovertemplate="t = %{x:.1f}: r = %{y:.4f}<extra></extra>"))
    fig.add_hline(y=g.theorie, line=dict(color=C.COLOR_ALT, dash="dash"), annotation_text="Theorie (N → ∞)", annotation_position="top right")
    fig.add_hline(y=g.r_mittel, line=dict(color=C.COLOR_GREY, dash="dot"), annotation_text="Mittel der Läufe", annotation_position="bottom right")
    fig.update_xaxes(title_text="Zeit t")
    fig.update_yaxes(title_text="Ordnungsparameter r", range=[0, 1.0])
    return _base(fig, legend=False)


def build_schwelle(s):
    """Experiment 3: r am Ende jedes Schrittes der Rampe gegen die Theorie mit markiertem K_c."""
    fig = go.Figure()
    kk = np.linspace(min(s.ks), max(s.ks), 160)
    from kur_algorithm import theorie
    fig.add_trace(go.Scatter(x=kk, y=[theorie(float(k), s.verteilung) for k in kk], mode="lines", line=dict(color=C.COLOR_ALT, dash="dash", width=2.5),
                             name="Theorie (N → ∞)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(s.ks), y=list(s.r), mode="lines+markers", line=dict(color=C.COLOR_LINE, width=2.5), marker=dict(size=7), name="Simulation (Rampe hinauf)",
                             hovertemplate="K = %{x:.2f}: r = %{y:.3f}<extra></extra>"))
    fig.add_vline(x=s.kc, line=dict(color=C.COLOR_GREY, dash="dot"), annotation_text="K_c", annotation_position="top")
    fig.update_xaxes(title_text="Kopplung K")
    fig.update_yaxes(title_text="r", range=[0, 1.0])
    return _base(fig)


def build_endlichkeit(voraus, e):
    """Experiment 4: vorgerechnetes r gegen N (Mittel und Streuung über die Zufalls-Seeds), die Kurve c/√N (c aus den Messungen ab N = 4000) und der Live-Punkt."""
    rows = voraus["endlichkeit"]["rows"]
    ns = np.array([r["n"] for r in rows], dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=[r["r"] for r in rows], mode="lines+markers", error_y=dict(type="data", array=[r["std"] for r in rows], visible=True),
                             line=dict(color=C.COLOR_LINE, width=2.5), name="vorgerechnet (Mittel ± Streuung)", hovertemplate="N = %{x}: r = %{y:.4f}<extra></extra>"))
    gross = [r["r_sqrt_n"] for r in rows if r["n"] >= 4000]
    c = float(np.mean(gross)) if gross else 1.0
    nn = np.geomspace(ns.min(), ns.max(), 60)
    fig.add_trace(go.Scatter(x=nn, y=c / np.sqrt(nn), mode="lines", line=dict(color=C.COLOR_GREY, dash="dash"), name=f"{c:.2f}/√N".replace(".", ","), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[e.n], y=[e.r_mittel], mode="markers", marker=dict(size=12, color=C.COLOR_ALT, symbol="diamond-open", line=dict(width=3)), name="live gemessen",
                             hovertemplate="N = %{x}: r = %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Zahl der Oszillatoren N", type="log")
    fig.update_yaxes(title_text="r (K = 1, unter K_c)", type="log")
    return _base(fig)


def build_zeitverlauf(z):
    """Experiment 5: r(t) der geschlossenen Lösung gegen die Simulationen mit N = 4000 und N = 40 000."""
    from kur_algorithm import oa_loesung
    tt = np.linspace(0, max(z.t), 120)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tt, y=oa_loesung(z.k, z.r0, tt), mode="lines", line=dict(color=C.COLOR_ALT, width=2.5), name="geschlossene Lösung", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(z.t), y=list(z.r_klein), mode="markers", marker=dict(size=9, color=C.COLOR_LINE), name="N = 4000", hovertemplate="t = %{x}: r = %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(z.t), y=list(z.r_gross), mode="markers", marker=dict(size=9, color=C.COLOR_MAIN, symbol="square"), name=f"N = {C.N_OA_GROSS}",
                             hovertemplate="t = %{x}: r = %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Zeit t")
    fig.update_yaxes(title_text="r", rangemode="tozero")
    return _base(fig)


def build_dreier(d, voraus=None):
    """Experiment 6: r gegen K₁ beim Hinaufdrehen und beim Rückweg (live, N = 500); dünn dahinter die vorgerechnete Rampe (N = 2000), wenn K₂ im Gitter steht."""
    fig = go.Figure()
    if voraus is not None:
        fig.add_trace(go.Scatter(x=voraus["k1"], y=voraus["hoch"], mode="lines", line=dict(color=C.COLOR_LINE, width=1.2, dash="dot"), name="vorgerechnet hinauf (N = 2000)",
                                 hovertemplate="K₁ = %{x:.2f}: r = %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=voraus["k1"], y=voraus["runter"], mode="lines", line=dict(color=C.COLOR_ALT, width=1.2, dash="dot"), name="vorgerechnet hinunter (N = 2000)",
                                 hovertemplate="K₁ = %{x:.2f}: r = %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(d.ks), y=list(d.hoch), mode="lines+markers", line=dict(color=C.COLOR_LINE, width=2.5), marker=dict(size=7, symbol="triangle-up"), name="live hinauf",
                             hovertemplate="K₁ = %{x:.2f}: r = %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(d.ks), y=list(d.runter), mode="lines+markers", line=dict(color=C.COLOR_ALT, width=2.5), marker=dict(size=7, symbol="triangle-down"), name="live hinunter",
                             hovertemplate="K₁ = %{x:.2f}: r = %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Kopplung K₁")
    fig.update_yaxes(title_text="r", range=[0, 1.0])
    return _base(fig)
