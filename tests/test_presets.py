"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, keine Zweierpotenzen als Voreinstellung."""

import kur_constants as C
import kur_evaluation as ev
import kur_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds_and_choices():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            value = preset[key]
            if spec.choices is not None:
                assert value in spec.choices, (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Über der Schwelle (Voreinstellung)"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_die_presets_unterscheiden_sich_paarweise():
    """Sonst wäre die Hervorhebung des aktiven Presets mehrdeutig."""
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_keine_voreinstellung_und_kein_preset_hat_eine_zweierpotenz_als_kopplung_oder_frequenz():
    """Rechner-Artefakt (Zweierpotenzen): K, Δω, K₂, r₀ und die Zahl der Oszillatoren meiden sie; N = 1000 und 100 stehen für Mengen, nicht für Parameter."""
    def zweierpotenz(v):
        return v > 0 and float(v).is_integer() and (int(v) & (int(v) - 1)) == 0

    for name, preset in C.PRESETS.items():
        for key in ("k", "dw", "r0"):
            assert not zweierpotenz(preset[key]), (name, key, preset[key])
        assert preset["k2"] <= 0 or not zweierpotenz(preset["k2"]), name
    assert not zweierpotenz(C.DEFAULT_K) and not zweierpotenz(C.DEFAULT_DW)
