"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import fnl_constants as C


def _as_bool(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "ja", "an", "wahr")


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: object
    default: object
    lo: float | None = None
    hi: float | None = None


SETTING_SPECS = {
    "fam_idx": SettingSpec("fam", int, C.DEFAULT_FAM, C.FAM_MIN, C.FAM_MAX),
    "inst_pos": SettingSpec("inst", int, C.DEFAULT_INST, C.INST_MIN, C.INST_MAX),
    "live_T": SettingSpec("T", int, C.DEFAULT_LIVE_T, C.LIVE_T_MIN, C.LIVE_T_MAX),
    "live_reps": SettingSpec("reps", int, C.DEFAULT_LIVE_REPS, C.LIVE_REPS_MIN, C.LIVE_REPS_MAX),
    "q_pct": SettingSpec("q", int, C.DEFAULT_Q, C.Q_MIN, C.Q_MAX),
    "ks_seed": SettingSpec("ks", int, C.DEFAULT_KS_SEED, C.KS_SEED_MIN, C.KS_SEED_MAX),
    "n_sample": SettingSpec("ns", int, C.DEFAULT_N_SAMPLE, C.N_SAMPLE_MIN, C.N_SAMPLE_MAX),
    "draw_seed": SettingSpec("draw", int, C.DEFAULT_DRAW_SEED, 0, C.DRAW_SEED_MAX),
    "fa_sel": SettingSpec("fa", float, C.DEFAULT_FA, C.FA_OPTIONS[0], C.FA_OPTIONS[-1]),
    "sub_sel": SettingSpec("sub", float, C.DEFAULT_SUB, C.SUB_OPTIONS[0], C.SUB_OPTIONS[-1]),
    "lb_inst": SettingSpec("lbi", int, C.DEFAULT_LB_INST, C.LB_INST_MIN, C.LB_INST_MAX),
    "lb_k": SettingSpec("lbk", int, C.DEFAULT_LB_K, C.LB_K_OPTIONS[0], C.LB_K_OPTIONS[-1]),
    "lb_warm": SettingSpec("lbw", _as_bool, True, False, True),
    "fo_w": SettingSpec("fow", int, C.DEFAULT_FO_W, C.FO_W_OPTIONS[0], C.FO_W_OPTIONS[-1]),
}
PRESET_KEYS = {"fam": "fam_idx", "inst": "inst_pos", "T": "live_T", "reps": "live_reps", "q": "q_pct", "ks": "ks_seed", "n_sample": "n_sample", "draw": "draw_seed",
               "fa": "fa_sel", "sub": "sub_sel", "lb_inst": "lb_inst", "lb_k": "lb_k", "lb_warm": "lb_warm", "fo_w": "fo_w"}
# Regler mit festen Optionen (Auswahlschieber): der Permalink nimmt nur Werte aus der Liste an
OPTIONS = {"fa_sel": C.FA_OPTIONS, "sub_sel": C.SUB_OPTIONS, "lb_k": C.LB_K_OPTIONS, "fo_w": C.FO_W_OPTIONS, "fam_idx": tuple(range(C.FAM_MAX + 1))}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clamp(state_key, value):
    """Wert auf die Grenzen des Reglers begrenzen; bei festen Optionen der nächstliegende erlaubte Wert."""
    spec = SETTING_SPECS[state_key]
    if isinstance(spec.default, bool):
        return bool(value)
    if state_key in OPTIONS:
        return min(OPTIONS[state_key], key=lambda o: (abs(o - value), o))
    return min(max(value, spec.lo), spec.hi)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = clamp(state_key, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["draw_seed"] = random.randint(0, C.DRAW_SEED_MAX)
