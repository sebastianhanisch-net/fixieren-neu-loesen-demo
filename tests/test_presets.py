"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jede Familie und Instanz erreichbar, Permalink begrenzt auf die Reglergrenzen."""

import pytest

import fnl_constants as C
import fnl_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regulator_bounds_or_options():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec, value = P.SETTING_SPECS[state_key], preset[key]
            if state_key in P.OPTIONS:
                assert value in P.OPTIONS[state_key], (name, key, value)
            elif isinstance(spec.default, bool):
                assert isinstance(value, bool), (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert first[key] == P.SETTING_SPECS[state_key].default, key


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_presets_unterscheiden_sich_paarweise_sonst_waere_die_hervorhebung_mehrdeutig():
    seen = set()
    for name, preset in C.PRESETS.items():
        key = tuple(sorted(preset.items()))
        assert key not in seen, name
        seen.add(key)


def test_url_parameter_sind_eindeutig():
    names = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("state_key, raw_value, expected", [
    ("fam_idx", 99, 3), ("fam_idx", -5, 0), ("inst_pos", 0, 1), ("inst_pos", 99, 14), ("fa_sel", 0.31, 0.3), ("fa_sel", 9.0, 0.5), ("sub_sel", 0.0, 0.1),
    ("lb_k", 3, 2), ("lb_k", 1000, 160), ("fo_w", 5, 4), ("lb_warm", False, False), ("q_pct", 1000, 99), ("n_sample", 1, 3), ("draw_seed", -4, 0)])
def test_clamp_begrenzt_auf_grenzen_und_optionen(state_key, raw_value, expected):
    assert P.clamp(state_key, raw_value) == expected


def test_bool_aus_der_adresszeile():
    assert P._as_bool("true") is True and P._as_bool("1") is True and P._as_bool("False") is False and P._as_bool("0") is False and P._as_bool("") is False
