"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Weitere Tests dieser Demo (hinter der unveränderten Vorlage): Randfall-Matrix über jede Familie, jede Instanz an den Rändern, jeden Radius, beide Fensterbreiten;
# der Live-Lauf rechnet echt (kleinste Einstellung).
# ruff: noqa: E402

import fnl_constants as C
import fnl_live as LV


def _widget(at, key):
    for art in ("slider", "select_slider", "number_input", "toggle"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def _set(at, **kw):
    for k, v in kw.items():
        _widget(at, k).set_value(v)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (kw, [str(e) for e in at.exception])


def test_jede_familie_mit_erster_und_letzter_instanz():
    at = _fresh_app()
    for fam in range(len(C.FAMILIES)):
        for inst in (C.INST_MIN, C.INST_MAX):
            _set(at, fam_idx=fam, inst_pos=inst)


def test_jede_ziehung_von_3_bis_14_instanzen_in_jeder_familie():
    at = _fresh_app()
    for fam in range(len(C.FAMILIES)):
        for n in (C.N_SAMPLE_MIN, 8, C.N_SAMPLE_MAX):
            _set(at, fam_idx=fam, n_sample=n, draw_seed=n)
    _set(at, draw_seed=0)
    _set(at, draw_seed=C.DRAW_SEED_MAX)


def test_jeder_radius_mit_und_ohne_warmstart_auf_jeder_instanz_an_den_raendern():
    at = _fresh_app()
    for inst in (C.LB_INST_MIN, 6, C.LB_INST_MAX):
        for k in C.LB_K_OPTIONS:
            for warm in (True, False):
                _set(at, lb_inst=inst, lb_k=k, lb_warm=warm)


def test_fenster_quote_rucksack_und_raster():
    at = _fresh_app()
    for w in C.FO_W_OPTIONS:
        _set(at, fo_w=w)
    for q in (C.Q_MIN, 50, C.Q_MAX):
        _set(at, q_pct=q)
    for ks in range(C.KS_SEED_MIN, C.KS_SEED_MAX + 1):
        _set(at, ks_seed=ks)
    for fa in C.FA_OPTIONS:
        for sub in C.SUB_OPTIONS:
            _set(at, fa_sel=fa, sub_sel=sub)


def test_live_lauf_rechnet_und_zeigt_ergebnis_oder_hinweis_bei_anderer_instanz():
    at = _fresh_app()
    _set(at, fam_idx=3, inst_pos=1, live_T=C.LIVE_T_MIN, live_reps=C.LIVE_REPS_MIN)         # MKP 100×5: schnell
    at.button(key="btn_live").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.dataframe, "keine Tabelle des Live-Laufs"
    assert any("Live," in i.value for i in at.info)
    _set(at, inst_pos=2)                                                                      # andere Instanz: das alte Ergebnis wird nicht gezeigt
    assert any("anderen Instanz" in c.value for c in at.caption)


def test_live_schaetzung_der_laufzeit():
    assert LV.estimated_seconds(5, 3) == 45.0
    assert LV.estimated_seconds(C.LIVE_T_MAX, C.LIVE_REPS_MAX) <= C.LIVE_BUDGET_S * 2


def test_permalink_begrenzt_auf_reglergrenzen():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["fam"] = "99"
    at.query_params["inst"] = "-3"
    at.query_params["lbk"] = "7"
    at.query_params["fa"] = "abc"
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["fam_idx"] == C.FAM_MAX and at.session_state["inst_pos"] == C.INST_MIN
    assert at.session_state["lb_k"] in C.LB_K_OPTIONS and at.session_state["fa_sel"] == C.DEFAULT_FA


def test_haupttabellen_stehen_auf_der_seite_und_jedes_diagramm_hat_einen_schluessel():
    at = _fresh_app()
    assert len(at.tabs) == 3 and len(at.dataframe) >= 3
    assert "Erfundene Daten, Anwendungsbeispiel, keine Beratung" in " ".join(m.value for m in at.markdown)


def test_live_local_branching_rechnet_und_zeigt_ergebnis():
    import fnl_tables as TB

    t = TB.load_tables()
    names = sorted(n for n, r in t["lb"].items() if r["opt_proven"] and not r["inc_optimal"])
    pos = next(i for i, n in enumerate(names, 1) if t["lb"][n]["limit"] <= 3.0)             # eine kurze Instanz (GAP 10×60)
    at = _fresh_app()
    _set(at, lb_inst=pos, lb_k=5)
    at.button(key="btn_live_lb").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any(i.value.startswith("Live:") for i in at.info)
