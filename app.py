"""Festhalten und neu lösen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Matheuristiken mit einem exakten Löser als Baustein: Binäre festhalten (RINS-artig oder zufällig) und das Teilproblem neu lösen, Local Branching, Fix-and-Optimize.
Alle Daten sind erfunden. Gerechnet wird mit highspy; die Messungen stehen eingefroren in data/ (Erzeuger: tools/fnl_make_tables.py).

Lauffähig mit: streamlit run app.py
"""

import math

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import fnl_constants as C
import fnl_evaluation as ev
import fnl_example as X
import fnl_fix as F
import fnl_live as LV
import fnl_report as R
import fnl_stats as S
import fnl_tables as TB
import fnl_visualization as V
from fnl_generate import split_name
from fnl_layout import dunkles_design, kopf_css
from fnl_presets import (
    SETTING_SPECS,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Festhalten und neu lösen – Sebastian Hanisch", layout="wide")

de, sgn = ev.de, ev.sgn


@st.cache_data(show_spinner=False)
def _tables():
    return TB.load_tables()


@st.cache_data(show_spinner=False)
def _knapsack(seed):
    case = X.analyse_knapsack(seed)
    return case, X.reach_by_fixing(case)


@st.cache_data(show_spinner=False)
def _cflp3x4():
    return X.cflp3x4_demo()


@st.cache_data(show_spinner=False)
def _headline():
    return R.headline(_tables())


def pct(x, nd=1):
    return "–" if x is None else f"{de(x, nd)} %"


def show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in fnl_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Festhalten und neu lösen")

t = _tables()
T_MAIN, REPS_MAIN = t["meta"]["T"], t["meta"]["reps"]

st.markdown(
    f"""
**Matheuristik** heißt: ein exakter **Löser** (hier HiGHS über `highspy`) wird nicht einmal auf das ganze Problem losgelassen, sondern immer wieder auf **Teilprobleme**, die man
durch Festhalten von Binären kleiner macht. Die Frage dieser Seite: **Bringt das Festhalten etwas gegenüber dem Löser allein, und wie sicher ist ein solcher Vergleich?**
Gemessen wird auf erfundenen Instanzen aus Standortplanung (CFLP), Zuordnung (GAP) und mehrdimensionalem Rucksack (MKP), mit Zeitgrenze {de(T_MAIN, 0)} s, {REPS_MAIN} Wiederholungen je Instanz und einem Thread.

**Erfundene Daten, Anwendungsbeispiel, keine Beratung.** Eine Matheuristik beweist nichts: ein Wert ist eine zulässige Lösung, kein Optimum. Wo diese Seite eine Lücke nennt, ist sie gegen einen
Bezugswert gerechnet (bewiesenes Optimum oder bester bekannter Wert), und die Art des Bezugs steht dabei.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stichprobenfalle-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Löser sucht die beste Lösung einer Aufgabe. Bei großen Aufgaben dauert das lange, und nach einer Weile findet er nichts Besseres mehr. Dann kann man einen Teil der bisher besten Lösung **festhalten** und nur den Rest neu rechnen lassen. Das geht schneller, kann aber die beste Lösung ausschließen.

Ob sich das lohnt, hängt vom Vergleich ab. Gegen zufällig festgehaltene Teile gewann das gezielte Festhalten, gegen den Löser allein zeigte sich kein belastbarer Vorsprung. Die ersten Aufgaben sahen noch nach einem Vorsprung aus, alle zusammen nicht: **eine kleine Stichprobe täuscht leicht.** Ziehen Sie selbst Teilmengen der Aufgaben und sehen Sie, wie der Eindruck kippt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/stichprobenfalle-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Festhalten und Neulösen", expanded=True):
    st.markdown(
        """
1. **Inkumbent besorgen.** Der Löser läuft ein Stück der Zeit allein und liefert die **beste bekannte zulässige Lösung** (den Inkumbenten).
2. **Binäre festhalten.** Beim **Fixieren (RINS-artig)** (nach Danna, Rothberg, Le Pape 2005) werden Binäre auf ihren Wert im Inkumbenten festgelegt, zuerst die, in denen der Inkumbent des Vorlaufs und die **LP-Relaxation der Wurzel**
   (das Problem ohne Ganzzahligkeit) übereinstimmen. Diese Übereinstimmung wird einmal nach dem Vorlauf bestimmt; verlangt die Quote mehr, kommen weitere, zufällig gewählte Binäre dazu. Beim **zufälligen Fixieren** wird dieselbe Startquote (Zahl) Binärer zufällig gewählt; die Quote wird danach nach der gleichen Regel getrennt angepasst.
3. **Teil-MIP neu lösen.** Der Löser löst das kleinere Problem, mit dem Inkumbenten als **Warmstart**; ist das Ergebnis besser, ersetzt es den Inkumbenten. Der Anteil festgehaltener Binärer (Quote, bezogen auf alle Binären des Problems) wird angepasst:
   war das Teil-MIP bewiesen ohne Verbesserung, wird weniger festgehalten, lief es in die Zeitgrenze, mehr.
4. **Es kann das Optimum abschneiden.** Wer Binäre festhält, schließt Lösungen aus. Das Teil-MIP ist nur im Teilraum optimal. Die **exakte Fixierung nach reduzierten Kosten** (mit dem Wert einer bekannten Lösung als Schranke) ist ein anderes Verfahren und nicht Thema dieser Seite.

*Abstand zu RINS:* In der Beschreibung bei Berthold (2006, Abschnitt 4.2) stammt die LP-Lösung vom jeweiligen Knoten des Branch-and-Bound-Baums, und das Teil-MIP bekommt eine Zielwertschranke (Cutoff) und eine Knotengrenze.
Hier gibt es nur die Wurzel-LP, keinen Cutoff (nur einen Warmstart; übernommen wird nur ein besseres Ergebnis), eine Zeitgrenze statt der Knotengrenze, eine eigene Quotenregel und eine äußere Schleife nach einem Vorlauf.

*Name verwechselbar:* **Fixieren** meint hier das Festlegen von Binären im Teilproblem, nicht das Festlegen einer Lösung. **Polishing** (Rothberg 2007) ist ein Verfahren *im* Löser (Lösungspool, Kombination von Lösungen) und wird hier nicht gebaut;
**Crossover** meint bei Innere-Punkte-Verfahren für lineare Programme den Übergang zu einer Basislösung, nicht das Kreuzen von Lösungen wie in genetischen Algorithmen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz und Live-Lauf**")
    fam_idx = st.select_slider("Aufgabenfamilie", options=list(range(len(C.FAMILIES))), key="fam_idx", format_func=lambda i: ev.family_label(C.FAMILIES[i]),
                               help="Die Familie der gemessenen Instanzen (erfundene Daten).")
    inst_pos = st.slider("Instanz Nr. in der Familie", *(C.INST_MIN, C.INST_MAX), key="inst_pos",
                         help="Nummer in der nach Zufalls-Seed sortierten Liste der gemessenen Instanzen; hat die Familie weniger, gilt die letzte.")
    live_T = st.slider("Zeitgrenze je Live-Lauf (s)", *(C.LIVE_T_MIN, C.LIVE_T_MAX), key="live_T", help="Wanduhr-Zeit je Lauf und Verfahren.")
    live_reps = st.slider("Wiederholungen im Live-Lauf", *(C.LIVE_REPS_MIN, C.LIVE_REPS_MAX), key="live_reps", help="Je Wiederholung ein anderer Zufalls-Seed des Lösers.")
    st.markdown("**Zufall gegen RINS-artig, Rucksack**")
    q_pct = st.slider("Festgehaltener Anteil der Binären q (%)", *(C.Q_MIN, C.Q_MAX), key="q_pct", help="Anteil der Binären, die auf den Wert im Inkumbenten festgelegt werden.")
    ks_seed = st.slider("Zufalls-Seed des Rucksacks", *(C.KS_SEED_MIN, C.KS_SEED_MAX), key="ks_seed", help="Erfundener Rucksack mit 12 Gegenständen.")
    st.markdown("**Stichprobenfalle**")
    n_sample = st.slider("Gezogene Instanzen", *(C.N_SAMPLE_MIN, C.N_SAMPLE_MAX), key="n_sample", help="Aus den gemessenen Instanzen der Familie zufällig gezogen.")
    draw_seed = st.number_input("Zufalls-Seed der Ziehung", 0, C.DRAW_SEED_MAX, key="draw_seed", step=1)
    st.button("🎲 Neue Ziehung", width="stretch", on_click=randomize_seed)
    st.markdown("**Quote und Zeitanteil**")
    fa_sel = st.select_slider("Vorlaufanteil fa", options=list(C.FA_OPTIONS), key="fa_sel", format_func=lambda v: de(v, 1), help="Anteil der Zeit, den der Löser allein den Inkumbenten sucht.")
    sub_sel = st.select_slider("Zeitanteil je Teil-MIP sub", options=list(C.SUB_OPTIONS), key="sub_sel", format_func=lambda v: de(v, 1), help="Zeitgrenze eines Teil-MIPs als Anteil der Gesamtzeit.")
    st.markdown("**Local Branching**")
    lb_inst = st.slider("Instanz Nr. (Local Branching)", *(C.LB_INST_MIN, C.LB_INST_MAX), key="lb_inst", help="Instanzen mit Lücke und bewiesenem Optimum, nach Name sortiert.")
    lb_k = st.select_slider("Radius k", options=list(C.LB_K_OPTIONS), key="lb_k", help="Höchster Hamming-Abstand der Binären zum Inkumbenten.")
    lb_warm = st.toggle("Mit Warmstart", key="lb_warm", help="Der Inkumbent wird dem Teil-MIP als Startlösung gegeben.")
    st.markdown("**Fix-and-Optimize**")
    fo_w = st.select_slider("Fenster w (Perioden)", options=list(C.FO_W_OPTIONS), key="fo_w", help="Zahl der Perioden, deren Rüst-Binäre je Teil-MIP frei sind.")

sync_query_params({k: st.session_state[k] for k in SETTING_SPECS})

spec = C.FAMILIES[int(fam_idx)]
insts = TB.instances(t, spec)
pos = min(int(inst_pos), len(insts))
inst = insts[pos - 1]
fam_label = ev.family_label(spec)
bez = t["bezug"][inst]

# --- Kernaussage -----------------------------------------------------------------------------------------------------------------------------

h = _headline()
st.markdown("## 🎯 Was die Messung zeigt")
st.markdown(
    f"Gilt nur für: `highspy` 1.16.1, ein Thread, Zeitgrenze {de(T_MAIN, 0)} s, {REPS_MAIN} Wiederholungen je Instanz, die erfundenen Familien unten. "
    "Besser/gleich/schlechter heißt: mittlere Lücke des Fixierens (RINS-artig, Standard) gegen den Löser allein ohne Warmstart, je Instanz. "
    "Gegen den Löser mit Warmstart (derselbe Vorlauf) fällt der Vergleich auf CFLP 40×200 anders aus (siehe E1). Für GAP und MKP sind es zu wenige Instanzen für eine Aussage; Losgrößenaufgaben sind nur mit Fix-and-Optimize gemessen."
)
for line in h["lines"]:
    st.markdown("* " + line)
st.markdown("**Zufall gegen RINS-artig:**")
for line in h["lines_k2"]:
    st.markdown("* " + line)
st.markdown("**Streuung:**")
for line in h["lines_k3"]:
    st.markdown("* " + line)
st.caption("Entscheidungsregeln K1 bis K7 standen vor den Hauptmessläufen im Kopf von tools/fnl_make_tables.py (Dateistand 17:37 am 6.12., kein Commit, der es belegt). Die Ergebnisse stehen unter „Befunde und Korrekturen“ in der README.")

st.markdown("---")

tab_fix, tab_lb, tab_fo = st.tabs(["🧩 Fixieren und Zufall", "🔗 Local Branching", "🪟 Fix-and-Optimize"])

# =============================================================================================================================================
with tab_fix:
    # --- Prinzip an einem Rucksack ---------------------------------------------------------------------------------------------------------
    st.markdown("## 🎒 Das Prinzip an einem kleinen Rucksack")
    case, reach = _knapsack(int(ks_seed))
    st.markdown(
        "12 Gegenstände, ein Gewichtslimit, maximaler Gewinn (erfunden). Der Inkumbent kommt aus einer einfachen Greedy-Regel. **Festgehalten** werden die Gegenstände, bei denen Inkumbent und "
        "LP-Lösung übereinstimmen; die übrigen sind frei. Der dunkle Rand zeigt die der Optimallösung am nächsten liegende Lösung."
    )
    st.plotly_chart(V.build_knapsack(case), width="stretch", key="chart_knapsack")
    show(ev.verdict_knapsack(case))

    st.markdown("### 🎲 E2 Zufall als Gegenprobe: bleibt das Optimum erreichbar?")
    qn = len(case.fixed)
    n_opt, n_all = reach["rand_sets_opt"], reach["rand_sets"]
    c1, c2 = st.columns(2)
    c1.metric("RINS-artig festgehalten", f"{qn} von 12", delta="Optimum erreichbar" if reach["rins_reaches"] else "Optimum nicht erreichbar", delta_color="off")
    c2.metric("Zufällig festgehalten (gleiche Zahl)", f"{n_opt} von {n_all} Mengen", delta="lassen das Optimum frei", delta_color="off")
    st.caption(
        "Derselbe Maßstab für beide Auswahlen: Ist die Optimallösung im Teilproblem noch enthalten? Bei zufälliger Auswahl gezählt über alle Mengen von "
        f"{qn} der 12 Gegenstände (Aufzählung); bei der RINS-artigen gibt es genau eine Menge. Liegen mehrere Optimallösungen vor ({case.n_opt} hier), zählt die nächste."
    )

    cf = _cflp3x4()
    with st.expander("Dasselbe an einer Standortplanung mit 3 Standorten und 4 Kunden"):
        st.markdown(
            f"Optimum {de(cf['opt'], 0)} (Aufzählung aller 8 × 81 Möglichkeiten), Inkumbent {de(cf['inc'], 0)} (der mittlere der drei Standorte geschlossen), LP-Wert {de(cf['lp'], 0)}. "
            f"{cf['n_fixed']} von {cf['n_bin']} Binären stimmen in LP und Inkumbent überein und werden festgehalten; das Teil-MIP findet {de(cf['sub'], 0)}"
            f"{', also keine Verbesserung des Inkumbenten' if abs(cf['sub'] - cf['inc']) < 1e-6 else ''}"
            f"{' und **schneidet damit das Optimum ab**' if cf['cut_off'] else ''}. Das gilt für dieses Beispiel, nicht für jede Instanz."
        )

    st.markdown("---")

    # --- E1 -------------------------------------------------------------------------------------------------------------------------------
    st.markdown("## ❓ E1 Löser allein oder Fixieren?")
    if int(inst_pos) > len(insts):
        st.info(f"Die Familie {fam_label} hat nur {len(insts)} gemessene Instanzen; angezeigt wird die letzte.")
    st.markdown(f"**Gewählt:** {ev.inst_label(inst)}. Bezug der Lücke: {bez['art']} ({de(bez['value'], 0)}).")
    e1 = R.e1_family(t, spec)
    mt = t["main"][inst]
    rows = []
    for m_, label in TB.METHOD_LABEL.items():
        if m_ not in mt:
            continue
        e = mt[m_]
        rows.append({"Verfahren": label, **{f"Lücke Lauf {i + 1} (%)": (None if g is None else round(g, 3)) for i, g in enumerate(e["gap"])},
                     "Mittel (%)": None if e["mean_gap"] is None else round(e["mean_gap"], 3), "Spanne des Zielwerts (%)": None if e["spanne"] is None else round(e["spanne"], 3),
                     "bewiesen (Läufe)": sum(e["proven"]), "Teil-MIPs (Mittel)": round(sum(e["n_sub"]) / len(e["n_sub"]), 1)})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Der Löser allein steht immer in zwei Zeilen: ohne Warmstart und mit Warmstart (derselbe Vorlauf wie beim Fixieren, mit gleicher Zeit und gleichem Zufalls-Seed; der Startwert kann sich wegen der Zeitgrenze von Lauf zu Lauf unterscheiden), dazu mit Heuristik-Aufwand 0,5. Die Spanne ist (größter − kleinster Zielwert) / Mittel über die Wiederholungen.")
    fam_cmp = e1["cmp"]
    cw, cwr = e1["cmp_ws"], e1["cmp_ws_rins"]
    st.caption(
        f"Gegner mit denselben Hilfen, über die {fam_cmp['n']} gemessenen Instanzen der Familie (Differenz der mittleren Lücke, Prozentpunkte): Der Löser mit Warmstart war gegen den Löser ohne Warmstart "
        f"in {cw['better']} besser, in {cw['same']} gleich, in {cw['worse']} schlechter (Mittel {sgn(cw['mean'], 2)} ± {de(cw['se'], 2)}); das Fixieren war gegen den Löser mit Warmstart in "
        f"{cwr['better']} besser, in {cwr['same']} gleich, in {cwr['worse']} schlechter (Mittel {sgn(cwr['mean'], 2)} ± {de(cwr['se'], 2)}). "
        "Die Vergleiche oben und in „Was die Messung zeigt“ gehen gegen den Löser ohne Warmstart. Warum der Löser mit Warmstart hinter dem ohne liegt, ist nicht untersucht. "
        "Vorzeichen: Differenz = Verfahren minus Gegner, negativ heißt, das Verfahren ist besser; nur bei Zufall gegen RINS-artig (E2) steht Zufall minus RINS-artig, dort heißt positiv, das RINS-artige ist besser."
    )
    rep = {"alone": mt["alone"]["mean_gap"], "rins": mt["rins_std"]["mean_gap"]}
    cnt = S.count_bgs([b - a for a, b in zip(mt["alone"]["gap"], mt["rins_std"]["gap"]) if a is not None and b is not None])
    rep.update({"b": cnt[0], "g": cnt[1], "s": cnt[2]})
    show(ev.verdict_e1(inst, rep, fam_cmp, e1["k1"], T_MAIN, REPS_MAIN))
    gaps = TB.method_gaps(t, "alone", insts)
    diffs = [TB.method_gaps(t, "rins_std", insts)[i] - gaps[i] for i in insts]
    st.plotly_chart(V.build_diff_bars(insts, diffs, selected=inst), width="stretch", key="chart_e1")
    st.caption("Eine Säule je gemessener Instanz der Familie: Unterschied der Lücke des Fixierens zum Löser allein; unter null ist das Fixieren besser. Rot hervorgehoben: die gewählte Instanz.")

    st.markdown("#### ▶ Live auf dieser Instanz")
    est = LV.estimated_seconds(live_T, live_reps)
    st.caption(
        f"Rechnet die gewählte Instanz jetzt noch einmal: {live_reps} Wiederholungen × 3 Verfahren × {live_T} s, höchstens etwa {int(est)} s (Cloud-Rechner können langsamer sein). "
        "Zeitgrenzen sind nicht wiederholbar: jeder Lauf liefert etwas andere Zahlen."
    )
    if st.button("▶ Live rechnen", key="btn_live"):
        spec_, seed_ = split_name(inst)
        with st.spinner(f"Rechnet etwa {int(est)} s …"):
            live_rows = LV.live_compare(spec_, seed_, float(live_T), int(live_reps), bez["value"])
        st.session_state["live_result"] = {"inst": inst, "T": int(live_T), "rows": live_rows}
    res = st.session_state.get("live_result")
    if res and res["inst"] == inst:
        sm = LV.summarize(res["rows"])
        st.dataframe([{"Verfahren": v["label"], "mittlere Lücke (%)": None if v["mean_gap"] is None else round(v["mean_gap"], 3), "Läufe": v["n"], "ohne Lösung": v["n_none"],
                       "bewiesen": v["n_proven"]} for v in sm.values()], hide_index=True, width="stretch")
        b_, g_, s_ = LV.count_vs_alone(res["rows"])
        st.info(f"Live, {res['T']} s: das Fixieren war gegen den Löser allein ohne Warmstart in {b_} von {len(res['rows']) // 3} Läufen besser, in {g_} gleich, in {s_} schlechter. "
                f"Das sagt nichts über andere Instanzen: über die {fam_cmp['n']} gemessenen Instanzen derselben Familie war es bei {de(T_MAIN, 0)} s in {fam_cmp['better']} besser, "
                f"in {fam_cmp['same']} gleich, in {fam_cmp['worse']} schlechter. Negative Lücken heißen: besser als der bisher beste bekannte Wert.")
    elif res:
        st.caption("Das letzte Live-Ergebnis gehört zu einer anderen Instanz; neu rechnen.")

    with st.expander("Wie viel ändert sich mit der Zeitgrenze? (5 s)"):
        l5 = t["live5"]
        names5 = [i for i in l5 if "alone" in l5[i] and "rins_std" in l5[i]]
        if names5:
            d5 = [l5[i]["rins_std"]["gap"] - l5[i]["alone"]["gap"] for i in names5]
            c5 = S.count_bgs(d5)
            d10 = [TB.method_gaps(t, "rins_std", [i])[i] - TB.method_gaps(t, "alone", [i])[i] for i in names5]
            c10 = S.count_bgs(d10)
            st.markdown(
                f"Zusatzmessung auf {len(names5)} Instanzen von {ev.family_label('CFLP40x200')} (Zufalls-Seeds ab 21), je ein Lauf mit 5 s Zeitgrenze: Fixieren besser/gleich/schlechter **{c5[0]}/{c5[1]}/{c5[2]}** "
                f"(mittlere Differenz {sgn(S.mean(d5), 1)} ± {de(S.se_mean(d5), 1)} Prozentpunkte der Lücke); "
                f"auf denselben Instanzen mit {de(T_MAIN, 0)} s und {REPS_MAIN} Wiederholungen (Mittel): **{c10[0]}/{c10[1]}/{c10[2]}** "
                f"({sgn(S.mean(d10), 2)} ± {de(S.se_mean(d10), 2)}). "
                + ("In der Zählung wechselt die Richtung zwischen den beiden Budgets; mit einem Lauf je Instanz bei 5 s ist das ein Hinweis, kein Beleg."
                   if (c5[0] > c5[2]) != (c10[0] > c10[2]) else "In der Zählung bleibt die Richtung zwischen den beiden Budgets gleich.")
            )
        else:
            st.markdown("Keine Messung mit 5 s vorhanden.")

    st.markdown("---")

    # --- E2, Formel und eingefroren --------------------------------------------------------------------------------------------------------
    st.markdown("## 🎲 E2 Zufälliges Fixieren: Formel und Messung")
    lb_names = sorted(n for n, r in t["lb"].items() if r["opt_proven"] and not r["inc_optimal"])
    lb_name = lb_names[min(int(lb_inst), len(lb_names)) - 1] if lb_names else None
    if lb_name:
        lbr = t["lb"][lb_name]
        n_b, d_ = lbr["n_bin"], lbr["dist"]
        q = max(1, int(round(q_pct / 100 * n_b)))
        qs = list(range(0, n_b + 1, max(1, n_b // 100)))
        if q not in qs:
            qs = sorted(set(qs) | {q})
        show(ev.verdict_e2_formula(n_b, d_, q))
        st.plotly_chart(V.build_pfree(n_b, d_, qs, [F.log10_p_free(n_b, d_, qq) for qq in qs], q_marked=q), width="stretch", key="chart_pfree")
        st.caption(f"Instanz {lb_name} (Local-Branching-Instanz Nr. {min(int(lb_inst), len(lb_names))}): n = {n_b} Binäre, der Inkumbent weicht in d = {d_} von der gefundenen Optimallösung ab. "
                   "Die Formel gilt für zufällige Mengen; für die RINS-artige Auswahl gibt es sie nicht, sie wird im Rucksack oben durch Aufzählung geprüft.")
    for fs in ("CFLP40x200", "CFLP25x120"):
        if not TB.instances(t, fs):
            continue
        e2 = R.e2_family(t, fs)
        show(ev.verdict_e2_frozen(ev.family_label(fs), e2["cmp"], e2["k2"], T_MAIN))
    e2a = R.e2_family(t, "CFLP40x200")
    if e2a["corr_start"] is not None and e2a["corr_start"] == e2a["corr_start"]:
        st.caption(f"Nachträglich gerechnet, kein Ursachenbeweis: Rangkorrelation (Spearman) zwischen der Lücke des Startwerts nach dem Vorlauf (aus den Läufen des RINS-artigen Fixierens) und dem Rückstand des Zufalls auf {ev.family_label('CFLP40x200')}: {de(e2a['corr_start'], 2)}.")

    st.markdown("---")

    # --- E3 -------------------------------------------------------------------------------------------------------------------------------
    st.markdown("## 🎰 E3 Die Stichprobenfalle: vier Instanzen genügen nicht")
    dr = R.e3_draw(t, spec, int(n_sample), int(draw_seed))
    pairs = dr["pairs"]
    n_s = len(dr["sample"])
    sb = dr["count"][0]
    show(ev.verdict_e3(sb, n_s, dr["all"], dr["fn"]["first"], dr["fn"]["new"], R.FIRST.get(spec, 0)))
    st.plotly_chart(V.build_sample_dots(pairs["insts"], [pairs["better"][i] for i in pairs["insts"]], [i in dr["sample"] for i in pairs["insts"]]), width="stretch", key="chart_sample")
    st.caption("Jeder Punkt eine gemessene Instanz der gewählten Familie; große Punkte mit dunklem Rand sind gezogen. Grün: das Fixieren war besser als der Löser allein, braun: gleich oder schlechter. "
               "Ziehen Sie mit anderem Zufalls-Seed oder wenigen Instanzen: der Eindruck kippt.")

    st.markdown("---")

    # --- E4 -------------------------------------------------------------------------------------------------------------------------------
    st.markdown("## ⚖️ E4 Quote und Zeitanteil")
    e4 = R.e4(t)
    cell = e4["grid"].get((float(fa_sel), float(sub_sel)))
    if cell is not None:
        st.metric(f"Mittlere Lücke bei fa = {de(fa_sel, 1)}, sub = {de(sub_sel, 1)}", pct(cell, 2),
                  delta=f"Löser allein auf denselben Abstimmungsinstanzen: {pct(e4['alone_mean_gap'], 2)}", delta_color="off")
    st.caption(f"Abstimmungsinstanzen (getrennt von den Messinstanzen, {e4['n_inst']} Instanzen, je ein Lauf, {de(T_MAIN, 0)} s): mittlere Lücke je Zelle des Rasters; der Löser allein ist als Vergleich genannt. "
               f"Der abgestimmte Satz ist die beste von {len(C.FA_OPTIONS) * len(C.SUB_OPTIONS)} Zellen mit je einem Lauf auf denselben Abstimmungsinstanzen, auf denen auch der angezeigte Wert gemessen ist, und daher optimistisch ausgewählt.")
    grid_rows = [{"fa": de(fa, 1), **{f"sub {de(sb_, 1)} (%)": round(e4["grid"].get((fa, sb_), float('nan')), 3) for sb_ in C.SUB_OPTIONS}} for fa in C.FA_OPTIONS]
    st.dataframe(grid_rows, hide_index=True, width="stretch")
    spec_e4 = "CFLP40x200"
    fams4 = e4["fams"].get(spec_e4)
    if fams4:
        show(ev.verdict_e4(e4["is_std"], e4["tuned"], fams4["std"], fams4["abg"], {"std": e4["grid"].get((0.3, 0.2))}))

# =============================================================================================================================================
with tab_lb:
    st.markdown("## 🔗 E5 Local Branching: der Radius k")
    st.markdown(
        "**Local Branching** (Fischetti, Lodi 2003) fügt dem Problem eine Zeile hinzu: der **Hamming-Abstand** (Zahl der Binären, die sich vom Inkumbenten unterscheiden) darf höchstens **k** sein. "
        "Das Teil-MIP sucht dann nur in dieser Kugel. Die Zeile ist für das Gesamtproblem ungültig, auch dieses Verfahren kann das Optimum abschneiden."
    )
    if not lb_names:
        st.info("Keine Messung vorhanden.")
    else:
        name = lb_names[min(int(lb_inst), len(lb_names)) - 1]
        row = t["lb"][name]
        ball = F.ball_size(row["n_bin"], int(lb_k))
        ball_txt = f"{ball:,}".replace(",", ".") if ball < 10 ** 9 else f"10^{de(math.log10(ball), 1)}"
        m1, m2, m3 = st.columns(3)
        m1.metric("Kugelgröße (Belegungen)", ball_txt, delta=f"n = {row['n_bin']} Binäre, k = {int(lb_k)}", delta_color="off")
        m2.metric("Abstand d zur gefundenen Optimallösung", f"{row['dist']}", delta="k < d: nicht erreichbar" if lb_k < row["dist"] else "k ≥ d: erreichbar", delta_color="off")
        m3.metric("Wert des Inkumbenten", de(row["inc"], 0), delta=f"Optimum {de(row['opt'], 0)}", delta_color="off")
        view = row if lb_warm else {**row, "ks": {str(int(lb_k)): row["ks"].get(f"{int(lb_k)}n")} if f"{int(lb_k)}n" in row["ks"] else {}}
        if not lb_warm and not view["ks"]:
            st.info("Ohne Warmstart wurde dieser Radius auf dieser Instanz nicht gemessen (nur k = 10, 40 und 80 auf den Instanzen mit 10 s).")
        else:
            show(ev.verdict_e5(view, int(lb_k)))
        ks_all = list(C.LB_K_OPTIONS)
        curves = {}
        for nm, r in t["lb"].items():
            if r["opt_proven"] and not r["inc_optimal"]:
                curves[nm] = [r["ks"].get(str(k), {}).get("closed") for k in ks_all]
        st.plotly_chart(V.build_lb_curves(ks_all, curves, selected=name, k_marked=int(lb_k)), width="stretch", key="chart_lb")
        st.caption("Anteil der Lücke zwischen Inkumbent und Optimum, den das Teil-MIP schließt, über dem Radius k; eine Linie je Instanz, die gewählte dick. Zeitgrenze je Teil-MIP: "
                   f"{de(row['limit'], 0)} s für diese Instanz. Der Inkumbent ist hier absichtlich schwach (der Löser durfte nur eine verbessernde Lösung finden).")
        st.markdown("#### ▶ Live auf dieser Instanz")
        st.caption(f"Rechnet einen Schritt jetzt: schwacher Inkumbent (die erste zulässige Lösung des Lösers), dann das Teil-MIP mit Radius {int(lb_k)}, Zeitgrenze {de(row['limit'], 0)} s. Wanduhr: nicht wiederholbar.")
        if st.button("▶ Local Branching live rechnen", key="btn_live_lb"):
            with st.spinner(f"Rechnet höchstens etwa {int(row['limit']) + 5} s …"):
                st.session_state["live_lb_result"] = {"inst": name, "k": int(lb_k), "warm": bool(lb_warm),
                                                      "res": LV.live_lb(name, int(lb_k), bool(lb_warm), float(row["limit"]), row["opt"] if row["opt_proven"] else None)}
        lres = st.session_state.get("live_lb_result")
        if lres and lres["inst"] == name and lres["k"] == int(lb_k) and lres["warm"] == bool(lb_warm):
            r_ = lres["res"]
            if r_["obj"] is None:
                st.info("Live: keine Aussage, das Teil-MIP lieferte in der Zeit keine Lösung.")
            else:
                cl = "keine Lücke zu schließen" if r_["closed"] is None else f"{de(r_['closed'], 0)} % der Lücke geschlossen"
                st.info(f"Live: Inkumbent {de(r_['inc'], 0)}, Teil-MIP {de(r_['obj'], 0)}, {cl}; {'im Teilraum bewiesen' if r_['proven_sub'] else 'nicht bewiesen (Zeitgrenze)'}; "
                        f"Abstand der Lösung zum Inkumbenten {r_['dist']} (höchstens k = {int(lb_k)}).")
        elif lres:
            st.caption("Das letzte Live-Ergebnis gehört zu anderen Einstellungen; neu rechnen.")
        ten_s = [n for n, r in t["lb"].items() if r["limit"] == 10]
        ks_sum = R.lb_summary(t, tuple(C.LB_K_OPTIONS), insts=ten_s)
        sm_rows = [{"k": k, "Instanzen": v["n"], "Lücke im Mittel geschlossen (%)": None if v["closed_mean"] is None else round(v["closed_mean"], 1),
                    "Optimallösung getroffen": v["hits"], "k < d": v["k_lt_d"], "Treffer trotz k < d": v["counter"], "Teil-MIP bewiesen": v["proven"]} for k, v in ks_sum["ks"].items()]
        st.dataframe(sm_rows, hide_index=True, width="stretch")
        st.caption(f"Die Tabelle fasst die {len(ks_sum['insts'])} Instanzen mit Zeitgrenze 10 s je Teil-MIP und bewiesenem Optimum zusammen, bei denen der schwache Inkumbent nicht schon optimal war "
                   "(CFLP 25×120 und GAP 10×120); über alle Radien dieselben Instanzen. Mittel über wenige Instanzen verschiedener Aufgabenarten: keine Regel für einen günstigen Radius.")
        st.caption("„k < d ⇒ die gefundene Optimallösung liegt nicht im Teil-MIP“ ist eine Folgerung aus der Definition und wird an jeder gemessenen Zeile geprüft (Spalte „Treffer trotz k < d“ muss 0 sein). "
                   "d gilt für die eine gefundene Optimallösung; bei mehreren Optimallösungen kann eine näher liegen.")

# =============================================================================================================================================
with tab_fo:
    st.markdown("## 🪟 E6 Fix-and-Optimize: Fenster w")
    st.markdown(
        "**Fix-and-Optimize** (Idee nach Helber, Sahling; w = 4 mit Schritt 2 entspricht bei einer Maschine ihrer ressourcenorientierten Zerlegung, w = 6 ist eigene Festlegung) ist für Losgrößenplanung (CLSP: wie viel in welcher Periode produzieren, mit Rüstzeiten): ein Zeitfenster aus **w Perioden** gleitet über den Horizont, "
        "die Rüst-Binären außerhalb sind auf den Inkumbenten festgelegt, die Mengen bleiben frei; jedes Fenster ist ein Teil-MIP. Das reicht nur, wenn das Zeitbudget **mindestens einen vollständigen Durchgang** erlaubt."
    )
    fo = R.fo_summary(t, int(fo_w))
    if fo["cmp"]["n"] == 0:
        st.info("Keine Messung vorhanden.")
    else:
        show(ev.verdict_e6(fo))
        st.plotly_chart(V.build_fo_bars(fo["names"], [fo["diffs"][n] for n in fo["names"]]), width="stretch", key="chart_fo")
        st.caption("Eine Säule je Instanz: Differenz des Zielwerts (Mittel der Wiederholungen) von Fix-and-Optimize zum Löser allein in Prozent des Zielwerts; negativ ist besser. Die Zeit ist 60 s je Lauf.")
        dec = {w_: R.fo_summary(t, w_) for w_ in C.FO_W_OPTIONS}
        n_no_all, n_runs_all = sum(d_["n_no_sol"] for d_ in dec.values()), sum(d_["n_runs"] for d_ in dec.values())
        st.caption("Entscheidung nach der vorab festgelegten Regel (K6: mindestens drei Viertel der Läufe mit vollständigem Durchgang, mittlere Differenz unter −2 Standardfehlern, mehr als die Hälfte der Instanzen besser): "
                   + "; ".join(f"Fenster {w_}: {d_['decision']} ({sgn(d_['cmp']['mean'], 3)} ± {de(d_['cmp']['se'], 3)} %)" for w_, d_ in dec.items() if d_["cmp"]["n"])
                   + ". Der Unterschied ist klein und liegt für Fenster 6 dicht an der Grenze der Regel: auf acht Instanzen genügt eine Instanz mehr oder weniger, um die Entscheidung zu ändern. "
                   + f"Die Entscheidung hängt auch an der Behandlung der Läufe ohne Lösung: in {n_no_all} von {n_runs_all} Läufen fand der Vorlauf keine zulässige Lösung, diese Läufe fehlen in den Mitteln "
                   "(Näheres in der README unter „Befunde und Korrekturen“).")
        if fo["alone_proven"]:
            st.caption(f"Auf {len(fo['alone_proven'])} dieser Instanzen beweist der Löser allein das Optimum in der Zeit: dort ist kein Raum für Fix-and-Optimize.")
        st.caption(f"In {fo['local_opt']} der {fo['runs_with_windows']} Läufe mit Fenstern endete der Lauf im lokalen Optimum bezüglich der Fenster (alle Fenster bewiesen, keine Verbesserung): mehr Zeit hülfe dort nicht.")

# =============================================================================================================================================
st.markdown("---")
st.subheader("🔁 Wiederholbarkeit")
det = R.det_summary(t)
if det:
    cnt_same = sum(1 for v in det.values() if v["count_same"])
    st.markdown(
        f"Ein Einzelaufruf mit Knotengrenze (`mip_max_nodes`), gleichem `random_seed` und einem Thread liefert dasselbe. Die **ganze Schleife** wiederholt sich nur in der **zählenden Fassung** "
        f"(Knotengrenzen, feste Zahl Teil-MIPs, keine Wanduhr in einer Entscheidung): in {cnt_same} von {len(det)} gemessenen Instanzen kam in zwei getrennten Prozessen derselbe Fingerabdruck "
        "aus Zielwerten, Status, Knoten und Simplex-Iterationen. Die Zeit-Fassung (diese App) ist nicht wiederholbar. Gilt für diesen Rechner; andere Rechner und Betriebssysteme sind nicht geprüft."
    )
    st.dataframe([{"Instanz": k, "zählend: gleich in zwei Prozessen": "ja" if v["count_same"] else "nein", "Zeit-Fassung: Läufe": v["time_n"],
                   "Zeit-Fassung: verschiedene Knotenzahlen": len(v["time_nodes"]), "Zeit-Fassung: verschiedene Iterationszahlen": len(v["time_iters"])} for k, v in det.items()],
                 hide_index=True, width="stretch")

st.markdown("---")

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Der Inkumbent ist gut genug, dass Festhalten sinnvoll ist** | Ist er schwach, stimmen LP und Inkumbent in wenigen Binären überein; sind sie dagegen schon optimal, gibt es nichts zu verbessern (Nenner der Lücke null). | Stück „Primalheuristiken“: `primalheuristiken-demo` |
| **Das Optimum bleibt im Teilraum** | Festhalten und Local Branching können es abschneiden; das Teil-MIP ist nur im Teilraum optimal. Dann bleibt der Wert hinter dem Optimum, ohne dass das Verfahren es merkt. | Exakte Fixierung nach reduzierten Kosten (anderes Stück der Reihe) |
| **Das Zeitbudget reicht für das Verfahren** | Zu kurz: das Fixieren hat zu wenige Teil-MIPs, Fix-and-Optimize keinen vollständigen Durchgang. Das Vorzeichen des Vergleichs kann mit dem Budget kippen (siehe E1). | – |
| **Wenige Instanzen genügen** | Auf vier Instanzen sieht ein Verfahren besser aus als auf vierzehn (E3). | – |
| **Eine Löserversion** | Gemessen mit `highspy` 1.16.1; andere Versionen und Löser (Gurobi, CPLEX, SCIP) haben andere Heuristiken und können anders ausgehen. | – |
"""
)

st.markdown("---")

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    n_opt = {sp: sum(1 for i in TB.instances(t, sp) if t["bezug"][i]["art"] == "Optimum") for sp in C.FAMILIES}
    bez_txt = "; ".join(f"{ev.family_label(sp)}: {n_opt[sp]} von {len(TB.instances(t, sp))}" for sp in C.FAMILIES)
    tuned = t["meta"]["tuned"]
    st.markdown(
        f"""
**Annahmen**
* Alle Instanzen sind **erfunden** und vom eigenen Erzeuger (`fnl_generate.py`, SplitMix64 mit Zufalls-Seed) gebaut; sie sind kein Abbild einer echten Aufgabe.
* Gemessen mit `highspy` 1.16.1, **einem Thread**, Zeitgrenze {de(T_MAIN, 0)} s je Lauf, {REPS_MAIN} Wiederholungen (Zufalls-Seed des Lösers 1 bis {REPS_MAIN}), dieselben Instanzen für alle Verfahren.
* Das Fixieren läuft in der Standardfassung mit Vorlaufanteil {de(C.DEFAULT_FA, 1)} und Teil-MIP-Anteil {de(C.DEFAULT_SUB, 1)}; „abgestimmt“ ist der Satz fa {de(tuned['fa'], 1)}, sub {de(tuned['sub'], 1)}, gewählt auf getrennten Instanzen
  (Zufalls-Seeds 101 und 102), nicht auf den Messinstanzen.
* Die Wurzel-LP wird einmal gerechnet, nicht an jedem Knoten.

**Grenzen**
* Der Bezug der Lücke ist nur auf einem Teil der Instanzen das bewiesene Optimum ({bez_txt}), sonst der beste bekannte Wert; dann ist die Lücke eine Untergrenze der wahren Lücke.
* Beim Löser allein ist nur `mip_heuristic_effort` variiert (0,5 als eigene Zeile); Schnitte, Presolve und die Heuristikschalter nicht. Der Löser hat selbst RINS und RENS (`mip_heuristic_run_rins`, `mip_heuristic_run_rens`, im Quelltext von HiGHS 1.16.1 standardmäßig an); die Demo schaltet sie nicht ab.
* Eine Löserversion, ein Zeitbudget je Aufgabe, ein Rechner (Windows); Linux und andere Versionen sind nicht gemessen. Bei einem anderen Budget kann das Vorzeichen des Vergleichs kippen (E1, 5 s).
* Fix-and-Optimize nur auf einem Instanztyp (CLSP 60×24), nur Fenster 4 und 6. Ein Zufallskern gegen reduzierte Kosten (primal gegen dual) ist nicht gemessen.
* Der Zusammenhang zwischen schlechter Startlösung und dem Rückstand des Zufalls ist eine Korrelation, kein Ursachenbeweis.

**Bekannte Probleme und Unsicherheiten**
* Die Zeit-Fassung (diese App) hängt an der Wanduhr: dieselbe Einstellung liefert beim nächsten Lauf andere Zahlen. Die eingefrorenen Tabellen sind **eine** Messung; auf dem Messrechner liefen zeitweise andere Rechnungen mit.
* Matheuristiken beweisen nichts: kein Wert hier ist als Optimum bewiesen, außer wo der Löser auf dem Gesamtproblem „optimal“ meldet und `scipy.milp` denselben Wert nennt.
* Die Live-Läufe belegen Rechenzeit auf dem Rechner, auf dem die App läuft; wie lange sie dort dauern, ist nicht gemessen.
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stichprobenfalle-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein gemischt-ganzzahliges Programm und eine gute bekannte Lösung, der Inkumbent. Gesucht ist eine bessere Lösung, indem ein Teil der Binären auf die Werte des Inkumbenten festgehalten und der Rest neu gelöst wird. Gemessen wird die Lücke zu einem Bezugswert.

| Symbol | Bedeutung |
|---|---|
| $c$, $x$, $A$, $\ell$, $u$ | Kostenvektor, Variablen, Matrix der Nebenbedingungen, untere und obere Zeilengrenze |
| $B$, $x_j$ | Menge der Binären; Variable mit Nummer $j$ |
| $\bar x$, $x^{\mathrm{inc}}$ | Lösung der LP-Relaxation der Wurzel (ohne Ganzzahligkeit); Inkumbent, die beste bekannte zulässige Lösung |
| $F$ | Menge der festgehaltenen Binären: dort stimmen Inkumbent und LP-Lösung überein |
| $x^\star$, $d$, $n$, $q$ | eine Optimallösung des Ausgangsproblems; Zahl der Binären, in denen der Inkumbent von ihr abweicht; Zahl aller Binären; Zahl der zufällig festgehaltenen Binären (eine Zahl, nicht der Anteil des Reglers) |
| $P$, $\binom{n}{q}$ | Wahrscheinlichkeit, dass bei zufälliger Auswahl die Optimallösung im Teilproblem erreichbar bleibt; Binomialkoeffizient (Zahl der Möglichkeiten, $q$ aus $n$ auszuwählen) |
| $k$, Kugel | Radius beim Local Branching (höchster Hamming-Abstand der Binären zum Inkumbenten); Zahl der Belegungen innerhalb dieses Radius |
| $z$, $z^{\mathrm{ref}}$, $\bar z$ | Zielwert eines Laufs; Bezugswert (bewiesenes Optimum, sonst bester bekannter Wert); Mittel des Zielwerts über die Wiederholungen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/stichprobenfalle-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown("**Problem (allgemeine Form, keine Modelle der einzelnen Aufgabenfamilien).** Gemischt-ganzzahliges Programm, hier immer als Minimierung geschrieben (der Rucksack intern als negativer Gewinn):")
    st.markdown(r"$$\min\; c^\top x \quad\text{u.\,d.N.}\quad \ell \le A x \le u,\quad x_j \in \{0,1\}\; (j \in B),\quad x_j \in \mathbb{R}_{\ge 0}\; (j \notin B).$$")
    st.markdown("**Fixieren (RINS-artig).** Mit der LP-Relaxation $\\bar x$ der Wurzel und dem Inkumbenten $x^{\\mathrm{inc}}$ ist die Menge der festgehaltenen Binären")
    st.markdown(r"$$F = \{\, j \in B : \bar x_j = x^{\mathrm{inc}}_j \,\}, \qquad x_j = x^{\mathrm{inc}}_j \;\; (j \in F).$$")
    st.markdown("Zufälliges Fixieren wählt $F$ gleich groß zufällig. Eine Optimallösung $x^\\star$ des Ausgangsproblems bleibt in diesem Teilproblem zulässig genau dann, wenn $x^\\star_j = x^{\\mathrm{inc}}_j$ für alle $j \\in F$.")
    st.markdown("**Zufall: Wahrscheinlichkeit, dass die Optimallösung im Teilproblem erreichbar bleibt.** Weicht der Inkumbent in $d$ von $n$ Binären von einem eindeutigen $x^\\star$ ab und werden $q$ Binäre (eine Zahl, nicht der Anteil des Reglers) gleichverteilt ohne Zurücklegen zufällig gewählt, bleibt $x^\\star$ erreichbar, wenn keines der $d$ abweichenden gewählt wird:")
    st.markdown(r"$$P = \frac{\binom{n-d}{q}}{\binom{n}{q}}.$$")
    st.markdown("**Local Branching.** Mit $\\bar x$ als Referenzlösung des Inkumbenten und Radius $k$:")
    st.markdown(r"$$\sum_{j \in B:\, \bar x_j = 0} x_j \;+\; \sum_{j \in B:\, \bar x_j = 1} (1 - x_j) \;\le\; k, \qquad \bigl|\text{Kugel}\bigr| = \sum_{i=0}^{k} \binom{n}{i}.$$")
    st.markdown("**Lücke und Spanne.** Mit Bezugswert $z^{\\mathrm{ref}}$ und Zielwert $z$ der Minimierung (die Zeile „Bezug“ nennt, ob Optimum oder bester bekannter Wert):")
    st.markdown(r"$$\mathrm{Lücke} = \frac{z - z^{\mathrm{ref}}}{|z^{\mathrm{ref}}|}\cdot 100\,\%, \qquad \mathrm{Spanne} = \frac{\max z - \min z}{\bar z}\cdot 100\,\%.$$")
    st.markdown(
        "Differenzen zwischen Verfahren sind in **Prozentpunkten der Lücke** angegeben, der Standardfehler ist die Standardabweichung der gepaarten Differenzen je Instanz geteilt durch $\\sqrt{n}$; "
        "das Konfidenzintervall für Anteile ist das Wilson-Intervall."
    )
    st.markdown(
        """
**Gelesen.** Berthold, Primal Heuristics for Mixed Integer Programs, Diplomarbeit TU Berlin, 2006 (Abschnitte 4.1 und 4.2: Local Branching, RINS). Fischetti, Lodi, Salvagnin, Just MIP it! (Abschnitt 3.1: die Local-Branching-Zeile).
Helber, Sahling, A Fix-and-Optimize Approach for the Multi-Level Capacitated Lot Sizing Problem, Vorfassung als Diskussionspapier 393 der Universität Hannover, 2008 (Abschnitt 3; dort der mehrstufige Fall, hier der einstufige).

**Nur zitiert.** Danna, Rothberg, Le Pape, Exploring relaxation induced neighborhoods to improve MIP solutions, Mathematical Programming 102, 2005 (nach Berthold). Fischetti, Lodi, Local Branching, Mathematical Programming 98, 2003 (nach Fischetti u. a.).
Helber, Sahling, Zeitschriftenfassung in International Journal of Production Economics 123, 2010. Rothberg, An evolutionary algorithm for polishing mixed integer programming solutions, INFORMS Journal on Computing 19, 2007 (nach Berthold, der den ILOG-Bericht von 2005 beschreibt).

Die Messungen dieser Seite sind eigene.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html)."
)
