"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets (Festhalten und neu lösen)."""

# Aufgabenfamilien der Hauptmessung (eingefroren): Name -> Anzeige. Erfundene Daten, jeweils mit demselben Erzeuger und Zufalls-Seed erzeugt.
FAMILIES = ("CFLP40x200", "CFLP25x120", "GAP10x150", "MKP100x5")
FAMILY_LABEL = {
    "CFLP40x200": "Standortplanung CFLP, 40 Standorte × 200 Kunden",
    "CFLP25x120": "Standortplanung CFLP, 25 Standorte × 120 Kunden",
    "GAP10x150": "Zuordnung GAP, 10 Maschinen × 150 Aufträge",
    "MKP100x5": "Mehrdimensionaler Rucksack MKP, 100 Gegenstände × 5 Nebenbedingungen",
}
FAM_MIN, FAM_MAX, DEFAULT_FAM = 0, len(FAMILIES) - 1, 0
INST_MIN, INST_MAX, DEFAULT_INST = 1, 14, 5        # Position der Instanz in der Familie (nach Zufalls-Seed sortiert); 5 = Zufalls-Seed 21 von CFLP 40×200
LIVE_T_MIN, LIVE_T_MAX, DEFAULT_LIVE_T = 2, 10, 5   # Zeitgrenze je Lauf in Sekunden (Live-Lauf)
LIVE_REPS_MIN, LIVE_REPS_MAX, DEFAULT_LIVE_REPS = 1, 3, 3
LIVE_BUDGET_S = 60                                  # so viele Sekunden Rechenzeit darf ein Live-Lauf höchstens belegen

Q_MIN, Q_MAX, DEFAULT_Q = 5, 99, 50                 # E2: festgehaltener Anteil der Binären in Prozent
KS_SEED_MIN, KS_SEED_MAX, DEFAULT_KS_SEED = 1, 30, 3  # E0/E2: Zufalls-Seed des Rucksacks mit 12 Gegenständen (1: trifft, 3: schneidet ab, 8: erschöpft)
N_SAMPLE_MIN, N_SAMPLE_MAX, DEFAULT_N_SAMPLE = 3, 14, 4   # E3: Zahl der gezogenen Instanzen
DRAW_SEED_MAX, DEFAULT_DRAW_SEED = 999999, 7
FA_OPTIONS, SUB_OPTIONS = (0.2, 0.3, 0.5), (0.1, 0.2, 0.4)   # E4: Vorlaufanteil und Teil-MIP-Zeitanteil
DEFAULT_FA, DEFAULT_SUB = 0.3, 0.2
LB_INST_MIN, LB_INST_MAX, DEFAULT_LB_INST = 1, 12, 1  # E5: Instanz (nach Name sortiert, nur Instanzen mit Lücke und bewiesenem Optimum)
LB_K_OPTIONS, DEFAULT_LB_K = (2, 5, 10, 20, 40, 80, 160), 20
FO_W_OPTIONS, DEFAULT_FO_W = (4, 6), 6

COLOR_FIX_IN = "#2F6B65"       # festgehalten, im Rucksack
COLOR_FIX_OUT = "#7a7a7a"      # festgehalten, draußen
COLOR_FREE = "#e8a33d"         # frei
COLOR_SELECTED = "#c0392b"
COLOR_BETTER = "#2F6B65"
COLOR_WORSE = "#b5651d"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"

STANDARD = "Standardfall: Standortplanung 40×200"
PRESETS = {
    STANDARD: {"fam": 0, "inst": DEFAULT_INST, "T": 5, "reps": 3, "q": DEFAULT_Q, "ks": DEFAULT_KS_SEED, "n_sample": DEFAULT_N_SAMPLE, "draw": DEFAULT_DRAW_SEED,
               "fa": DEFAULT_FA, "sub": DEFAULT_SUB, "lb_inst": DEFAULT_LB_INST, "lb_k": DEFAULT_LB_K, "lb_warm": True, "fo_w": DEFAULT_FO_W},
    "Kleinere Familie: Standortplanung 25×120": {"fam": 1, "inst": DEFAULT_INST, "T": 5, "reps": 3, "q": DEFAULT_Q, "ks": DEFAULT_KS_SEED, "n_sample": DEFAULT_N_SAMPLE,
                                                 "draw": DEFAULT_DRAW_SEED, "fa": DEFAULT_FA, "sub": DEFAULT_SUB, "lb_inst": DEFAULT_LB_INST, "lb_k": DEFAULT_LB_K,
                                                 "lb_warm": True, "fo_w": DEFAULT_FO_W},
    "Der Löser ist schon gut: Zuordnung GAP": {"fam": 2, "inst": 2, "T": 3, "reps": 2, "q": DEFAULT_Q, "ks": DEFAULT_KS_SEED, "n_sample": DEFAULT_N_SAMPLE,
                                               "draw": DEFAULT_DRAW_SEED, "fa": DEFAULT_FA, "sub": DEFAULT_SUB, "lb_inst": DEFAULT_LB_INST, "lb_k": DEFAULT_LB_K,
                                               "lb_warm": True, "fo_w": DEFAULT_FO_W},
    "Stichprobenfalle: nur vier Instanzen": {"fam": 0, "inst": DEFAULT_INST, "T": 5, "reps": 3, "q": DEFAULT_Q, "ks": DEFAULT_KS_SEED, "n_sample": 4,
                                             "draw": 1, "fa": DEFAULT_FA, "sub": DEFAULT_SUB, "lb_inst": DEFAULT_LB_INST, "lb_k": DEFAULT_LB_K,
                                             "lb_warm": True, "fo_w": DEFAULT_FO_W},
    "Local Branching: großer Radius": {"fam": 0, "inst": DEFAULT_INST, "T": 5, "reps": 3, "q": DEFAULT_Q, "ks": DEFAULT_KS_SEED, "n_sample": DEFAULT_N_SAMPLE,
                                       "draw": DEFAULT_DRAW_SEED, "fa": DEFAULT_FA, "sub": DEFAULT_SUB, "lb_inst": DEFAULT_LB_INST, "lb_k": 160, "lb_warm": True,
                                       "fo_w": DEFAULT_FO_W},
    "Rucksack: das Festhalten schneidet ab": {"fam": 0, "inst": DEFAULT_INST, "T": 5, "reps": 3, "q": 70, "ks": 3, "n_sample": DEFAULT_N_SAMPLE,
                                              "draw": DEFAULT_DRAW_SEED, "fa": DEFAULT_FA, "sub": DEFAULT_SUB, "lb_inst": DEFAULT_LB_INST, "lb_k": DEFAULT_LB_K,
                                              "lb_warm": True, "fo_w": 4},
}
PRESET_HELP = {
    STANDARD: "Erfundene Instanz mit 40 Standorten und 200 Kunden, die größte Familie: hier streut das Fixieren weniger als der Löser allein, und zufälliges Fixieren ist deutlich schlechter.",
    "Kleinere Familie: Standortplanung 25×120": "Dieselbe Aufgabenart kleiner: hier ist zufälliges Fixieren nicht vom RINS-artigen zu unterscheiden, und das Fixieren streut nicht weniger als der Löser allein.",
    "Der Löser ist schon gut: Zuordnung GAP": "Zuordnung von 150 Aufträgen auf 10 Maschinen: die mittlere Lücke des Lösers allein liegt unter 0,1 %, es bleibt kaum Raum für das Fixieren.",
    "Stichprobenfalle: nur vier Instanzen": "Zieht nur vier der 14 gemessenen Instanzen: ein Vergleich auf so wenigen kann täuschen.",
    "Local Branching: großer Radius": "Radius 160 statt 20: die Kugel um den Inkumbenten wird riesig, das Teil-MIP schwer.",
    "Rucksack: das Festhalten schneidet ab": "Rucksack mit Zufalls-Seed 3: das Teil-MIP verbessert, schneidet das Optimum aber ab; Fenster 4 im Fix-and-Optimize.",
}
