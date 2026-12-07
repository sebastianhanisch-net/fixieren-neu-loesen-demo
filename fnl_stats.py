"""Kennzahlen des Vergleichs, alle als reine Funktionen (die App, die Tests und der Erzeuger der Tabellen benutzen dieselben).

Konventionen (Plan, Abschnitt „Modell und Konvention“):
* **Lücke** = (Wert − Bezug)/|Bezug| in Prozent. Bezug = bewiesenes Optimum (Löser und zweites Verfahren gleich), sonst bester bekannter Wert.
* Differenzen zweier Verfahren stehen in **Prozentpunkten der Lücke**; „besser“ heißt eine Differenz von mehr als `TOL_GLEICH` Punkten unter null.
* **Spanne** = (Maximum − Minimum)/|Mittel| des **Zielwerts** (nicht der Lücke) über die Wiederholungen, in Prozent.
* **Standardfehler** = Standardabweichung der gepaarten Instanzdifferenzen / Wurzel(n)."""

from __future__ import annotations

import math

TOL_GLEICH = 5e-4      # Prozentpunkte: kleinere Unterschiede der Lücke gelten als gleich


def gap_pct(obj: float, bezug: float) -> float:
    """Lücke in Prozent des Betrags des Bezugs; Bezug 0: 0 bei gleichem Wert, sonst unendlich."""
    if bezug == 0:
        return 0.0 if obj == 0 else math.inf
    return 100.0 * (obj - bezug) / abs(bezug)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def std(xs, ddof: int = 1) -> float:
    xs = list(xs)
    if len(xs) <= ddof:
        return math.nan
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def se_mean(xs) -> float:
    """Standardfehler des Mittels (Standardabweichung mit n−1, geteilt durch Wurzel n); für gepaarte Differenzen."""
    xs = list(xs)
    return std(xs) / math.sqrt(len(xs)) if len(xs) > 1 else math.nan


def count_bgs(diffs, tol: float = TOL_GLEICH) -> tuple[int, int, int]:
    """(besser, gleich, schlechter) für Differenzen „anderes Verfahren minus Bezugsverfahren“ der Lücke: negativ = besser."""
    diffs = list(diffs)
    return (sum(d < -tol for d in diffs), sum(abs(d) <= tol for d in diffs), sum(d > tol for d in diffs))


def spanne_pct(objs) -> float:
    """(max − min)/|Mittel| des Zielwerts über die Wiederholungen in Prozent."""
    objs = list(objs)
    mu = abs(mean(objs))
    return 0.0 if mu == 0 else 100.0 * (max(objs) - min(objs)) / mu


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson-Intervall (95 %) für den Anteil k von n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def rank(xs) -> list[float]:
    """Ränge mit mittleren Rängen bei Gleichstand (1 = kleinster)."""
    xs = list(xs)
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(xs, ys) -> float:
    """Rangkorrelation (Pearson auf den mittleren Rängen); nan bei weniger als zwei Paaren oder konstanter Reihe."""
    rx, ry = rank(xs), rank(ys)
    n = len(rx)
    if n < 2:
        return math.nan
    mx, my = mean(rx), mean(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return math.nan
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def paired(gap_a: dict, gap_b: dict, insts) -> dict:
    """Gepaarter Vergleich auf den Instanzen `insts`: `gap_a`, `gap_b` bilden Instanzname → Lücke (in %) ab. Differenz = b − a (negativ: b besser).
    Rückgabe: Zählung besser/gleich/schlechter, mittlere Differenz, Standardfehler, n."""
    d = [gap_b[i] - gap_a[i] for i in insts]
    b, g, s = count_bgs(d)
    return {"better": b, "same": g, "worse": s, "mean": mean(d), "se": se_mean(d), "n": len(d)}
