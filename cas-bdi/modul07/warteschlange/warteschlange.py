"""
Idee: Kunden kommen zufällig an (Poisson-Prozess, Rate lambda) und werden
zufällig lange bedient (Exponentialverteilung, Rate mu). Ich simuliere jeden
Kunden einzeln (Ereignis-Simulation) und vergleichen mit der exakten Formel
für ein M/M/c-System (Erlang-C).

-- GETTING STARTED:
pip install numpy matplotlib

"""
import heapq
from math import factorial, exp

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# ---------------------------------------------------------------- Annahmen
LAM = 30.0      # Ankunftsrate: 30 Kunden pro Stunde (alle 2 Minuten einer)
MU = 40.0       # Bedienrate: 40 Kunden pro Stunde (im Schnitt 1.5 Minuten)
N_KUNDEN = 400_000   # simulierte Kunden pro Lauf
WARMUP = 5_000       # Anlaufphase, die nicht ausgewertet wird
ZIEL_MIN = 5.0       # "lange" Wartezeit: mehr als 5 Minuten


# ---------------------------------------------------------------- Formel
# source: https://medium.com/@hamza.ensmm/basic-queueing-theory-using-python-db351c1a5164
def mmc_formel(lam, mu, c):
    """Exakte Kennzahlen eines M/M/c-Systems (Erlang-C).
    Rückgabe: Auslastung rho, Ø Wartezeit Wq (Minuten), P(Wartezeit > 5 min)."""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return rho, np.inf, 1.0
    s = sum(a**k / factorial(k) for k in range(c))
    top = a**c / (factorial(c) * (1 - rho))
    p_warten = top / (s + top)                       # Erlang-C: muss man warten?
    wq = p_warten / (c * mu - lam) * 60              # Minuten
    p_gt = p_warten * exp(-(c * mu - lam) * ZIEL_MIN / 60)
    return rho, wq, p_gt


# ---------------------------------------------------------------- Simulation
# source: mit Google Gemini
def simuliere(lam, mu, c, n=N_KUNDEN):
    """Simuliert n Kunden (FIFO) und gibt alle Wartezeiten in Minuten zurück."""
    zwischen = rng.exponential(60 / lam, n)      # Zeit zwischen Ankünften (min)
    bedien = rng.exponential(60 / mu, n)         # Bedienzeiten (min)
    ankunft = np.cumsum(zwischen)

    frei = [0.0] * c                             # Zeitpunkt, ab dem Schalter frei
    heapq.heapify(frei)
    warte = np.empty(n)
    for i in range(n):
        t_frei = heapq.heappop(frei)             # Schalter, der zuerst frei wird
        start = max(ankunft[i], t_frei)
        warte[i] = start - ankunft[i]
        heapq.heappush(frei, start + bedien[i])
    return warte[WARMUP:]


if __name__ == "__main__":
    # ---- 1) Vergleich Anzahl Schalter (lambda = 30, mu = 40)
    print(f"lambda = {LAM:.0f}/h, mu = {MU:.0f}/h\n")
    print("Schalter | Auslastung | Ø Wartezeit Sim | Ø Wartezeit Formel | "
          "Kunden > 5 min Sim | Formel")
    sim_c, form_c, anteil_c = {}, {}, {}
    for c in (1, 2, 3):
        w = simuliere(LAM, MU, c)
        rho, wq, p_gt = mmc_formel(LAM, MU, c)
        sim_c[c], form_c[c], anteil_c[c] = w.mean(), wq, (w > ZIEL_MIN).mean()
        print(f"{c:8d} | {rho:9.0%} | {w.mean():13.2f} min | {wq:16.2f} min | "
              f"{(w > ZIEL_MIN).mean():17.1%} | {p_gt:.1%}")

    # ---- 2) Sensitivität: 1 Schalter, steigende Ankunftsrate
    lams = [20, 24, 28, 30, 32, 34, 36, 38]
    sim_l, form_l = [], []
    print("\nSensitivität (1 Schalter):")
    for lam in lams:
        w = simuliere(lam, MU, 1, n=2_000_000)   # lange Läufe: nahe der Kapazität schwankt es stark
        wq = mmc_formel(lam, MU, 1)[1]
        sim_l.append(w.mean()); form_l.append(wq)
        print(f"lambda = {lam:2d}/h: Sim {w.mean():5.1f} min, Formel {wq:5.1f} min")

    # ---- Grafik 1: Wartezeit nach Anzahl Schalter (Simulation vs. Formel)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(3)
    ax.bar(x - 0.2, [sim_c[c] for c in (1, 2, 3)], 0.4, label="Simulation")
    ax.bar(x + 0.2, [form_c[c] for c in (1, 2, 3)], 0.4, label="Formel (M/M/c)")
    for xi, c in zip(x, (1, 2, 3)):
        ax.text(xi - 0.2, sim_c[c] + 0.08, f"{sim_c[c]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["1 Schalter", "2 Schalter", "3 Schalter"])
    ax.set_ylabel("Ø Wartezeit (Minuten)")
    ax.set_title("Wartezeit nach Anzahl Schalter (λ = 30/h, μ = 40/h)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("m07_02_schalter_plot.png", dpi=200)

    # ---- Grafik 2: Sensitivität auf die Ankunftsrate
    fig, ax = plt.subplots(figsize=(6, 4))
    fein = np.linspace(20, 38, 100)
    ax.plot(fein, [mmc_formel(l, MU, 1)[1] for l in fein], "-", label="Formel (M/M/1)")
    ax.plot(lams, sim_l, "o", label="Simulation")
    ax.axvline(MU, color="red", linestyle="--", label="Kapazität μ = 40/h")
    ax.set_xlabel("Ankunftsrate λ (Kunden pro Stunde)")
    ax.set_ylabel("Ø Wartezeit (Minuten)")
    ax.set_title("1 Schalter: Wartezeit steigt stark mit λ")
    ax.legend()
    fig.tight_layout()
    fig.savefig("m07_02_sensitivitaet.png", dpi=200)
