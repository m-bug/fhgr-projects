"""
Hypothese: "Am Wochenende wird häufiger gekauft."

Daten: Online Shoppers Purchasing Intention Dataset, 12'330 Sitzungen eines Onlineshops
Ursache:  Weekend  (Wochenende / Werktag)
Wirkung:  Revenue  (Kauf ja / nein)
source: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

Aufruf:  python weeknd_kauf.py

-- Getting started
pip install pandas scipy matplotlib ucimlrepo

"""

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, fisher_exact

## alpha fuer signifikanz
ALPHA = 0.05

## random seed
SEED = 123

## fetch from uci import
def load_data():
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=468)
        df = ds.data.features[["Weekend"]].copy()
        df["Revenue"] = ds.data.targets["Revenue"]
    except Exception:
        df = pd.read_csv("online_shoppers_intention.csv",
                         usecols=["Weekend", "Revenue"])

    df["Zeitpunkt"] = df["Weekend"].astype(bool).map(
        {True: "Wochenende", False: "Werktag"})
    df["Kauf"] = df["Revenue"].astype(bool).map({True: "ja", False: "nein"})
    return df[["Zeitpunkt", "Kauf"]]

## Zeilen = Ursache, Spalten = Wirkung (feste Reihenfolge).
def vierfeldertafel(df):
    tab = pd.crosstab(df["Zeitpunkt"], df["Kauf"])
    return tab.reindex(index=["Wochenende", "Werktag"], columns=["ja", "nein"])

## Wählt den Test nach der Regel aus dem Skript und gibt (Name, p) zurück.
# spurce: https://www.geeksforgeeks.org/python/python-pearsons-chi-square-test/
def teste(tab):
    if tab.values.min() > 5:
        # correction=False: klassischer Chi-Quadrat-Test wie in im Excel von der lektion
        _, p, _, _ = chi2_contingency(tab, correction=False)
        return "Chi-Quadrat-Test", p
    _, p = fisher_exact(tab)
    return "Fisher Exact Test", p


def auswerten(tab, titel):
    quote = tab["ja"] / tab.sum(axis=1) * 100
    name, p = teste(tab)

    print(f"\n=== {titel} ===")
    print(tab)
    print(f"\nKaufquote Wochenende: {quote['Wochenende']:.1f} %")
    print(f"Kaufquote Werktag:    {quote['Werktag']:.1f} %")
    print(f"Test: {name}, p-Wert = {p:.4f} ({p * 100:.2f} %)")
    if p < ALPHA:
        print("Der Unterschied ist statistisch signifikant (p < 5 %).")
    else:
        print("Der Unterschied ist nicht signifikant (p >= 5 %), "
              "d.h. er kann Zufall sein.")
    return quote, p

## Gestapelte Säulen in Prozent: Kauf ja / nein
def grafik(quote, p, dateiname):
    ja = quote
    nein = 100 - quote
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(ja.index, nein, label="kein Kauf", color="#c8c8c8")
    ax.bar(ja.index, ja, bottom=nein, label="Kauf", color="#4c3fb1")
    for i, zeit in enumerate(ja.index):
        ax.text(i, nein[zeit] + ja[zeit] / 2, f"{ja[zeit]:.1f} %",
                ha="center", va="center", color="white", fontsize=10)
    ax.set_ylabel("Anteil der Sitzungen (%)")
    ax.set_title(f"Kaufquote nach Zeitpunkt (p = {p:.4f})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(dateiname, dpi=200)
    print(f"Grafik gespeichert: {dateiname}")


if __name__ == "__main__":
    df = load_data()

    # 1) Alle Sitzungen
    tab = vierfeldertafel(df)
    quote, p = auswerten(tab, f"Alle Sitzungen (n = {len(df)})")
    grafik(quote, p, "m08_01_wochenende_kauf.png")

    # 2) Kleine Zufallsstichprobe: zeigt, wann der Fisher-Test nötig wird
    sample = df.sample(n=40, random_state=SEED)
    auswerten(vierfeldertafel(sample), "Zufallsstichprobe (n = 40)")