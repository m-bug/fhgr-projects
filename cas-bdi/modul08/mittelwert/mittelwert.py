"""
These: Verdienen Mitarbeitende mit Überstunden mehr oder weniger?
Ursache:  OverTime       (Yes / No)       -> kategorisch
Wirkung:  MonthlyIncome  (Monatslohn, $)  -> numerisch

Daten: IBM HR Analytics Employee Attrition & Performance (Kaggle, fiktive Daten)
source: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

Aufruf:  python mittelwert.py [pfad/zur/datei.csv]

-- Getting started
pip install pandas scipy matplotlib

"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, f_oneway

## alpha fuer signifikanz
ALPHA = 0.05
STANDARD_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"

## ordner oder file im aktuellen ordner
def get_file():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    if Path(STANDARD_NAME).exists():
        return Path(STANDARD_NAME)
    treffer = sorted(Path(".").glob("*Attrition*.csv"))
    if treffer:
        return treffer[0]
    sys.exit(
        "CSV-Datei nicht gefunden. Lade den IBM-HR-Datensatz (Kaggle: "
        "'IBM HR Analytics Employee Attrition & Performance') herunter und "
        f"lege '{STANDARD_NAME}' in diesen Ordner, oder gib den Pfad an:\n"
        "  python overtime_lohn.py pfad/zur/datei.csv"
    )


def load_dataset():
    df = pd.read_csv(get_file(),
                     usecols=["OverTime", "MonthlyIncome", "JobLevel"])
    df["overtime"] = df["OverTime"].map({"Yes": "ja", "No": "nein"})
    return df


def auswerten(df):
    g = df.groupby("overtime")["MonthlyIncome"]
    tab = g.agg(n="count", Mittelwert="mean", Median="median",
                Standardabw="std").round(1)
    print("\n=== Monatslohn nach Überstunden ===")
    print(tab)
    return tab


def teste(df):
    ja = df.loc[df["overtime"] == "ja", "MonthlyIncome"]
    nein = df.loc[df["overtime"] == "nein", "MonthlyIncome"]

    # Welch-t-Test (ohne Annahme gleicher Streuung), zweiseitig
    t_w, p_w = ttest_ind(ja, nein, equal_var=False, alternative="two-sided")
    # Klassischer t-Test (gleiche Streuung angenommen, wie in Excel)
    t_s, p_s = ttest_ind(ja, nein, equal_var=True, alternative="two-sided")
    # ANOVA: bei zwei Gruppen identischer p-Wert wie der klassische t-Test
    f, p_a = f_oneway(ja, nein)

    diff = ja.mean() - nein.mean()
    print("\n=== Tests ===")
    print(f"Differenz der Mittelwerte (ja - nein): {diff:,.0f} $ "
          f"({diff / nein.mean() * 100:+.1f} %)")
    print(f"Welch-t-Test:       t = {t_w:.2f}, p = {p_w:.4f} ({p_w * 100:.2f} %)")
    print(f"Klassischer t-Test: t = {t_s:.2f}, p = {p_s:.4f} ({p_s * 100:.2f} %)")
    print(f"ANOVA:              F = {f:.2f}, p = {p_a:.4f} ({p_a * 100:.2f} %)"
          f"   (F = t^2: {t_s ** 2:.2f})")
    if p_w < ALPHA:
        richtung = "mehr" if diff > 0 else "weniger"
        print(f"Der Unterschied ist signifikant (p < 5 %): Mitarbeitende mit "
              f"Überstunden verdienen im Schnitt {richtung}.")
    else:
        print("Der Unterschied ist nicht signifikant (p >= 5 %), "
              "d.h. er kann Zufall sein.")
    return p_w

## stoervariablen test:
## CHECK, ob die Stufe im Unternehmen (JobLevel) das Bild verändert.
def stoervariable(df):
    print("\n=== Störvariable: JobLevel ===")
    anteil = (df.groupby("JobLevel")["overtime"]
                .apply(lambda s: (s == "ja").mean() * 100).round(1))
    print("Anteil mit Überstunden pro Stufe (%):")
    print(anteil.to_string())

    mw = (df.pivot_table(index="JobLevel", columns="overtime",
                         values="MonthlyIncome", aggfunc="mean").round(0))
    print("\nMittlerer Monatslohn pro Stufe ($):")
    print(mw.to_string())

    print("\nWelch-t-Test innerhalb jeder Stufe:")
    for stufe, teil in df.groupby("JobLevel"):
        ja = teil.loc[teil["overtime"] == "ja", "MonthlyIncome"]
        nein = teil.loc[teil["overtime"] == "nein", "MonthlyIncome"]
        if len(ja) < 2 or len(nein) < 2:
            print(f"  Stufe {stufe}: zu wenige Daten")
            continue
        _, p = ttest_ind(ja, nein, equal_var=False)
        print(f"  Stufe {stufe}: p = {p:.4f} ({p * 100:.2f} %)")
    return mw


def grafik_gesamt(df, p, dateiname):
    gruppen = ["nein", "ja"]
    daten = [df.loc[df["overtime"] == g, "MonthlyIncome"] for g in gruppen]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(daten, tick_labels=["ohne Überstunden", "mit Überstunden"],
               showmeans=True, patch_artist=True,
               boxprops=dict(facecolor="#d9d6f2"),
               medianprops=dict(color="#4c3fb1"),
               meanprops=dict(marker="D", markerfacecolor="white",
                              markeredgecolor="#4c3fb1"))
    for i, d in enumerate(daten, start=1):
        ax.text(i, d.max() * 1.02, f"Mittel: {d.mean():,.0f} $",
                ha="center", fontsize=9)
    ax.set_ylabel("Monatslohn ($)")
    ax.set_title(f"Monatslohn nach Überstunden (p = {p:.4f})")
    fig.tight_layout()
    fig.savefig(dateiname, dpi=200)
    print(f"Grafik gespeichert: {dateiname}")


def grafik_stufen(mw, dateiname):
    fig, ax = plt.subplots(figsize=(5, 4))
    mw[["nein", "ja"]].plot(kind="bar", ax=ax, rot=0,
                            color=["#c8c8c8", "#4c3fb1"])
    ax.set_xlabel("Stufe im Unternehmen (JobLevel)")
    ax.set_ylabel("Mittlerer Monatslohn ($)")
    ax.set_title("Monatslohn nach Stufe und Überstunden")
    ax.legend(["ohne Überstunden", "mit Überstunden"])
    fig.tight_layout()
    fig.savefig(dateiname, dpi=200)
    print(f"Grafik gespeichert: {dateiname}")


if __name__ == "__main__":
    df = load_dataset()
    auswerten(df)
    p = teste(df)
    grafik_gesamt(df, p, "m08_02_ueberstunden_lohn.png")
    mw = stoervariable(df)
    grafik_stufen(mw, "m08_02_ueberstunden_stufen.png")