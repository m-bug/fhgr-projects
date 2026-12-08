"""
data source: https://support.minitab.com/en-us/datasets/control-charts-data-sets/ice-cream-fill-weight-data/
- data IceCreamFillWeight.MWX, am besten im gleichen Ordner wie dieses Script ablegen.

-- GETTING STARTED:
pip install numpy pandas matplotlib

synopsis:  python m07_03_qualitaet.py [data.MWX | data.csv]

"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Static data
SOLL = 1150.0               # Sollgewicht (g) --> CL, SOURCE: von Minitab-Seite
SIGMA = 8.6                 # Streuung (g) --> Standardabweichung, SOURCE: von Minitab-Seite
LSL, USL = 1100.0, 1200.0   # Toleranzgrenzen des Produkts (g)
Z = 3                       # Six-Sigma Control-Grenzen: +/- 3 Sigma (99.73 %) --> https://www.6sigma.us/process-improvement/control-charts-six-sigma-ultimate-guide/
STREAK = 7                    # Alarrm bei sieben Punkte in Folge über oder unterhalb von CL

BLAU, ROT, ORANGE, GRAU = "#1f6fb4", "#c0392b", "#e08a00", "#8a8a8a"


# 1) Daten laden
def lade_daten(pfad):
    """Liest die Füllgewichte aus einer .MWX- (ZIP mit JSON) oder .csv-data."""
    pfad = Path(pfad)
    if pfad.suffix.lower() == ".csv":
        werte = pd.read_csv(pfad).iloc[:, 0].to_numpy(float)
    else:
        with zipfile.ZipFile(pfad) as z:
            blatt = json.loads(z.read("/sheets/0/sheet.json"))
        spalte = blatt["Data"]["Columns"][0]["WorksheetVarBody"]
        werte = np.array(spalte["VarData"]["VarDataBody"]["NumericData"], float)
    return pd.DataFrame({"Nr": np.arange(1, len(werte) + 1), "Gewicht": werte})


data = sys.argv[1] if len(sys.argv) > 1 else "IceCreamFillWeight.MWX"
df = lade_daten(data)
x = df["Gewicht"].to_numpy()
n = len(x)
mittel = x.mean()
print(f"Daten: {n} Füllgewichte aus {data}")
print(f"Mittel {mittel:.1f} g (Soll {SOLL:.0f} g): {mittel - SOLL:+.1f} g = {mittel / SOLL - 1:+.1%}")

# 2) Control-Grenzen
# Formeln aus der Vorlesung
# UCL = Soll + 3 * Sigma, LCL = Soll - 3 * Sigma (Einzelwerte, Teilen durch Wurzel n fallt weg), tbd doku
CL = SOLL
UCL = SOLL + Z * SIGMA
LCL = SOLL - Z * SIGMA
print(f"CL {CL:.0f} g, UCL {UCL:.1f} g, LCL {LCL:.1f} g")

# 3) Prüfen
out = (x > UCL) | (x < LCL)

# Sieben Punkte in Folge auf derselben Seite der Mittellinie
seite = np.sign(x - CL)
STREAK = np.zeros(n, bool)
c = 0 # counter serie
for i in range(n):
    c = c + 1 if i > 0 and seite[i] == seite[i - 1] and seite[i] != 0 else 1
    if c >= STREAK:
        STREAK[i] = True                         # Alarm ab dem 7. Punkt der Serie
STREAK &= ~out

print(f"out UCL/LCL: {out.sum()} von {n} "
      f"(über UCL: {(x > UCL).sum()}, unter LCL: {(x < LCL).sum()})")
print(f"Alarmpunkte der {STREAK}-Punkte-Regel (ab dem {STREAK}. Punkt einer Serie, ohne die out): {STREAK.sum()}")
print(f"out der Toleranz {LSL:.0f} bis {USL:.0f} g: {((x < LSL) | (x > USL)).sum()}")

# ---------------------------------------------------------------- 4) Control Chart
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(df["Nr"], x, "-", color=BLAU, lw=1, zorder=2)
ax.plot(df["Nr"], x, "o", color=BLAU, ms=3, zorder=3)
ax.plot(df["Nr"][STREAK], x[STREAK], "o", color=ORANGE, ms=5, zorder=4,
        label=f"{STREAK} Punkte in Folge auf einer Seite der CL")
ax.plot(df["Nr"][out], x[out], "X", color=ROT, ms=8, mec="white", zorder=5,
        label="out UCL / LCL")
ax.axhline(CL, color="black", lw=1)
ax.axhline(UCL, color=ROT, lw=1, ls="--")
ax.axhline(LCL, color=ROT, lw=1, ls="--")
for wert, name, va in ((UCL, "UCL", "bottom"), (CL, "CL (Soll)", "bottom"), (LCL, "LCL", "top")):
    ax.text(n + 1, wert, f"{name} {wert:.0f}", va=va, fontsize=8)
ax.set_xlim(0, n + 16)
ax.set_ylim(1118, 1196)
ax.set_xlabel("Packung Nr.")
ax.set_ylabel("Füllgewicht (g)")
ax.set_title("Control Chart: Prozess ausser Kontrolle", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("m07_03_kontrollkarte.png", dpi=200)