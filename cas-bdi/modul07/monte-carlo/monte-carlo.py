import numpy as np
import matplotlib.pyplot as plt

# source: https://medium.com/@whystudying/monte-carlo-simulation-with-python-13e09731d500

## GETTING STARTED:
# pip install numpy matplotlib

# Zufallswert Generation mit Seed (42): Bei jedem Ausführen gleiche Simulation
rng = np.random.default_rng(42)
n = 10_000  # Anzahl MONTE CARLO Simulationen pro Umsteigezeit (Paar aus Verspätung Zug + Umsteigezeit)

# Annahmen (alpha, beta bestimmen die Form der Verteilung)
# verspätung: range = 0-15 min, gehzeit: range = 2-6 min
verspaetung = lambda n: 15 * rng.beta(1.5, 6, n)
gehzeit     = lambda n: 2 + 4 * rng.beta(2, 2, n)

# testet: von 1 bis und mit 12 minuten umsteigzeit
umsteigezeiten = np.arange(1, 13)
p_anschluss = []
for x in umsteigezeiten:
    total = verspaetung(n) + gehzeit(n)
    p_anschluss.append((total <= x).mean()) #Anschlussicherheit z.b. 92% als dezimal --> 0,92

p_anschluss = np.array(p_anschluss)
ziel = umsteigezeiten[np.argmax(p_anschluss >= 0.95)] # get minimum als ziel
print(f"Mindestens {ziel} Minuten Umsteigezeit für 95 % Anschlusssicherheit")

plt.plot(umsteigezeiten, p_anschluss * 100, marker="o")
plt.axhline(95, color="red", linestyle="--", label="Ziel: 95 %")
plt.xlabel("Geplante Umsteigezeit (Minuten)")
plt.ylabel("Anschluss erreicht (%)")
plt.legend()
plt.show()
plt.savefig("m07_01_monte_carlo.png", dpi=200)