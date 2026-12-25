import numpy as np
from engine import MODELE

nume_model = input(f"Alege modelul ({'/'.join(MODELE.keys())}): ").strip().lower()
if nume_model not in MODELE:
    raise ValueError(f"Model necunoscut! Alege dintre: {list(MODELE.keys())}")

config = MODELE[nume_model]
regula_fn = config["functie"]
dim = config["dim"]
prob = config["prob"]
fisier_iesire = config["fisier"]

stari = list(range(len(prob)))        # ex: [0, 1] pentru 2 stări, [0, 1, 2] pentru 3 stări
forma = 20 if dim == 1 else (10, 10)  # lungime 20 pentru 1D, matrice 10x10 pentru 2D

NR_MATRICI = 1500
X = []
Y = []

for _ in range(NR_MATRICI):
    stare_start = np.random.choice(stari, size=forma, p=prob)
    stare_dupa = regula_fn(stare_start)

    X.append(stare_start)
    Y.append(stare_dupa)

np.savez(fisier_iesire, X=np.array(X), Y=np.array(Y))
print(f"Gata! Am salvat {NR_MATRICI} de perechi ({dim}D, {len(stari)} stări) în {fisier_iesire}")