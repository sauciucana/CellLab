import numpy as np

# Reguli
def urmatorul_pas_voter(matrice):
    """Regula #11: Voter Model (0 = A, 1 = B)."""
    linii, coloane = matrice.shape
    noua = matrice.copy()

    for i in range(linii):
        for j in range(coloane):
            vecini_A = 0
            vecini_B = 0
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    if di == 0 and dj == 0:
                        continue
                    ni = (i + di) % linii
                    nj = (j + dj) % coloane
                    if matrice[ni, nj] == 0:
                        vecini_A += 1
                    else:
                        vecini_B += 1

            if vecini_A > vecini_B:
                noua[i, j] = 0
            elif vecini_B > vecini_A:
                noua[i, j] = 1

    return noua


def urmatorul_pas_crystal(matrice):
    """Regula #12: Crystal Growth (0 = EMPTY, 1 = CRYSTAL)."""
    linii, coloane = matrice.shape
    noua = matrice.copy()

    for i in range(linii):
        for j in range(coloane):
            if matrice[i, j] == 0: #verificam celulele goale
                vecini_cristal = 0
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        if di == 0 and dj == 0:
                            continue
                        ni = (i + di) % linii
                        nj = (j + dj) % coloane
                        if matrice[ni, nj] == 1:
                            vecini_cristal += 1

                if vecini_cristal == 1:
                    noua[i, j] = 1

    return noua

# Automatele
MODELE = {
    "voter": {
        "functie": urmatorul_pas_voter,
        "dim": 2,
        "prob": [0.50, 0.50],
        "fisier": "dataset_voter.npz",
    },
    "crystal": {
        "functie": urmatorul_pas_crystal,
        "dim": 2,
        "prob": [0.85, 0.15],
        "fisier": "dataset_crystal.npz",
    },
}

# Simulare
def simuleaza(matrice_start, n, regula_fn=urmatorul_pas_voter):
    """Generează lista tuturor iterațiilor: [G_0, G_1, ..., G_n]."""
    istoric = [matrice_start.copy()]
    curenta = matrice_start.copy()

    for _ in range(n):
        curenta = regula_fn(curenta)
        istoric.append(curenta)

    return istoric

def salveaza_stare(matrice, nume_fisier="stare_salvata.npy"):
    np.save(nume_fisier, matrice)

def incarca_stare(nume_fisier="stare_salvata.npy"):
    return np.load(nume_fisier)

# Cele 5 intrebari
# 1. Cum arată după n iterații: direct istoric[-1]

# 2. Ajunge într-o stare stabilă? (iterația t == iterația t-1)
def este_stabila(istoric):
    for t in range(1, len(istoric)):
        if np.array_equal(istoric[t], istoric[t - 1]):
            return True
    return False

# 3. Există o anumită configurație în șirul generat?
def exista_configuratie(istoric, tinta):
    for matrice in istoric:
        if np.array_equal(matrice, tinta):
            return True
    return False

# 4. Câte celule de un anumit tip (0 sau 1) există?
def numara_celule(matrice, tip):
    return int(np.sum(matrice == tip))

# 5. Există un ciclu? (iterația t == iterația t-k, cu k >= 2)
def exista_ciclu(istoric):
    for t in range(2, len(istoric)):
        for k in range(t - 1):
            if np.array_equal(istoric[t], istoric[k]):
                return True
    return False

#temporar
if __name__ == "__main__":
    test_matrice = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ])
    istoric = simuleaza(test_matrice, n=3, regula_fn=urmatorul_pas_crystal)
    print("Stare inițială:\n", istoric[0])
    print("Stare după 3 pași:\n", istoric[-1])
    print("Este stabilă?:", este_stabila(istoric))
    print("Are ciclu?:", exista_ciclu(istoric))
    print("Total cristale:", numara_celule(istoric[-1], 1))