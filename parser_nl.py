import re #regular expresions
import numpy as np
from engine import MODELE, simuleaza, este_stabila, exista_ciclu, numara_celule

def parseaza_descriere(text):
    #Primeste o descriere în limbaj natural și returnează un dictionar
    text_mic = text.lower()

    # 1. Identificam automatul celular
    model_ales = None
    cuvinte_cheie = {
        "voter": ["voter", "vot", "majoritate"],
        "crystal": ["crystal", "cristal", "cristale"],
    }

    for nume_model, sinonime in cuvinte_cheie.items():
        if any(cuv in text_mic for cuv in sinonime):
            model_ales = nume_model
            break

    if model_ales is None:
        return {
            "valid": False,
            "eroare": f"Nu am recunoscut automatul. Modele disponibile: {list(MODELE.keys())}"
        }

    # 2. Extragem dimensiunea matricei
    match_dim = re.search(r"(\d+)\s*[xX*]\s*(\d+)", text_mic)
    if match_dim:
        linii, coloane = int(match_dim.group(1)), int(match_dim.group(2))
    else:
        linii, coloane = 10, 10  # valoare implicita

    # 3. Extragem numarul de iteratii 
    match_pasi = re.search(r"(\d+)\s*(?:de\s*)?(?:pasi|pași|generatii|generații|iteratii|iterații|steps)", text_mic)
    if not match_pasi:
        match_pasi = re.search(r"n\s*=\s*(\d+)", text_mic)
    pasi = int(match_pasi.group(1)) if match_pasi else 10

    # 4. Extragem probabilitatea starii 1 dacă este mentionata
    prob = MODELE[model_ales]["prob"].copy()
    match_procent = re.search(r"(\d+(?:\.\d+)?)\s*%", text_mic)
    if match_procent:
        p1 = float(match_procent.group(1)) / 100.0
        if 0 <= p1 <= 1 and len(prob) == 2:
            prob = [round(1 - p1, 4), round(p1, 4)] #maxim 4 zecimale

    return {
        "valid": True,
        "model": model_ales,
        "linii": linii,
        "coloane": coloane,
        "pasi": pasi,
        "prob": prob,
    }


def ruleaza_din_text(text):
    print(f"\nText primit: \"{text}\"")
    rezultat = parseaza_descriere(text)

    if not rezultat["valid"]:
        print("EROARE VALIDARE:", rezultat["eroare"])
        return

    print("Parametri extrași:", rezultat)

    config = MODELE[rezultat["model"]]
    stari = list(range(len(rezultat["prob"])))
    matrice_start = np.random.choice(
        stari,
        size=(rezultat["linii"], rezultat["coloane"]),
        p=rezultat["prob"]
    )

    istoric = simuleaza(matrice_start, n=rezultat["pasi"], regula_fn=config["functie"])

    print(f"Simulare finalizată ({rezultat['pasi']} pași).")
    print("Stare stabilă atinsă?:", este_stabila(istoric))
    print("Ciclu detectat?:", exista_ciclu(istoric))
    print("Celule de tip 1 la final:", numara_celule(istoric[-1], 1))


if __name__ == "__main__":
    # Teste
    ruleaza_din_text("Simuleaza crystal growth pe o matrice 12x12 timp de 15 generatii cu 20% cristale")
    ruleaza_din_text("Vreau voter model 8x8 pentru 20 de pasi")
    ruleaza_din_text("Simuleaza un automat necunoscut pe 10x10")