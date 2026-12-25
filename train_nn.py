import numpy as np
import torch
import torch.nn as nn
from engine import MODELE

nume_model = input(f"Alege modelul pentru antrenare ({'/'.join(MODELE.keys())}): ").strip().lower()
if nume_model not in MODELE:
    raise ValueError(f"Model necunoscut! Alege dintre: {list(MODELE.keys())}")

config = MODELE[nume_model]
dim = config["dim"]
num_stari = len(config["prob"])
fisier_date = config["fisier"]

date = np.load(fisier_date)
X = torch.tensor(date["X"], dtype=torch.float32).unsqueeze(1) 

# Alegem stratul convoluțional în funcție de dimensiune (1D sau 2D)
Conv = nn.Conv1d if dim == 1 else nn.Conv2d

# Pregătim țintele Y și funcția de eroare în funcție de numărul de stări (2 vs 3+)
if num_stari == 2:
    Y = torch.tensor(date["Y"], dtype=torch.float32).unsqueeze(1)
    iesiri_model = 1
    loss_fn = nn.BCEWithLogitsLoss()
else:
    Y = torch.tensor(date["Y"], dtype=torch.long)
    iesiri_model = num_stari
    loss_fn = nn.CrossEntropyLoss()

X_train, Y_train = X[:1200], Y[:1200]
X_test, Y_test = X[1200:], Y[1200:]

model = nn.Sequential(
    Conv(1, 16, kernel_size=3, padding=1, padding_mode="circular"),
    nn.ReLU(),
    Conv(16, iesiri_model, kernel_size=1)
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print(f"\nAntrenare rețea ({dim}D, {num_stari} stări) pentru '{nume_model}'...")
for epoca in range(1, 21):
    for i in range(0, len(X_train), 32):
        bx = X_train[i : i + 32]
        by = Y_train[i : i + 32]

        predictie = model(bx)
        loss = loss_fn(predictie, by)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if epoca % 5 == 0:
        print(f"Epoca {epoca}/20 | Loss: {loss.item():.4f}")

with torch.no_grad():
    out_test = model(X_test) #X_test de afisat
    if num_stari == 2:
        pred_test = (torch.sigmoid(out_test) > 0.5).float()
    else:
        pred_test = out_test.argmax(dim=1)

    acuratete = (pred_test == Y_test).float().mean().item() * 100

print(f"\nAcuratețe pe datele de test ({nume_model}): {acuratete:.2f}%")