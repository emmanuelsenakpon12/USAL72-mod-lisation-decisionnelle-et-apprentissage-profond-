"""
Entraîne le modèle déployé sur téléphone et l'exporte en NumPy.

Différences avec le notebook (sujet3_HAR_demarche_cours.ipynb) :
- 6 canaux au lieu de 9 : accélération totale (x, y, z) en g + gyroscope (x, y, z) en rad/s.
  Les canaux body_acc demandent de séparer la gravité avec le même filtre que les auteurs
  du jeu de données ; on les retire pour que le téléphone fournisse exactement les mêmes entrées.
- CNN 1D léger, dont l'inférence est réécrite en NumPy (har_numpy.py) : le serveur n'a besoin
  ni de PyTorch ni d'une bibliothèque web.
- Augmentation par petites rotations : le téléphone n'est jamais tenu exactement comme
  celui des participants du jeu de données.

Usage : python3 train_export.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE.parent / "sujet3" / "data" / "uci_har_raw"
OUT_DIR = HERE / "model"

SIGNALS = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]
# Activités UCI (1..6) -> 5 classes de l'énoncé
UCI_TO_LABEL = {1: "MARCHE", 2: "ESCALIERS", 3: "ESCALIERS", 4: "ASSIS", 5: "DEBOUT", 6: "ALLONGE"}
LABELS = ["ALLONGE", "ASSIS", "DEBOUT", "ESCALIERS", "MARCHE"]
SEED = 42


def load(split):
    X = np.stack([np.loadtxt(RAW_DIR / split / "Inertial Signals" / f"{s}_{split}.txt") for s in SIGNALS], axis=1)
    y_uci = np.loadtxt(RAW_DIR / split / f"y_{split}.txt").astype(int)
    subj = np.loadtxt(RAW_DIR / split / f"subject_{split}.txt").astype(int)
    y = np.array([LABELS.index(UCI_TO_LABEL[v]) for v in y_uci])
    return X.astype(np.float32), y, subj


class CNN1D(nn.Module):
    # Même structure que har_numpy.forward : 3 blocs convolutifs puis moyenne temporelle
    def __init__(self, n_ch=6, n_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.conv(x).mean(dim=2))


def random_rotations(n, max_deg, rng):
    # Matrices de rotation d'axe aléatoire et d'angle uniforme dans [-max_deg, max_deg]
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    ang = np.deg2rad(rng.uniform(-max_deg, max_deg, size=n))
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
    K = K - K.transpose(0, 2, 1)
    I = np.eye(3)[None]
    return (I + np.sin(ang)[:, None, None] * K + (1 - np.cos(ang))[:, None, None] * K @ K).astype(np.float32)


def augment(xb, rng, max_deg=20):
    # Même rotation pour l'accéléromètre et le gyroscope d'une fenêtre (ils sont solidaires)
    R = torch.from_numpy(random_rotations(len(xb), max_deg, rng))
    acc = torch.bmm(R, xb[:, 0:3])
    gyr = torch.bmm(R, xb[:, 3:6])
    return torch.cat([acc, gyr], dim=1)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    Xtr, ytr, str_ = load("train")
    Xte, yte, _ = load("test")

    # Validation par sujet, comme dans le notebook
    val_subj = rng.choice(np.unique(str_), size=5, replace=False)
    is_val = np.isin(str_, val_subj)

    # Vecteur gravité moyen en position DEBOUT : référence pour calibrer le téléphone
    g_ref = Xtr[ytr == LABELS.index("DEBOUT"), 0:3].mean(axis=(0, 2))

    # Standardisation par canal (statistiques de l'apprentissage, sans augmentation)
    mu = Xtr[~is_val].mean(axis=(0, 2))
    sd = Xtr[~is_val].std(axis=(0, 2))

    def loader(X, y, shuffle):
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=64, shuffle=shuffle)

    dl_tr = loader(Xtr[~is_val], ytr[~is_val], True)
    dl_va = loader(Xtr[is_val], ytr[is_val], False)
    dl_te = loader(Xte, yte, False)
    mu_t = torch.from_numpy(mu)[None, :, None]
    sd_t = torch.from_numpy(sd)[None, :, None]

    def predict(model, dl):
        model.eval()
        out = []
        with torch.no_grad():
            for xb, _ in dl:
                out.append(model((xb - mu_t) / sd_t).argmax(1).numpy())
        return np.concatenate(out)

    def balanced_acc(y, p):
        return np.mean([np.mean(p[y == k] == k) for k in np.unique(y)])

    model = CNN1D()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, wait = -1, None, 0
    t0 = time.time()
    for epoch in range(60):
        model.train()
        for xb, yb in dl_tr:
            xb = augment(xb, rng)
            opt.zero_grad()
            loss = loss_fn(model((xb - mu_t) / sd_t), yb)
            loss.backward()
            opt.step()
        ba = balanced_acc(ytr[is_val], predict(model, dl_va))
        print(f"époque {epoch + 1:2d}  BA validation = {ba:.4f}")
        if ba > best:
            best, wait = ba, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    model.load_state_dict(best_state)
    p_te = predict(model, dl_te)
    acc_te, ba_te = float(np.mean(p_te == yte)), float(balanced_acc(yte, p_te))
    print(f"Entraînement : {time.time() - t0:.0f} s | test accuracy = {acc_te:.4f} | BA test = {ba_te:.4f}")

    # ---- Export : on replie chaque BatchNorm dans la convolution qui la précède ----
    model.eval()
    sd_dict = model.state_dict()
    weights = {}
    for i, (conv_i, bn_i) in enumerate([(0, 1), (4, 5), (8, 9)]):
        W = sd_dict[f"conv.{conv_i}.weight"].numpy()
        b = sd_dict[f"conv.{conv_i}.bias"].numpy()
        gamma = sd_dict[f"conv.{bn_i}.weight"].numpy()
        beta = sd_dict[f"conv.{bn_i}.bias"].numpy()
        rm = sd_dict[f"conv.{bn_i}.running_mean"].numpy()
        rv = sd_dict[f"conv.{bn_i}.running_var"].numpy()
        s = gamma / np.sqrt(rv + 1e-5)
        weights[f"W{i}"] = W * s[:, None, None]
        weights[f"b{i}"] = (b - rm) * s + beta
    weights["Wfc"] = sd_dict["head.1.weight"].numpy()
    weights["bfc"] = sd_dict["head.1.bias"].numpy()
    OUT_DIR.mkdir(exist_ok=True)
    np.savez(OUT_DIR / "weights.npz", **weights)

    meta = {
        "labels": LABELS,
        "signals": SIGNALS,
        "fs_hz": 50,
        "window": 128,
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "g_ref": g_ref.tolist(),
        "test_accuracy": acc_te,
        "test_balanced_accuracy": ba_te,
        "val_subjects": sorted(int(s) for s in val_subj),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    # ---- Contrôle : l'inférence NumPy doit donner les mêmes sorties que PyTorch ----
    from har_numpy import HARModel
    np_model = HARModel(OUT_DIR)
    xb = torch.from_numpy(Xte[:200])
    with torch.no_grad():
        ref = model((xb - mu_t) / sd_t).numpy()
    mine = np.stack([np_model.logits(x) for x in Xte[:200]])
    print("Écart max PyTorch / NumPy :", float(np.abs(ref - mine).max()))
    print("Modèle exporté dans", OUT_DIR)

    from export_web import export
    export()  # copie pour la page web (static/model/weights.json)


if __name__ == "__main__":
    main()
