"""
Évalue le modèle déployé sur tes propres enregistrements (collecte depuis le téléphone)
et compare avec le jeu de test UCI HAR.

  python3 evaluate_own.py                    # lit tous les fichiers collecte/*.csv
  python3 evaluate_own.py fichier1.csv ...   # ou des fichiers précis (ex. téléchargés sur le téléphone)

Produit :
  resultats/eval_reel.json                 métriques UCI test vs conditions réelles
  resultats/confusion_uci_vs_reel.png      matrices de confusion normalisées côte à côte
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score

from har_numpy import HARModel

HERE = Path(__file__).resolve().parent
OUT = HERE / "resultats"
NAMES = {"ALLONGE": "Allongé", "ASSIS": "Assis", "DEBOUT": "Debout", "ESCALIERS": "Escaliers", "MARCHE": "Marche"}


def metrics(y, p, labels):
    present = [l for l in labels if l in set(y)]
    return {
        "n_fenetres": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "f1_macro": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
        "rappel_par_classe": {l: float(r) for l, r in zip(present, recall_score(y, p, labels=present, average=None, zero_division=0))},
        "confusion": confusion_matrix(y, p, labels=labels).tolist(),
    }


def smooth(df, proba):
    # Moyenne des probabilités sur 3 fenêtres consécutives d'un même enregistrement,
    # comme l'affichage de la page
    out = proba.copy()
    for _, idx in df.groupby(["session", "vrai", "segment"]).indices.items():
        idx = np.sort(idx)
        for j, i in enumerate(idx):
            out[i] = proba[idx[max(0, j - 2): j + 1]].mean(axis=0)
    return out


def main():
    model = HARModel(HERE / "model")
    labels = model.labels
    files = [Path(a) for a in sys.argv[1:]] or sorted((HERE / "collecte").glob("*.csv"))
    if not files:
        sys.exit("Aucun fichier : envoie la collecte depuis le téléphone (bouton « Envoyer au Mac ») "
                 "ou passe les CSV téléchargés en argument.")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["session", "t_ms"]).sort_values(["session", "t_ms"]).reset_index(drop=True)
    # un nouveau segment commence quand l'étiquette change ou après une pause de plus de 5 s
    new_seg = (df["vrai"] != df["vrai"].shift()) | (df["session"] != df["session"].shift()) | (df["t_ms"].diff() > 5000)
    df["segment"] = new_seg.cumsum()

    X = df[[f"x{i}" for i in range(6 * 128)]].to_numpy(float).reshape(-1, 6, 128)
    proba = np.stack([model.predict_proba(x) for x in X])
    pred = np.array(labels)[proba.argmax(1)]
    pred_s = np.array(labels)[smooth(df, proba).argmax(1)]
    y = df["vrai"].to_numpy()
    accord = float(np.mean(pred == df["predit"].to_numpy()))  # la page et le script doivent être d'accord

    # Référence : jeu de test UCI avec le même modèle
    sys.path.insert(0, str(HERE))
    from train_export import load
    Xte, yte, _ = load("test")
    p_uci = np.array(labels)[np.argmax([model.logits(x) for x in Xte], axis=1)]
    y_uci = np.array(labels)[yte]

    res = {
        "fichiers": [f.name for f in files],
        "uci_test": metrics(y_uci, p_uci, labels),
        "reel": metrics(y, pred, labels),
        "reel_lisse_3_fenetres": metrics(y, pred_s, labels),
        "fenetres_par_classe": df["vrai"].value_counts().reindex(labels, fill_value=0).astype(int).to_dict(),
        "part_calibree": float(df["calibre"].mean()),
        "frequence_capteurs_hz_mediane": float(df["hz"].median()),
        "accord_page_script": accord,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "eval_reel.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # ---- Figure : matrices normalisées par ligne (rappel) ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (title, key) in zip(axes, [("Test UCI (9 sujets)", "uci_test"), ("Conditions réelles (téléphone)", "reel")]):
        cm = np.array(res[key]["confusion"], float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i].sum():
                    ax.text(j, i, f"{cmn[i, j]:.0%}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                            color="white" if cmn[i, j] > 0.6 else "black")
        names = [NAMES[l] for l in labels]
        ax.set_xticks(range(len(labels)), names, rotation=30)
        ax.set_yticks(range(len(labels)), names)
        ax.set_xlabel("prédit"); ax.set_ylabel("vrai")
        ax.set_title(f"{title}\naccuracy {res[key]['accuracy']:.3f} · BA {res[key]['balanced_accuracy']:.3f}")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_uci_vs_reel.png", dpi=150)

    # ---- Résumé dans le terminal ----
    print(f"{len(df)} fenêtres lues dans {len(files)} fichier(s) ; calibrées : {res['part_calibree']:.0%} ; "
          f"fréquence médiane : {res['frequence_capteurs_hz_mediane']:.0f} Hz ; accord page/script : {accord:.1%}")
    print(f"{'':28s}{'accuracy':>10s}{'BA':>8s}{'F1 macro':>10s}")
    for name, key in [("Test UCI", "uci_test"), ("Réel (fenêtre seule)", "reel"), ("Réel (lissé 3 fenêtres)", "reel_lisse_3_fenetres")]:
        m = res[key]
        print(f"{name:28s}{m['accuracy']:10.3f}{m['balanced_accuracy']:8.3f}{m['f1_macro']:10.3f}")
    print("Rappel par classe (réel) :", {NAMES[k]: round(v, 3) for k, v in res["reel"]["rappel_par_classe"].items()})
    print("Écrit :", OUT / "eval_reel.json", "et", OUT / "confusion_uci_vs_reel.png")


if __name__ == "__main__":
    main()
