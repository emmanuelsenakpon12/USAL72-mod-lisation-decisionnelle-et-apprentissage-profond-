"""
Convertit le modèle exporté (model/weights.npz + model/meta.json) en un seul fichier JSON
lu par la page web : static/model/weights.json. Le réseau tourne alors dans le navigateur
du téléphone, sans serveur.

Usage : python3 export_web.py   (appelé aussi à la fin de train_export.py)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def export(model_dir=HERE / "model", out=HERE / "static" / "model" / "weights.json"):
    meta = json.loads((Path(model_dir) / "meta.json").read_text())
    w = np.load(Path(model_dir) / "weights.npz")
    layers = {k: {"shape": list(w[k].shape), "data": [round(float(v), 7) for v in w[k].ravel()]} for k in w.files}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "layers": layers}, separators=(",", ":")))
    print(f"Modèle web écrit dans {out} ({out.stat().st_size / 1024:.0f} Ko)")


if __name__ == "__main__":
    export()
