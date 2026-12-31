"""
Inférence du CNN 1D en NumPy pur, et prétraitement des mesures du téléphone.

Le téléphone envoie des échantillons à fréquence irrégulière (souvent 60 Hz ou plus).
On les ramène au format du jeu de données UCI HAR : 128 instants à 50 Hz (2,56 s),
accélération en g, vitesse angulaire en rad/s.
"""
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

G = 9.80665


def conv1d(x, W, b):
    # x : (C, T), W : (O, C, K), padding "same" comme nn.Conv1d(padding=K//2)
    K = W.shape[2]
    xp = np.pad(x, ((0, 0), (K // 2, K // 2)))
    win = sliding_window_view(xp, K, axis=1)  # (C, T, K)
    return np.einsum("ctk,ock->ot", win, W) + b[:, None]


def maxpool2(x):
    T = x.shape[1] // 2 * 2
    return x[:, :T].reshape(x.shape[0], -1, 2).max(axis=2)


def rotation_between(a, b):
    # Rotation minimale qui envoie la direction de a sur celle de b (formule de Rodrigues)
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:  # vecteurs opposés : demi-tour autour d'un axe perpendiculaire
        axis = np.cross(a, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class HARModel:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.w = dict(np.load(model_dir / "weights.npz"))
        self.labels = self.meta["labels"]
        self.mu = np.array(self.meta["mu"])[:, None]
        self.sd = np.array(self.meta["sd"])[:, None]
        self.g_ref = np.array(self.meta["g_ref"])
        self.fs = self.meta["fs_hz"]
        self.n = self.meta["window"]

    # ---------- réseau ----------
    def logits(self, x):
        # x : fenêtre brute (6, 128) au format UCI
        h = (x - self.mu) / self.sd
        h = maxpool2(np.maximum(conv1d(h, self.w["W0"], self.w["b0"]), 0))
        h = maxpool2(np.maximum(conv1d(h, self.w["W1"], self.w["b1"]), 0))
        h = np.maximum(conv1d(h, self.w["W2"], self.w["b2"]), 0)
        return self.w["Wfc"] @ h.mean(axis=1) + self.w["bfc"]

    def predict_proba(self, x):
        z = self.logits(x)
        e = np.exp(z - z.max())
        return e / e.sum()

    # ---------- prétraitement des mesures du téléphone ----------
    def to_window(self, t_ms, acc_ms2, gyro_rads, R=None):
        """
        t_ms      : instants en millisecondes (n,)
        acc_ms2   : accélération avec gravité en m/s² (n, 3), repère du téléphone
        gyro_rads : vitesse angulaire en rad/s (n, 3)
        R         : rotation de calibration (3, 3) ou None
        Retourne la fenêtre (6, 128) des 2,56 dernières secondes, rééchantillonnée à 50 Hz.
        """
        t = np.asarray(t_ms, float) / 1000.0
        acc = np.asarray(acc_ms2, float) / G
        gyr = np.asarray(gyro_rads, float)
        order = np.argsort(t)
        t, acc, gyr = t[order], acc[order], gyr[order]
        t, keep = np.unique(t, return_index=True)
        acc, gyr = acc[keep], gyr[keep]
        duration = self.n / self.fs
        if len(t) < 20 or t[-1] - t[0] < duration * 0.9:
            raise ValueError(f"il faut au moins {duration:.2f} s de mesures")
        grid = t[-1] - duration + np.arange(1, self.n + 1) / self.fs
        acc = np.stack([np.interp(grid, t, acc[:, k]) for k in range(3)])
        gyr = np.stack([np.interp(grid, t, gyr[:, k]) for k in range(3)])
        if R is not None:
            R = np.asarray(R, float)
            acc, gyr = R @ acc, R @ gyr
        return np.vstack([acc, gyr])

    def calibration(self, acc_ms2):
        # Téléphone immobile, personne debout : on aligne la gravité mesurée sur celle du jeu UCI
        acc = np.asarray(acc_ms2, float).reshape(-1, 3)
        if len(acc) < 20:
            raise ValueError("aucune mesure des capteurs reçue (ouvrir la page sur le téléphone)")
        g_meas = acc.mean(axis=0) / G
        norm = np.linalg.norm(g_meas)
        if not 0.8 < norm < 1.2:
            raise ValueError(f"téléphone en mouvement pendant la calibration (|g| = {norm:.2f})")
        return rotation_between(g_meas, self.g_ref)
