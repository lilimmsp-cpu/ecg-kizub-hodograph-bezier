"""Спільні метрики, незалежні від класифікатора: відстані, FAR/FRR/EER.

Будь-який класифікатор повертає матрицю «запити × еталони», де менше = ближче;
усе оцінювання (Rank-k, CMC, ROC/DET, EER) рахується лише з неї.
"""
from __future__ import annotations

import numpy as np


def pairwise_dist(Q: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Евклідові відстані між рядками Q (запити) та E (еталони)."""
    sq = (Q ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None, :] - 2 * Q @ E.T
    return np.sqrt(np.maximum(sq, 0))


def verification_curves(D: np.ndarray, q_lab: np.ndarray, e_lab: np.ndarray):
    """FAR/FRR для всіх порогів за матрицею оцінок D (запити × еталони, менше = краще).

    Прийняття, якщо оцінка ≤ порогу. Повертає dict з genuine/impostor,
    порогами, FAR, FRR, EER і порогом EER.
    """
    same = q_lab[:, None] == e_lab[None, :]
    gen, imp = D[same], D[~same]
    thr = np.unique(np.concatenate([gen, imp, [D.min() - 1e-9, D.max() + 1e-9]]))
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    far = np.searchsorted(imp_s, thr, side="right") / len(imp_s)
    frr = 1 - np.searchsorted(gen_s, thr, side="right") / len(gen_s)
    i = int(np.argmin(np.abs(far - frr)))
    # лінійна інтерполяція точки перетину FAR = FRR між сусідніми порогами
    j = i + 1 if i + 1 < len(thr) and (far[i] - frr[i]) * (far[i + 1] - frr[i + 1]) <= 0 else max(i - 1, 0)
    df = (far[j] - frr[j]) - (far[i] - frr[i])
    w = 0.0 if df == 0 else -(far[i] - frr[i]) / df
    eer = float(far[i] + w * (far[j] - far[i]))
    eer_thr = float(thr[i] + w * (thr[j] - thr[i]))
    return dict(genuine=gen, impostor=imp, thr=thr, far=far, frr=frr, eer=eer, eer_thr=eer_thr)


def rank1(D: np.ndarray, q_lab: np.ndarray, e_lab: np.ndarray) -> float:
    """Частка запитів, для яких найближчий еталон належить тій самій особі."""
    return float((e_lab[np.argmin(D, 1)] == q_lab).mean())
