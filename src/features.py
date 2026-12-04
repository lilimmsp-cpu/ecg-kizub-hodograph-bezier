"""Апроксимація дуги QRS-годографа кубічною кривою Безьє з 4 керувальними точками (СТАТТЯ).

Крива Безьє B(t) = Σ_{k=0}^{3} C(3, k) tᵏ (1 − t)^{3−k} P_k, t ∈ [0, 1]. Керувальні точки P_0…P_3
знаходимо методом найменших квадратів за точками дуги з хордовою параметризацією t (ПРИПУЩЕННЯ).
Ознаки — координати чотирьох керувальних точок: 4 × d (для 2D-годографа — 8 ознак).
Апроксимація Безьє афінно-інваріантна: афінне перетворення кривої = те саме перетворення керувальних точок.
"""
from __future__ import annotations

import numpy as np
from scipy.special import comb

from . import config as C


def chord_param(P: np.ndarray) -> np.ndarray:
    """Хордова параметризація: t_i — нормована накопичена довжина ламаної до точки i."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    return s / s[-1] if s[-1] > 0 else np.linspace(0, 1, len(P))


def bernstein(t: np.ndarray, n_control: int = C.N_CONTROL) -> np.ndarray:
    """Матриця базисних поліномів Бернштейна (len(t), n_control)."""
    n = n_control - 1
    return np.stack([comb(n, k) * t ** k * (1 - t) ** (n - k) for k in range(n_control)], 1)


def fit_bezier(P: np.ndarray, n_control: int = C.N_CONTROL, param: str = C.PARAMETRIZATION) -> np.ndarray:
    """МНК-апроксимація точок P (L, d) кривою Безьє → керувальні точки (n_control, d)."""
    t = chord_param(P) if param == "chord" else np.linspace(0, 1, len(P))
    B = bernstein(t, n_control)
    ctrl, *_ = np.linalg.lstsq(B, P, rcond=None)
    return ctrl


def bezier_curve(ctrl: np.ndarray, n: int = 100) -> np.ndarray:
    """Точки кривої Безьє за керувальними точками (для рисунків)."""
    return bernstein(np.linspace(0, 1, n), len(ctrl)) @ ctrl


def bezier_features(arcs: np.ndarray, **kw) -> np.ndarray:
    """Ознаки для масиву дуг (n, L, d) → (n, 4·d): координати керувальних точок."""
    return np.stack([fit_bezier(a, **kw).ravel() for a in arcs])


def fit_error(arcs: np.ndarray) -> np.ndarray:
    """Середньоквадратична похибка апроксимації кожної дуги (мВ)."""
    out = []
    for a in arcs:
        c = fit_bezier(a)
        fit = bernstein(chord_param(a), len(c)) @ c
        out.append(np.sqrt(((fit - a) ** 2).sum(1).mean()))
    return np.array(out)


def feature_names(d: int = 2) -> list[str]:
    """Підписи ознак: P0x, P0y, … для 2D."""
    axes = {2: "xy", 3: "xyt"}.get(d, "xyz"[:d])
    return [f"P{k}{a}" for k in range(C.N_CONTROL) for a in axes]
