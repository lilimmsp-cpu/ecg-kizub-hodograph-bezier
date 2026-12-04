"""Спільний інтерфейс класифікатора — змінного блоку схеми відтворення статей.

Решта пайплайна (ознаки, протокол, метрики, звіт, дашборд) працює лише через цей
інтерфейс, тому для нової статті достатньо написати новий підклас.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np


class Classifier(ABC):
    """Базовий клас.

    Атрибути класу:
        key      — ідентифікатор у config.CLASSIFIER;
        label    — назва українською для звіту й дашборду;
        online   — чи підтримує інкрементне навчання по чанках (`partial_fit`);
    """

    key = "base"
    label = "Класифікатор"
    online = False

    def __init__(self, m: int, seed: int = 0, **params):
        self.m, self.seed, self.params = m, seed, params

    # ------------------------------------------------------------------ навчання
    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> float:
        """Один раунд онлайн-навчання на новому чанку (X: n × m). Повертає час, с."""
        raise NotImplementedError(f"{self.label}: онлайн-навчання не підтримується")

    def fit(self, X: np.ndarray, y: np.ndarray) -> float:
        """Навчання на всіх даних одразу. Повертає час, с."""
        if self.online:
            return self.partial_fit(X, y)
        t0 = time.perf_counter()
        self._fit(X, y)
        return time.perf_counter() - t0

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Batch-навчання (перевизначають не-онлайн класифікатори)."""

    # ------------------------------------------------------------------ рішення
    @abstractmethod
    def scores(self, Q: np.ndarray, E: np.ndarray, e_labels: np.ndarray) -> np.ndarray:
        """Матриця «запити × еталони», де менше = ближче (відстань або −оцінка)."""

    def predict(self, Q: np.ndarray, E: np.ndarray, e_labels: np.ndarray) -> np.ndarray:
        """Rank-1 рішення: мітка еталона з найменшою оцінкою."""
        return e_labels[np.argmin(self.scores(Q, E, e_labels), 1)]

    # ------------------------------------------------------------------ опис для звіту
    def describe(self) -> dict:
        """Однакові пункти опису класифікатора для звіту й дашборду."""
        return dict(
            Тип=self.label,
            Вхід=f"вектор ознак, m = {self.m}",
            Вихід="матриця оцінок запити × еталони (менше = ближче)",
            Режим="онлайн по чанках" if self.online else "batch",
            Гіперпараметри=", ".join(f"{k} = {v}" for k, v in self.params.items()) or "—",
        )
