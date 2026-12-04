"""Блок класифікатора: змінний модуль схеми відтворення.

Містить лише класифікатор зі статті — щоб не змішувати репродукцію з власними експериментами.

Для нової статті: додати підклас `Classifier` у новий файл, зареєструвати його в
`REGISTRY` і вказати в `config.CLASSIFIER`. Решта пайплайна не змінюється.
"""
from __future__ import annotations

from .base import Classifier
from .patternnet_scg import PatternNetSCG

REGISTRY: dict[str, type[Classifier]] = {
    cls.key: cls for cls in (PatternNetSCG,)
}


def build_classifier(spec: dict, m: int, seed: int) -> Classifier:
    """Створює класифікатор за описом {"name": ключ, "params": {...}} з config."""
    return REGISTRY[spec["name"]](m=m, seed=seed, **spec.get("params", {}))


__all__ = ["Classifier", "REGISTRY", "build_classifier", "PatternNetSCG"]
