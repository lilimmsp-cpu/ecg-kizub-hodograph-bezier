"""Вибір параметрів, яких немає в статті, лише на ВАЛІДАЦІЙНИХ ЕКГ (10-с фрагменти між тестовими).

Сітка: розмір прихованого шару × вікно QRS. Критерій — Rank-1 ідентифікації серед 47 осіб
(навчання на валідаційній ЕКГ f, тест — репрезентативні цикли решти 9 валідаційних ЕКГ), f = 0, 1, 2.
Тестові ЕКГ у виборі не беруть участі.

Запуск: venv\\Scripts\\python -m src.validate_params → results/validation_grid.csv
"""
from __future__ import annotations


import numpy as np
import pandas as pd

from . import config as C
from .run_experiment import build_dataset, identification

GRID = dict(hidden=(5, 10, 20, 40), qrs=((40, 60), (60, 80), (80, 100)))


def main() -> None:
    """Перебір сітки; результат упорядковано за середнім валідаційним Rank-1."""
    rows = []
    for (pre, post) in GRID["qrs"]:
        ds = build_dataset(pre=pre, post=post)                      # містить і валідаційні ЕКГ (ds["val"])
        for hidden in GRID["hidden"]:
            spec = dict(C.CLASSIFIER, params={**C.CLASSIFIER["params"], "hidden": hidden})
            r1 = [identification(ds, f, s, spec=spec, part="val")["rank1"]
                  for f, s in zip(range(3), C.VALIDATION_SEEDS)]
            rows.append(dict(qrs_pre_ms=pre, qrs_post_ms=post, hidden=hidden, val_rank1=float(np.mean(r1)),
                             val_rank1_sd=float(np.std(r1, ddof=1))))
            print(rows[-1])
    df = pd.DataFrame(rows).sort_values("val_rank1", ascending=False)
    df.to_csv(C.RESULTS_DIR / "validation_grid.csv", index=False)
    print("\nНайкраще:", df.iloc[0].to_dict())


if __name__ == "__main__":
    main()
