"""Порівняння вибору репрезентативного циклу за Хаусдорфом (стаття) і за Фреше.

Обидва експерименти однакові в усьому, крім метрики медоїда: ті самі ЕКГ, R-піки, ознаки Безьє, навчальні дані,
seed мережі й випадкові групи. Тому порівняння парне за 10 згортками (seed = навчальна ЕКГ):
парний t-тест (з поправкою Холма на 12 порівнянь) і знаковий ранговий тест Вілкоксона, різниця
Фреше − Хаусдорф з 95 % ДІ.
Додатково — як часто метрики обирають той самий цикл.

Вхід: results/ (Хаусдорф) і results/frechet/ (python -m src.run_experiment --metric frechet).
Вихід: results/frechet/comparison.csv, comparison.json, results/figures/fig15_frechet.png.
Запуск: venv\\Scripts\\python -m src.compare_metrics
"""
from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

H_DIR, F_DIR = C.RESULTS_DIR, C.RESULTS_DIR / "frechet"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"


def per_seed(d) -> pd.DataFrame:
    """Метрики кожної згортки (seed) для одного експерименту."""
    ident = pd.read_csv(d / "identification_all_seeds.csv").set_index("seed")
    pw = pd.read_csv(d / "pairwise_all.csv").groupby("seed")[["sens", "spec"]].mean()
    ova = pd.read_csv(d / "one_vs_all_all.csv").groupby("seed")[["sens", "spec"]].mean()
    g = pd.read_csv(d / "groups_7_5.csv").groupby(["size", "seed"])[["pair_sens", "ova_sens", "ova_spec", "rank1"]].mean()
    out = pd.DataFrame({
        "Rank-1 серед 47": ident.rank1, "EER серед 47": ident.eer,
        "Попарно: чутливість": pw.sens, "Попарно: специфічність": pw.spec,
        "Один до всіх: чутливість": ova.sens, "Один до всіх: специфічність": ova.spec,
        "7 осіб: попарно, чутливість": g.loc[7].pair_sens, "7 осіб: один до всіх, чутливість": g.loc[7].ova_sens,
        "7 осіб: один до всіх, специфічність": g.loc[7].ova_spec,
        "5 осіб: попарно, чутливість": g.loc[5].pair_sens, "5 осіб: один до всіх, чутливість": g.loc[5].ova_sens,
        "5 осіб: один до всіх, специфічність": g.loc[5].ova_spec,
    })
    return 100 * out


def paired(h: np.ndarray, f: np.ndarray) -> dict:
    """Парне порівняння за згортками: різниця, 95 % ДІ, t-тест, Вілкоксон, d Коена для парних даних."""
    diff = f - h
    n = len(diff)
    sd = diff.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    t = stats.ttest_rel(f, h) if sd > 0 else None
    w = stats.wilcoxon(f, h) if np.any(diff != 0) else None
    return dict(hausdorff=float(h.mean()), hausdorff_sd=float(h.std(ddof=1)), frechet=float(f.mean()),
                frechet_sd=float(f.std(ddof=1)), diff=float(diff.mean()), diff_ci95=[float(diff.mean() - half),
                                                                                   float(diff.mean() + half)],
                t=float(t.statistic) if t else 0.0, p_t=float(t.pvalue) if t else 1.0,
                W=float(w.statistic) if w else np.nan, p_wilcoxon=float(w.pvalue) if w else 1.0,
                d_z=float(diff.mean() / sd) if sd > 0 else 0.0, n=n, better=int((diff > 0).sum()),
                worse=int((diff < 0).sum()))


def agreement() -> dict:
    """Як часто Хаусдорф і Фреше обирають той самий репрезентативний цикл (тестові ЕКГ, 47 × 10)."""
    dh = pickle.load(open(C.CACHE_DIR / "dataset_main.pkl", "rb"))
    df = pickle.load(open(C.CACHE_DIR / "dataset_frechet.pkl", "rb"))
    same, n_beats, per_subj = [], [], {}
    for s in dh["subjects"]:
        eq = [a["rep"] == b["rep"] for a, b in zip(dh["ecg"][s], df["ecg"][s]) if len(a["F"]) > 2]
        same += eq
        per_subj[int(s)] = float(np.mean(eq)) if eq else np.nan
        n_beats += [len(a["F"]) for a in dh["ecg"][s] if len(a["F"]) > 2]
    same = np.array(same)
    return dict(n_ecg=int(len(same)), same_share=float(same.mean()), n_different=int((~same).sum()),
                beats_per_ecg=float(np.mean(n_beats)), per_subject=per_subj,
                subjects_all_same=int(sum(v == 1.0 for v in per_subj.values())))


def figure(tab: pd.DataFrame, agr: dict) -> None:
    """Рис. 15: Хаусдорф vs Фреше за основними метриками (середнє ± SD за 10 згортками) і різниці з 95 % ДІ."""
    keys = ["Rank-1 серед 47", "Попарно: чутливість", "Попарно: специфічність", "Один до всіх: чутливість",
            "Один до всіх: специфічність", "7 осіб: один до всіх, чутливість", "5 осіб: один до всіх, чутливість"]
    t = tab.set_index("metric").loc[keys]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    x = np.arange(len(keys))
    ax[0].bar(x - 0.2, t.hausdorff, 0.4, yerr=t.hausdorff_sd, color=GRAY, capsize=2, label="Хаусдорф (стаття)")
    ax[0].bar(x + 0.2, t.frechet, 0.4, yerr=t.frechet_sd, color=BLUE, capsize=2, label="Фреше")
    ax[0].set(xticks=x, ylabel="%", ylim=(40, 102), title="Середнє ± SD за 10 згортками")
    ax[0].set_xticklabels([k.replace(": ", ":\n").replace(", ", ",\n") for k in keys], fontsize=7)
    ax[0].legend(loc="lower left", fontsize=8)
    lo = np.array([c[0] for c in t.diff_ci95])
    hi = np.array([c[1] for c in t.diff_ci95])
    ax[1].errorbar(t["diff"], x, xerr=[t["diff"] - lo, hi - t["diff"]], fmt="o", color=BLUE, capsize=3)
    ax[1].axvline(0, color=GRAY, lw=1, ls="--")
    ax[1].set(yticks=x, yticklabels=[k for k in keys], xlabel="Фреше − Хаусдорф, п.п. (95 % ДІ)",
              title=f"Різниця; той самий цикл обрано в {100 * agr['same_share']:.0f} % ЕКГ")
    ax[1].tick_params(axis="y", labelsize=7)
    ax[1].invert_yaxis()
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "figures" / "fig15_frechet.png", dpi=200)
    plt.close(fig)


def main() -> None:
    H, F = per_seed(H_DIR), per_seed(F_DIR)
    rows = [dict(metric=m, **paired(H[m].values, F[m].values)) for m in H.columns]
    # поправка Холма на 12 порівнянь (за p парного t-тесту)
    order = np.argsort([r["p_t"] for r in rows])
    m, run_max = len(rows), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * rows[i]["p_t"]))
        rows[i]["p_holm"] = run_max
    tab = pd.DataFrame(rows)
    tab.drop(columns="diff_ci95").assign(ci_lo=[r["diff_ci95"][0] for r in rows],
                                         ci_hi=[r["diff_ci95"][1] for r in rows]).to_csv(F_DIR / "comparison.csv",
                                                                                          index=False)
    ah = pd.read_csv(H_DIR / "ablation.csv").groupby("variant")[["rank1", "ova_sens"]].mean()
    af = pd.read_csv(F_DIR / "ablation.csv").groupby("variant")[["rank1", "ova_sens"]].mean()
    agr = agreement()
    out = dict(agreement=agr, metrics=rows,
               ablation={v: dict(hausdorff_rank1=100 * ah.loc[v].rank1, frechet_rank1=100 * af.loc[v].rank1,
                                 hausdorff_ova=100 * ah.loc[v].ova_sens, frechet_ova=100 * af.loc[v].ova_sens)
                         for v in ah.index})
    json.dump(out, open(F_DIR / "comparison.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    figure(tab, agr)
    pd.set_option("display.width", 200)
    print(f"Той самий цикл: {100 * agr['same_share']:.1f} % з {agr['n_ecg']} ЕКГ ({agr['n_different']} різних)")
    print(tab[["metric", "hausdorff", "frechet", "diff", "p_t", "p_holm", "p_wilcoxon", "better", "worse"]].round(3).to_string())


if __name__ == "__main__":
    main()
