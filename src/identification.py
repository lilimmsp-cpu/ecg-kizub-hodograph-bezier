"""Аналіз по кожній із 47 осіб MIT-BIH: ідентифікація, попарне розрізнення, «один до всіх» і чинники якості.

На особу: 10 згорток × 9 тестових ЕКГ = 90 ідентифікаційних запитів; 46 пар × 10 згорток.

Запуск (після src.run_experiment): venv\\Scripts\\python -m src.identification
Результати: results/identification_*.csv, results/identification_correlations.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .run_experiment import build_dataset, identification

BEAT_UA = {"N": "норма", "L": "блокада ЛНПГ", "R": "блокада ПНПГ", "/": "стимульований", "A": "передсердна ЕС",
           "V": "шлуночкова ЕС", "f": "зливний стимульований"}


def subject_name(s) -> str:
    """Підпис особи: номер запису MIT-BIH (201 і 202 — одна людина)."""
    return "201+202" if int(s) == 201 else str(int(s))


def stability(ds: dict) -> pd.DataFrame:
    """Внутрішньоособова мінливість: розкид ознак репрезентативних циклів 10 ЕКГ відносно міжособового."""
    reps = {s: np.stack([it["F"][it["rep"]] for it in ds["ecg"][s] if len(it["F"])]) for s in ds["subjects"]}
    means = np.stack([v.mean(0) for v in reps.values()])
    between = np.linalg.norm(means - means.mean(0), axis=1).mean()
    rows = [dict(subject=s, within_spread=float(np.linalg.norm(v - v.mean(0), axis=1).mean() / between))
            for s, v in reps.items()]
    return pd.DataFrame(rows)


def main() -> None:
    """10 згорток ідентифікації + таблиці попарного і «один до всіх» з run_experiment → таблиця по особах."""
    ds = build_dataset()
    meta = pd.DataFrame(ds["meta"])
    q_rows, cmc_rows, conf = [], [], 0
    for k in C.SEEDS:
        r = identification(ds, k, k)
        D, yte, cl = r["D"], r["yte"], r["classes"]
        own = np.searchsorted(cl, yte)
        Dm = D.copy()
        Dm[np.arange(len(yte)), own] = np.inf
        imp = Dm.argmin(1)
        pred = cl[D.argmin(1)]
        for j in range(len(yte)):
            q_rows.append(dict(seed=k, subject=int(yte[j]), ecg=int(r["ete"][j]), pred=int(pred[j]),
                               rank=int(r["rank"][j]), p_own=float(-D[j, own[j]]),
                               nearest_impostor=int(cl[imp[j]]), p_impostor=float(-Dm[j, imp[j]])))
        cmc_rows += [dict(seed=k, k=i + 1, rate=float((r["rank"] <= i + 1).mean())) for i in range(len(cl))]
        conf = conf + pd.crosstab(pd.Categorical(yte, cl), pd.Categorical(pred, cl), dropna=False).to_numpy()
        print(f"згортка {k}: Rank-1 {r['rank1']:.4f}")
    q = pd.DataFrame(q_rows)
    q.to_csv(C.RESULTS_DIR / "identification_per_query.csv", index=False)
    cmc = pd.DataFrame(cmc_rows)
    cmc.to_csv(C.RESULTS_DIR / "identification_cmc.csv", index=False)
    names = [subject_name(s) for s in ds["subjects"]]
    pd.DataFrame(conf, index=names, columns=names).to_csv(C.RESULTS_DIR / "identification_confusion_10seeds.csv")

    pw = pd.read_csv(C.RESULTS_DIR / "pairwise_all.csv")
    ova = pd.read_csv(C.RESULTS_DIR / "one_vs_all_all.csv")
    # точність особи в парі: частка її ЕКГ, правильно віднесених, незалежно від того, перша вона чи друга
    long = pd.concat([pw.rename(columns={"a": "subject", "b": "other", "sens": "acc"})[["seed", "subject", "other", "acc"]],
                      pw.rename(columns={"b": "subject", "a": "other", "spec": "acc"})[["seed", "subject", "other", "acc"]]])
    pair_s = long.groupby(["subject", "other"]).acc.mean().reset_index()
    rows = []
    for s, g in q.groupby("subject"):
        wrong = g[g.pred != s].pred.value_counts()
        ps = pair_s[pair_s.subject == s]
        worst = ps.sort_values("acc").iloc[0]
        os_ = ova[ova.subject == s]
        rows.append(dict(subject=s, patient=subject_name(s), n_queries=len(g), rank1=(g["rank"] == 1).mean(),
                         rank5=(g["rank"] <= 5).mean(), mean_rank=g["rank"].mean(), p_own=g.p_own.mean(),
                         margin=(g.p_own - g.p_impostor).mean(),
                         most_confused_with=subject_name(wrong.index[0]) if len(wrong) else "—",
                         n_confused=int(wrong.iloc[0]) if len(wrong) else 0,
                         pair_acc=ps.acc.mean(), pair_worst_with=subject_name(worst.other), pair_worst_acc=worst.acc,
                         ova_sens=os_.sens.mean(), ova_spec=os_.spec.mean()))
    pp = meta.merge(pd.DataFrame(rows), on="subject").merge(stability(ds), on="subject")
    pp["dominant_type_ua"] = pp.dominant_type.map(lambda t: BEAT_UA.get(t, t))
    pp = pp.sort_values("rank1", ascending=False)
    pp.to_csv(C.RESULTS_DIR / "identification_per_subject.csv", index=False)

    pairs = (q[q.pred != q.subject].assign(pair=lambda d: d.subject.map(subject_name) + " → " + d.pred.map(subject_name))
             .pair.value_counts().head(15).rename_axis("pair").reset_index(name="count"))
    pairs.to_csv(C.RESULTS_DIR / "identification_top_confusions.csv", index=False)
    worst_pairs = (pair_s.assign(key=lambda d: d[["subject", "other"]].min(axis=1).astype(str) + "–" +
                                 d[["subject", "other"]].max(axis=1).astype(str))
                   .groupby("key").acc.mean().sort_values().head(15).rename("pair_acc").reset_index())
    worst_pairs.to_csv(C.RESULTS_DIR / "pairwise_hardest.csv", index=False)

    cor = {}
    for col in ["within_spread", "bezier_rmse", "rpeak_Se", "dominant_share", "beats_per_ecg"]:
        rho, p = stats.spearmanr(pp[col], pp.rank1, nan_policy="omit")
        cor[col] = dict(rho=float(rho), p=float(p))
    v1 = pp.lead2 == "V1"
    u = stats.mannwhitneyu(pp.rank1[v1], pp.rank1[~v1]) if (~v1).sum() else None
    cor["lead2_V1_vs_other"] = dict(n_v1=int(v1.sum()), rank1_v1=float(pp.rank1[v1].mean()),
                                    rank1_other=float(pp.rank1[~v1].mean()) if (~v1).sum() else None,
                                    p=float(u.pvalue) if u else None)
    groups = [g.rank1.values for _, g in pp.groupby("dominant_type") if len(g) >= 2]
    kw = stats.kruskal(*groups) if len(groups) > 1 else None
    cor["beat_type_kruskal_p"] = float(kw.pvalue) if kw else None
    by_ecg = q.groupby(["seed", "ecg"]).apply(lambda d: (d["rank"] == 1).mean(), include_groups=False).reset_index(name="r1")
    by_ecg["gap"] = (by_ecg.ecg - by_ecg.seed).abs()
    rho, p = stats.spearmanr(by_ecg.gap, by_ecg.r1)
    cor["time_gap"] = dict(rho=float(rho), p=float(p),
                           by_gap={int(g): float(v) for g, v in by_ecg.groupby("gap").r1.mean().items()})
    json.dump(cor, open(C.RESULTS_DIR / "identification_correlations.json", "w"), indent=2)
    agg = cmc.groupby("k").rate.mean()
    print(f"\nCMC: Rank-1 {agg[1]:.4f}, Rank-5 {agg[5]:.4f}, Rank-10 {agg[10]:.4f}")
    print(json.dumps(cor, indent=1))


if __name__ == "__main__":
    main()
