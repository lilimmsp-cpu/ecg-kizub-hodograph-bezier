"""Повний експеримент: MIT-BIH → 10 ЕКГ на особу → дуги QRS-годографа → Безьє (4 точки) → нейромережа.

Протокол статті: навчання — за всіма циклами однієї ЕКГ особи, ідентифікація — за репрезентативним
циклом (медоїд за Хаусдорфом) кожної з решти 9 ЕКГ. Seed k = номер навчальної ЕКГ (10 «згорток»).

Три режими класифікації тією самою нейромережею:
1. попарно (кожен з кожним, 1081 пара) — чутливість і специфічність, рівн. (1)–(2) статті;
2. «один до всіх» (47 бінарних мереж) — чутливість і специфічність;
3. ідентифікація серед усіх 47 осіб (softmax) — Rank-1, CMC, FAR/FRR/EER.
Додатково — випадкові групи по 7 і 5 осіб (як в експериментах статті).

Запуск: venv\\Scripts\\python -m src.run_experiment [--metric frechet]
"""
from __future__ import annotations

import itertools
import json
import pickle
import platform
import time

import numpy as np
import pandas as pd
import scipy
import wfdb
from scipy import stats

from . import config as C
from .classifiers import build_classifier
from .features import bezier_features, fit_error
from .metrics import verification_curves
from .preprocessing import (detection_quality, ecg_windows, ensure_database, load_record, match_symbols,
                            pan_tompkins, preprocess, qrs_arcs, representative)

SUBJECTS = [r for r in C.RECORDS if r not in C.SAME_SUBJECT]       # 47 осіб (202 = 201 → лише 201)


# ---------------------------------------------------------------- 1. дані
def build_base() -> dict:
    """Фільтрація всього запису, R-піки й типи ударів — один раз; зберігаються лише 10-с вікна (+1 с запасу).

    Не залежить від параметрів годографа, тому кешується в cache/base.pkl і використовується всіма варіантами.
    """
    path = C.CACHE_DIR / "base.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    ensure_database()
    base = {}
    pad = C.FS
    for s in SUBJECTS:
        raw, leads, ref, sym = load_record(s)
        x = preprocess(raw)
        r = pan_tompkins(x[:, 0])
        se, ppv = detection_quality(r, ref)
        btype = match_symbols(r, ref, sym)
        wins = {}
        for name, starts in (("ecg", C.ECG_STARTS_S), ("val", C.VAL_STARTS_S)):
            for e, (lo, hi) in enumerate(ecg_windows(starts)):
                m = (r >= lo) & (r < hi)
                wins[(name, e)] = dict(x=x[lo - pad:hi + pad].astype(np.float32), off=lo - pad,
                                       r=r[m] - (lo - pad), types=btype[m], lo=pad, hi=pad + hi - lo)
        types, counts = np.unique(btype[btype != "-"], return_counts=True)
        base[s] = dict(leads=leads, se=se, ppv=ppv, wins=wins,
                       dominant_type=types[np.argmax(counts)] if len(types) else "-",
                       dominant_share=float(counts.max() / counts.sum()) if len(counts) else 0.0)
        print(f"   запис {s}: {leads[0]}/{leads[1]}, Se={se:.4f}, +P={ppv:.4f}")
    C.CACHE_DIR.mkdir(exist_ok=True)
    pickle.dump(base, open(path, "wb"))
    return base


def build_dataset(mode: str = C.HODOGRAPH, pre: float = C.QRS_PRE_MS, post: float = C.QRS_POST_MS,
                  features: str = "bezier", keep: bool = False, metric: str = C.REP_METRIC) -> dict:
    """Для кожної особи і кожної з 10 тестових та 10 валідаційних ЕКГ: ознаки циклів і репрезентативний цикл.

    features = "bezier" (СТАТТЯ) або "raw" (точки дуги без апроксимації, абляція).
    metric — метрика вибору репрезентативного циклу: "hausdorff" (СТАТТЯ) або "frechet".
    Основний варіант кешується в cache/dataset_main.pkl (Хаусдорф) або cache/dataset_frechet.pkl разом із
    сигналами для дашборду.
    """
    main = (mode, pre, post, features) == (C.HODOGRAPH, C.QRS_PRE_MS, C.QRS_POST_MS, "bezier")
    path = C.CACHE_DIR / ("dataset_main.pkl" if metric == "hausdorff" else f"dataset_{metric}.pkl")
    if main and path.exists():
        return pickle.load(open(path, "rb"))
    base = build_base()
    ds = dict(subjects=SUBJECTS, ecg={}, val={}, meta=[], arcs={}, signals={})
    for s in SUBJECTS:
        b = base[s]
        errs = []
        for name in ("ecg", "val"):
            items = []
            for e in range(C.N_ECG):
                w = b["wins"][(name, e)]
                x = w["x"].astype(np.float64)
                rr = w["r"]                       # усі R усередині 10-с ЕКГ (запас 1 с покриває вікно QRS)
                arcs = qrs_arcs(x, rr, pre, post, mode=mode)
                F = bezier_features(arcs) if features == "bezier" else arcs.reshape(len(arcs), -1)
                rep = representative(arcs, metric)
                items.append(dict(F=F, rep=rep, r=rr - w["lo"], types=w["types"]))
                if name == "ecg" and features == "bezier" and len(arcs):
                    errs.append(fit_error(arcs).mean())
                if (keep or main) and name == "ecg":
                    ds["arcs"][(s, e)] = arcs.astype(np.float32)
                    ds["signals"][(s, e)] = w["x"][w["lo"]:w["hi"]]
            ds[name][s] = items
        ds["meta"].append(dict(subject=s, lead1=b["leads"][0], lead2=b["leads"][1], rpeak_Se=b["se"],
                               rpeak_PPV=b["ppv"], dominant_type=b["dominant_type"],
                               dominant_share=b["dominant_share"],
                               beats_per_ecg=float(np.mean([len(it["F"]) for it in ds["ecg"][s]])),
                               bezier_rmse=float(np.mean(errs)) if errs else np.nan))
    if main:
        C.CACHE_DIR.mkdir(exist_ok=True)
        pickle.dump(ds, open(path, "wb"))
    return ds


def split(ds: dict, k: int, subjects=None, part: str = "ecg", rep_mode: str = "rep", rng=None):
    """Навчання — усі цикли ЕКГ k; тест — репрезентативний цикл кожної з решти 9 ЕКГ (rep_mode="random" — випадковий)."""
    subjects = subjects if subjects is not None else ds["subjects"]
    Xtr = np.concatenate([ds[part][s][k]["F"] for s in subjects])
    ytr = np.concatenate([np.full(len(ds[part][s][k]["F"]), s) for s in subjects])
    Xte, yte, ete = [], [], []
    for s in subjects:
        for e, it in enumerate(ds[part][s]):
            if e == k or not len(it["F"]):
                continue
            j = it["rep"] if rep_mode == "rep" else int(rng.integers(len(it["F"])))
            Xte.append(it["F"][j])
            yte.append(s)
            ete.append(e)
    return Xtr, ytr, np.array(Xte), np.array(yte), np.array(ete)


# ---------------------------------------------------------------- 2. три режими класифікації
def identification(ds, k, seed, subjects=None, spec=C.CLASSIFIER, **kw) -> dict:
    """Ідентифікація серед усіх осіб групи (softmax): Rank-1, ранги, EER."""
    Xtr, ytr, Xte, yte, ete = split(ds, k, subjects, **kw)
    model = build_classifier(spec, Xtr.shape[1], seed)
    t_fit = model.fit(Xtr, ytr)
    t0 = time.perf_counter()
    D = model.scores(Xte, None, model.classes_)
    t_test = (time.perf_counter() - t0) / len(yte)
    own = np.searchsorted(model.classes_, yte)
    rank = (D < D[np.arange(len(yte)), own][:, None]).sum(1) + 1
    vc = verification_curves(D, yte, model.classes_)
    return dict(rank1=float((rank == 1).mean()), rank=rank, D=D, yte=yte, ete=ete, classes=model.classes_,
                eer=vc["eer"], vc=vc, fit_s=t_fit, test_s=t_test, model=model)


def pairwise(ds, k, seed, pairs, spec=C.CLASSIFIER) -> pd.DataFrame:
    """Попарна класифікація: для пари (a, b) — мережа на циклах ЕКГ k обох осіб, тест 9 + 9 репрезентативних.

    Чутливість = частка ЕКГ особи a, віднесених до a (рівн. 1); специфічність = частка ЕКГ b, віднесених до b (рівн. 2).
    """
    rows = []
    for a, b in pairs:
        Xtr, ytr, Xte, yte, _ = split(ds, k, [a, b])
        m = build_classifier(spec, Xtr.shape[1], seed)
        m.fit(Xtr, ytr)
        pred = m.classes_[m.predict_proba(Xte).argmax(1)]
        rows.append(dict(seed=k, a=a, b=b, sens=float((pred[yte == a] == a).mean()),
                         spec=float((pred[yte == b] == b).mean())))
    return pd.DataFrame(rows)


def one_vs_all(ds, k, seed, subjects=None, spec=C.CLASSIFIER, **kw) -> pd.DataFrame:
    """«Один до всіх»: для кожної особи — бінарна мережа «вона / решта»; чутливість і специфічність."""
    subjects = subjects if subjects is not None else ds["subjects"]
    Xtr, ytr, Xte, yte, _ = split(ds, k, subjects, **kw)
    rows = []
    for s in subjects:
        m = build_classifier(spec, Xtr.shape[1], seed)
        m.fit(Xtr, (ytr == s).astype(int))
        pos = m.predict_proba(Xte).argmax(1) == list(m.classes_).index(1)
        rows.append(dict(seed=k, subject=s, sens=float(pos[yte == s].mean()), spec=float((~pos[yte != s]).mean())))
    return pd.DataFrame(rows)


def summarize(v, paper=None) -> dict:
    """Середнє, SD, 95 % ДІ (t-розподіл); одновибірковий t-тест проти значення статті (у частках)."""
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    out = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), ci95=[float(v.mean() - h), float(v.mean() + h)],
               min=float(v.min()), max=float(v.max()), n=len(v))
    if paper is not None:
        t, p = stats.ttest_1samp(v, paper)
        out.update(paper=paper, t=float(t), p=float(p))
    return out


# ---------------------------------------------------------------- 3. головна функція
ABLATIONS = [
    ("Основний: 2D-годограф + Безьє (8 ознак)", dict()),
    ("3D: відв. 1 × відв. 2 × час + Безьє (12 ознак)", dict(mode="3d_time")),
    ("1D: лише MLII (час, амплітуда) + Безьє (8 ознак)", dict(mode="1d")),
    ("2D-годограф без апроксимації (102 точки дуги)", dict(features="raw")),
    ("Випадковий цикл замість репрезентативного", dict(rep_mode="random")),
]


def main(metric: str = C.REP_METRIC) -> None:
    """Усі режими для 10 згорток, групи 7 і 5 осіб, абляції; зберігає results/ і cache/.

    metric = "frechet" — той самий експеримент із вибором репрезентативного циклу за Фреше → results/frechet/.
    """
    R = C.RESULTS_DIR if metric == "hausdorff" else C.RESULTS_DIR / metric
    sfx = "" if metric == "hausdorff" else f"_{metric}"
    C.CACHE_DIR.mkdir(exist_ok=True)
    R.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"1) MIT-BIH: 47 осіб × 10 ЕКГ по 10 с, дуги QRS-годографа, Безьє; репрезентативний цикл — {metric} ...")
    ds = build_dataset(metric=metric)
    meta = pd.DataFrame(ds["meta"])
    meta.to_csv(R / "subjects_meta.csv", index=False)
    print(f"   R-піки Se = {meta.rpeak_Se.mean():.4f}, +P = {meta.rpeak_PPV.mean():.4f}; циклів на ЕКГ "
          f"{meta.beats_per_ecg.mean():.1f}; RMSE Безьє {meta.bezier_rmse.mean():.4f} мВ")

    print("2) Ідентифікація серед 47 осіб ...")
    ident_rows, main_res = [], None
    for k in C.SEEDS:
        r = identification(ds, k, k)
        far = float(np.interp(r["vc"]["eer_thr"], r["vc"]["thr"], r["vc"]["far"]))
        ident_rows.append(dict(seed=k, rank1=r["rank1"], eer=r["eer"], far_at_eer=far, fit_s=r["fit_s"],
                               test_ms=1000 * r["test_s"], epochs=r["model"].n_epochs_))
        if k == C.SEED:
            main_res = r
        print(f"   ЕКГ {k} для навчання: Rank-1 {r['rank1']:.4f}, EER {r['eer']:.4f}")
    ident = pd.DataFrame(ident_rows)
    ident.to_csv(R / "identification_all_seeds.csv", index=False)

    print("3) Попарно (1081 пара × 10) ...")
    pairs = list(itertools.combinations(ds["subjects"], 2))
    pw = pd.concat([pairwise(ds, k, k, pairs) for k in C.SEEDS], ignore_index=True)
    pw.to_csv(R / "pairwise_all.csv", index=False)
    print(f"   чутливість {pw.sens.mean():.4f}, специфічність {pw.spec.mean():.4f}")

    print("4) «Один до всіх» (47 × 10) ...")
    ova = pd.concat([one_vs_all(ds, k, k) for k in C.SEEDS], ignore_index=True)
    ova.to_csv(R / "one_vs_all_all.csv", index=False)
    print(f"   чутливість {ova.sens.mean():.4f}, специфічність {ova.spec.mean():.4f}")

    print("5) Випадкові групи по 7 і 5 осіб (як у статті) ...")
    rng = np.random.default_rng(C.SEED)
    grows = []
    pw_idx = pw.set_index(["a", "b", "seed"])
    for size in C.GROUP_SIZES:
        for g in range(C.N_GROUPS):
            grp = sorted(rng.choice(ds["subjects"], size, replace=False).tolist())
            gp = list(itertools.combinations(grp, 2))
            for k in C.SEEDS:
                p_ = pw_idx.loc[[(a, b, k) for a, b in gp]]
                o_ = one_vs_all(ds, k, k, grp)
                i_ = identification(ds, k, k, grp)
                grows.append(dict(size=size, group=g, seed=k, members=" ".join(map(str, grp)),
                                  pair_sens=p_.sens.mean(), pair_spec=p_.spec.mean(),
                                  ova_sens=o_.sens.mean(), ova_spec=o_.spec.mean(), rank1=i_["rank1"]))
        gg = pd.DataFrame(grows)
        gg = gg[gg["size"] == size]
        print(f"   n = {size}: попарно {gg.pair_sens.mean():.4f}/{gg.pair_spec.mean():.4f}, "
              f"один-до-всіх {gg.ova_sens.mean():.4f}/{gg.ova_spec.mean():.4f}, Rank-1 {gg.rank1.mean():.4f}")
    groups = pd.DataFrame(grows)
    groups.to_csv(R / "groups_7_5.csv", index=False)

    print("6) Абляції (ідентифікація серед 47 і «один до всіх», 10 згорток) ...")
    abl = []
    for name, kw in ABLATIONS:
        rep_mode = kw.pop("rep_mode", "rep")
        d_ = ds if not kw else build_dataset(metric=metric, **kw)
        for k in C.SEEDS:
            r = identification(d_, k, k, rep_mode=rep_mode, rng=np.random.default_rng(k))
            o = one_vs_all(d_, k, k, rep_mode=rep_mode, rng=np.random.default_rng(k))
            abl.append(dict(variant=name, seed=k, rank1=r["rank1"], eer=r["eer"], ova_sens=o.sens.mean(),
                            ova_spec=o.spec.mean()))
        a = pd.DataFrame(abl)
        a = a[a.variant == name]
        print(f"   {name}: Rank-1 {a.rank1.mean():.4f}, EER {a.eer.mean():.4f}, OvA {a.ova_sens.mean():.4f}")
    pd.DataFrame(abl).to_csv(R / "ablation.csv", index=False)

    # ---- зведення
    per_seed_pw = pw.groupby("seed")[["sens", "spec"]].mean()
    per_seed_ova = ova.groupby("seed")[["sens", "spec"]].mean()
    gm = groups.groupby(["size", "seed"])[["pair_sens", "pair_spec", "ova_sens", "ova_spec", "rank1"]].mean()
    P = C.PAPER
    summ = dict(
        pair_sens=summarize(per_seed_pw.sens), pair_spec=summarize(per_seed_pw.spec),
        ova_sens=summarize(per_seed_ova.sens), ova_spec=summarize(per_seed_ova.spec),
        rank1=summarize(ident.rank1), eer=summarize(ident.eer), far_at_eer=summarize(ident.far_at_eer),
        fit_s=summarize(ident.fit_s), test_ms=summarize(ident.test_ms),
        g7_pair_sens=summarize(gm.loc[7].pair_sens, P["exp1_pair"]["sens"] / 100),
        g7_pair_spec=summarize(gm.loc[7].pair_spec, P["exp1_pair"]["spec"] / 100),
        g7_ova_sens=summarize(gm.loc[7].ova_sens, P["exp1_ova"]["sens"] / 100),
        g7_ova_spec=summarize(gm.loc[7].ova_spec, P["exp1_ova"]["spec"] / 100),
        g7_rank1=summarize(gm.loc[7].rank1),
        g5_pair_sens=summarize(gm.loc[5].pair_sens, P["exp2_pair"]["sens"] / 100),
        g5_pair_spec=summarize(gm.loc[5].pair_spec, P["exp2_pair"]["spec"] / 100),
        g5_ova_sens=summarize(gm.loc[5].ova_sens, P["exp2_ova"]["sens"] / 100),
        g5_ova_spec=summarize(gm.loc[5].ova_spec, P["exp2_ova"]["spec"] / 100),
        g5_rank1=summarize(gm.loc[5].rank1),
        n_subjects=len(ds["subjects"]), n_pairs=len(pairs), n_queries=int(len(main_res["yte"])),
        classifier=main_res["model"].describe(),
    )
    m = main_res["model"]
    np.savez_compressed(C.CACHE_DIR / f"main_seed{C.SEED}{sfx}.npz", D=main_res["D"], yte=main_res["yte"],
                        ete=main_res["ete"], classes=main_res["classes"], rank=main_res["rank"],
                        W1=m.hidden_weights(), hist_epoch=np.array(m.history["epoch"]),
                        hist_train=np.array(m.history["train"]), hist_val=np.array(m.history["val"]),
                        best_epoch=m.best_epoch_, thr=main_res["vc"]["thr"], far=main_res["vc"]["far"],
                        frr=main_res["vc"]["frr"], genuine=main_res["vc"]["genuine"],
                        impostor=main_res["vc"]["impostor"], eer=main_res["vc"]["eer"],
                        eer_thr=main_res["vc"]["eer_thr"])
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               pandas=pd.__version__, wfdb=wfdb.__version__, platform=platform.platform())
    cfg = {k: getattr(C, k) for k in dir(C) if k.isupper() and not k.endswith("_DIR") and k not in ("ROOT", "MITDB_LOCAL")}
    json.dump(dict(summary=summ, rep_metric=metric, config=cfg, environment=env, runtime_s=time.time() - t0),
              open(R / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Готово за {time.time() - t0:.1f} с")


if __name__ == "__main__":
    import sys
    main(sys.argv[sys.argv.index("--metric") + 1] if "--metric" in sys.argv else C.REP_METRIC)
