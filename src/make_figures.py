"""Рисунки для наукового звіту (results/figures/*.png, 300 dpi) з кешованих результатів.

Запуск (після src.run_experiment і src.identification):
    venv\\Scripts\\python -m src.make_figures
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C
from .features import bezier_curve, fit_bezier
from .preprocessing import hausdorff_matrix
from .run_experiment import build_dataset

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GRAY, LIGHT, INK, RED = "#8a8984", "#c3c2b7", "#52514e", "#e34948"
FIG = C.RESULTS_DIR / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ecebe8", "grid.linewidth": 0.6, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlesize": 10, "legend.frameon": False})
EX = (100, 0)        # приклад: запис 100, ЕКГ № 1
PAIR_EX = (100, 119)  # дві особи для рис. 4 (аналог рис. 2 статті)


def name(s) -> str:
    """Підпис особи (201 і 202 — одна людина)."""
    return "201+202" if int(s) == 201 else str(int(s))


def save(fig, fname: str) -> None:
    """Зберігає рисунок і закриває його."""
    fig.savefig(FIG / fname)
    plt.close(fig)
    print("  ", fname)


def fig_pipeline():
    """Рис. 1. Схема експерименту."""
    steps = [("MIT-BIH Arrhythmia\n47 осіб, 2 відведення\n360 Гц", LIGHT),
             ("10 ЕКГ по 10 с\nна особу\n(кожні 3 хв)", LIGHT), ("Фільтрація,\nR-піки\nPan-Tompkins", LIGHT),
             ("Дуга QRS\nгодографа\nвідв.1 × відв.2", "#cde2fb"),
             ("Репрезентативний\nцикл: медоїд\nза Хаусдорфом", "#cde2fb"),
             ("Крива Безьє:\n4 керувальні точки\n→ 8 ознак", "#cde2fb"),
             ("Нейромережа:\nпопарно, «один\nдо всіх», 47 класів", "#cde2fb")]
    fig, ax = plt.subplots(figsize=(11, 1.6))
    ax.set_axis_off()
    w, gap = 1.5, 0.22
    for i, (t, c) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec=INK, lw=0.8))
        ax.text(x + w / 2, 0.5, t, ha="center", va="center", fontsize=7)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap, 0.5), (x, 0.5), arrowstyle="-|>", mutation_scale=10, color=INK))
    ax.set_xlim(-0.05, len(steps) * (w + gap))
    ax.set_ylim(-0.1, 1.1)
    save(fig, "fig01_pipeline.png")


def fig_ecgs(ds):
    """Рис. 2. (а) розташування 10 тестових і 10 валідаційних ЕКГ у 30-хв записі; (б) одна ЕКГ, два відведення."""
    fig = plt.figure(figsize=(9, 4.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.6, 2], hspace=0.6)
    ax = fig.add_subplot(gs[0])
    for k, s in enumerate(C.ECG_STARTS_S):
        ax.barh(0, C.ECG_S / 60, left=s / 60, color=BLUE, height=0.6)
        ax.text((s + 5) / 60, 0.45, str(k + 1), ha="center", fontsize=7)
    for s in C.VAL_STARTS_S:
        ax.barh(0, C.ECG_S / 60, left=s / 60, color=ORANGE, height=0.6)
    ax.set(xlim=(0, 30.1), yticks=[], xlabel="Час запису, хв",
           title="(а) 10 тестових ЕКГ (сині, номери) і 10 валідаційних (помаранчеві) по 10 с у 30-хв записі")
    ax.grid(False)
    x = ds["signals"][EX].astype(float)
    t = np.arange(len(x)) / C.FS
    ax = fig.add_subplot(gs[1])
    meta = next(m for m in ds["meta"] if m["subject"] == EX[0])
    ax.plot(t, x[:, 0], color=BLUE, lw=0.8, label=f"відв. 1 ({meta['lead1']})")
    ax.plot(t, x[:, 1] - 2.0, color=ORANGE, lw=0.8, label=f"відв. 2 ({meta['lead2']}), зсув −2 мВ")
    r = ds["ecg"][EX[0]][EX[1]]["r"]
    for rr in r:
        ax.axvspan((rr - C.QRS_PRE_MS * C.FS / 1000) / C.FS, (rr + C.QRS_POST_MS * C.FS / 1000) / C.FS,
                   color=LIGHT, alpha=0.5, lw=0)
    ax.set(xlabel="Час, с", ylabel="мВ", title=f"(б) ЕКГ № {EX[1] + 1} запису {EX[0]}; сірим — вікна QRS "
                                                f"[R − {C.QRS_PRE_MS:.0f}, R + {C.QRS_POST_MS:.0f}] мс")
    ax.legend(loc="lower right", ncol=2, fontsize=7)
    save(fig, "fig02_ecgs.png")


def fig_hodograph(ds):
    """Рис. 3. (а) дуги QRS-годографа всіх циклів однієї ЕКГ і репрезентативна; (б) матриця Хаусдорфа."""
    arcs = ds["arcs"][EX].astype(float)
    rep = ds["ecg"][EX[0]][EX[1]]["rep"]
    H = hausdorff_matrix(arcs)
    meta = next(m for m in ds["meta"] if m["subject"] == EX[0])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for i, a in enumerate(arcs):
        ax[0].plot(a[:, 0], a[:, 1], color=LIGHT if i != rep else BLUE, lw=0.8 if i != rep else 2.2,
                   label="репрезентативний цикл" if i == rep else ("інші цикли" if i == 0 or (rep == 0 and i == 1) else None))
    ax[0].plot(*arcs[rep][0], "o", color=AQUA, ms=5, label="початок дуги (R − 60 мс)")
    ax[0].set(xlabel=f"відв. 1 ({meta['lead1']}), мВ", ylabel=f"відв. 2 ({meta['lead2']}), мВ",
              title=f"(а) дуги QRS-годографа, {len(arcs)} циклів ЕКГ")
    ax[0].legend(fontsize=7)
    im = ax[1].imshow(H, cmap="Blues_r")
    ax[1].axhline(rep, color=ORANGE, lw=1)
    ax[1].axvline(rep, color=ORANGE, lw=1)
    ax[1].set(title="(б) відстані Хаусдорфа; помаранчевий — медоїд", xlabel="цикл", ylabel="цикл")
    ax[1].grid(False)
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="мВ")
    save(fig, "fig03_hodograph.png")


def fig_bezier(ds):
    """Рис. 4. Апроксимація кривою Безьє: (а, б) дуги двох осіб і керувальні ламані (аналог рис. 2 статті);
    (в) 3D-варіант із часом як третьою віссю (аналог рис. 1 статті)."""
    fig = plt.figure(figsize=(11, 3.6))
    for j, (s, c) in enumerate(zip(PAIR_EX, (BLUE, ORANGE))):
        ax = fig.add_subplot(1, 3, j + 1)
        it = ds["ecg"][s][0]
        a = ds["arcs"][(s, 0)][it["rep"]].astype(float)
        ctrl = fit_bezier(a)
        curve = bezier_curve(ctrl)
        ax.plot(a[:, 0], a[:, 1], "o", ms=2.5, color=LIGHT, label="точки дуги QRS")
        ax.plot(curve[:, 0], curve[:, 1], color=c, lw=2, label="крива Безьє")
        ax.plot(ctrl[:, 0], ctrl[:, 1], "--s", color=INK, ms=5, lw=1, label="керувальні точки P0…P3")
        for k, (xx, yy) in enumerate(ctrl):
            ax.annotate(f"P{k}", (xx, yy), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set(title=f"({'аб'[j]}) особа {name(s)}", xlabel="відв. 1, мВ", ylabel="відв. 2, мВ")
        ax.legend(fontsize=7)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    for s, c in zip(PAIR_EX, (BLUE, ORANGE)):
        it = ds["ecg"][s][0]
        a = ds["arcs"][(s, 0)][it["rep"]].astype(float)
        t = np.linspace(-C.QRS_PRE_MS, C.QRS_POST_MS, len(a))
        P = np.c_[a, t]
        ctrl = fit_bezier(P)
        cu = bezier_curve(ctrl)
        ax.plot(cu[:, 0], cu[:, 1], cu[:, 2], color=c, lw=2, label=name(s))
        ax.plot(ctrl[:, 0], ctrl[:, 1], ctrl[:, 2], "--o", color=c, ms=4, lw=1)
    ax.set(xlabel="відв. 1", ylabel="відв. 2", zlabel="час, мс", title="(в) 3D: відв. 1 × відв. 2 × час")
    ax.legend(fontsize=7)
    save(fig, "fig04_bezier.png")


def fig_features(ds):
    """Рис. 5. Керувальні точки репрезентативних циклів 10 ЕКГ для 6 осіб: стабільність і розрізненність."""
    subs = [100, 101, 103, 106, 119, 231]
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3), sharex=False)
    for k in range(4):
        for s, c in zip(subs, cols):
            F = np.stack([it["F"][it["rep"]] for it in ds["ecg"][s] if len(it["F"])])
            ax[k].scatter(F[:, 2 * k], F[:, 2 * k + 1], s=14, color=c, edgecolor="white", lw=0.4,
                          label=name(s) if k == 0 else None)
        ax[k].set(title=f"P{k}", xlabel="відв. 1, мВ", ylabel="відв. 2, мВ" if k == 0 else "")
    fig.legend(loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), fontsize=8)
    save(fig, "fig05_control_points.png")


def fig_ann():
    """Рис. 6. (а) криві навчання SCG (47 класів, згортка 0); (б) ваги прихованого шару."""
    z = np.load(C.CACHE_DIR / f"main_seed{C.SEED}.npz")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax[0].plot(z["hist_epoch"], z["hist_train"], color=BLUE, label="навчання (85 %)")
    ax[0].plot(z["hist_epoch"], z["hist_val"], color=ORANGE, label="валідація (15 %)")
    ax[0].axvline(int(z["best_epoch"]), color=INK, ls=":")
    ax[0].set(yscale="log", xlabel="Епоха SCG", ylabel="Перехресна ентропія",
              title=f"(а) навчання, 47 класів, найкраща епоха {int(z['best_epoch'])}")
    ax[0].legend(fontsize=7)
    W = z["W1"]
    im = ax[1].imshow(W, cmap="RdBu_r", vmin=-np.abs(W).max(), vmax=np.abs(W).max(), aspect="auto")
    ax[1].set_xticks(range(W.shape[1]), [f"P{k // 2}{'xy'[k % 2]}" for k in range(W.shape[1])])
    ax[1].set(ylabel="прихований нейрон", title="(б) ваги W₁ (вхід — координати P0…P3)")
    ax[1].grid(False)
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    save(fig, "fig06_ann.png")


def fig_paper_vs_ours():
    """Рис. 7. Чутливість і специфічність: стаття vs наш (групи 7 і 5 осіб, усі 47)."""
    S = json.load(open(C.RESULTS_DIR / "summary.json", encoding="utf-8"))["summary"]
    blocks = [("Попарно,\n7 осіб", "g7_pair", C.PAPER["exp1_pair"]), ("«Один до всіх»,\n7 осіб", "g7_ova", C.PAPER["exp1_ova"]),
              ("Попарно,\n5 осіб", "g5_pair", C.PAPER["exp2_pair"]), ("«Один до всіх»,\n5 осіб", "g5_ova", C.PAPER["exp2_ova"]),
              ("Попарно,\n47 осіб", "pair", None), ("«Один до всіх»,\n47 осіб", "ova", None)]
    fig, ax = plt.subplots(figsize=(10, 3.3))
    x = np.arange(len(blocks))
    for j, (lab, key, c) in enumerate((("чутливість", "sens", BLUE), ("специфічність", "spec", AQUA))):
        m = [100 * S[f"{b}_{key}"]["mean"] for _, b, _ in blocks]
        lo = [100 * (S[f"{b}_{key}"]["mean"] - S[f"{b}_{key}"]["ci95"][0]) for _, b, _ in blocks]
        ax.bar(x + (j - 1.5) * 0.2, m, 0.2, yerr=lo, color=c, label=f"наш: {lab}", error_kw=dict(ecolor=INK, lw=0.8))
        pv = [p[key] if p else np.nan for _, _, p in blocks]
        ax.bar(x + (j + 0.5) * 0.2, pv, 0.2, color=c, alpha=0.35, hatch="//", label=f"стаття: {lab}")
    ax.set_xticks(x, [b[0] for b in blocks])
    ax.set(ylim=(50, 101), ylabel="%")
    ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig07_paper_vs_ours.png")


def fig_verification():
    """Рис. 8. Ідентифікація серед 47 осіб (згортка 0): розподіл softmax «свій/чужий», ROC, DET."""
    z = np.load(C.CACHE_DIR / f"main_seed{C.SEED}.npz")
    gen, imp = -z["genuine"], -z["impostor"]
    far, frr, eer = z["far"], z["frr"], float(z["eer"])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    bins = np.linspace(0, 1, 41)
    ax[0].hist(imp, bins=bins, color=ORANGE, alpha=0.55, density=True, label=f"чужі ({len(imp)})")
    ax[0].hist(gen, bins=bins, color=BLUE, alpha=0.55, density=True, label=f"свої ({len(gen)})")
    ax[0].axvline(-float(z["eer_thr"]), color=INK, ls="--", lw=1, label="поріг EER")
    ax[0].set(yscale="log", xlabel="P(особа | репрезентативний цикл)", ylabel="Щільність (лог.)", title="(а) свої vs чужі")
    ax[0].legend(fontsize=7)
    ax[1].plot(100 * far, 100 * (1 - frr), color=BLUE)
    ax[1].plot([0, 100], [0, 100], color=GRAY, ls=":")
    ax[1].set(xlabel="FAR, %", ylabel="GAR, %", title=f"(б) ROC, AUC = {np.trapezoid(1 - frr, far):.4f}")
    eps = 1e-3
    ax[2].plot(100 * np.clip(far, eps, 1), 100 * np.clip(frr, eps, 1), color=BLUE)
    ax[2].plot([100 * eer], [100 * eer], "o", color=ORANGE, label=f"EER = {100 * eer:.2f} %")
    ax[2].set(xscale="log", yscale="log", xlabel="FAR, % (лог.)", ylabel="FRR, % (лог.)", title="(в) DET")
    ax[2].legend(fontsize=7)
    save(fig, "fig08_verification.png")


def fig_cmc():
    """Рис. 9. Крива CMC ідентифікації серед 47 осіб."""
    c = pd.read_csv(C.RESULTS_DIR / "identification_cmc.csv").groupby("k").rate.agg(["mean", "std"]).loc[:20]
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.fill_between(c.index, 100 * (c["mean"] - c["std"]), 100 * (c["mean"] + c["std"]), color=BLUE, alpha=0.15, lw=0)
    ax.plot(c.index, 100 * c["mean"], "-o", color=BLUE, ms=3.5)
    ax.set(xlabel="Ранг k", ylabel="Ідентифіковано, %", xticks=[1, 5, 10, 15, 20])
    save(fig, "fig09_cmc.png")


def fig_per_subject():
    """Рис. 10. Rank-1 кожної особи (колір — друге відведення) і попарна точність."""
    pp = pd.read_csv(C.RESULTS_DIR / "identification_per_subject.csv").sort_values("rank1", ascending=False)
    col = {"V1": BLUE, "V2": ORANGE, "V5": AQUA, "V4": YELLOW, "MLII": MAGENTA}
    fig, ax = plt.subplots(figsize=(11, 3.2))
    x = np.arange(len(pp))
    ax.bar(x, 100 * pp.rank1, color=[col.get(l, GRAY) for l in pp.lead2], width=0.75)
    ax.plot(x, 100 * pp.pair_acc, "_", color=INK, ms=9, mew=2, label="попарна точність (середня по 46 парах)")
    ax.set_xticks(x, pp.patient.astype(str), rotation=90, fontsize=7)
    for l, c in col.items():
        ax.bar([0], [0], color=c, label=f"друге відв. {l}")
    ax.set(ylabel="%", title="Rank-1 серед 47 осіб (стовпці) і попарна точність (риски)")
    ax.legend(fontsize=7, ncol=6, loc="lower left")
    save(fig, "fig10_per_subject.png")


def fig_pair_matrix(ds):
    """Рис. 11. Матриця попарної точності 47 × 47 (середнє по 10 згортках)."""
    pw = pd.read_csv(C.RESULTS_DIR / "pairwise_all.csv")
    subs = ds["subjects"]
    idx = {s: i for i, s in enumerate(subs)}
    M = np.full((len(subs), len(subs)), np.nan)
    g = pw.groupby(["a", "b"])[["sens", "spec"]].mean()
    for (a, b), r in g.iterrows():
        M[idx[a], idx[b]] = r.sens
        M[idx[b], idx[a]] = r.spec
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(100 * M, cmap="Blues", vmin=50, vmax=100)
    ax.set_xticks(range(len(subs)), [name(s) for s in subs], rotation=90, fontsize=6)
    ax.set_yticks(range(len(subs)), [name(s) for s in subs], fontsize=6)
    ax.set(xlabel="суперник у парі", ylabel="особа (частка її ЕКГ, віднесених правильно)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="%")
    save(fig, "fig11_pair_matrix.png")


def fig_factors():
    """Рис. 12. Rank-1 особи vs внутрішньоособова мінливість і похибка апроксимації Безьє."""
    pp = pd.read_csv(C.RESULTS_DIR / "identification_per_subject.csv")
    cor = json.load(open(C.RESULTS_DIR / "identification_correlations.json"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    for a, col, lab in [(ax[0], "within_spread", "Мінливість керувальних точок між 10 ЕКГ\n(відносно міжособового розкиду)"),
                        (ax[1], "bezier_rmse", "Похибка апроксимації Безьє, мВ")]:
        a.scatter(pp[col], 100 * pp.rank1, s=22, color=BLUE, edgecolor="white", lw=0.6)
        for _, r in pp.iterrows():
            if r.rank1 < 0.5 or r[col] > pp[col].quantile(0.9):
                a.annotate(r.patient, (r[col], 100 * r.rank1), fontsize=6.5, xytext=(3, -3), textcoords="offset points")
        a.set(xlabel=lab, title=f"Спірмен ρ = {cor[col]['rho']:.2f}, p = {cor[col]['p']:.2g}")
    ax[0].set_ylabel("Rank-1, %")
    save(fig, "fig12_factors.png")


def fig_hard_pairs(ds):
    """Рис. 13. Найважче розрізнювані пари: репрезентативні дуги всіх 10 ЕКГ обох осіб."""
    hp = pd.read_csv(C.RESULTS_DIR / "pairwise_hardest.csv").head(3)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a_, (_, r) in zip(ax, hp.iterrows()):
        s1, s2 = map(int, r.key.split("–"))
        for s, c in ((s1, BLUE), (s2, ORANGE)):
            for e, it in enumerate(ds["ecg"][s]):
                if len(it["F"]):
                    arc = ds["arcs"][(s, e)][it["rep"]]
                    a_.plot(arc[:, 0], arc[:, 1], color=c, lw=0.9, alpha=0.7, label=name(s) if e == 0 else None)
        a_.set(title=f"{name(s1)} vs {name(s2)}: попарна точність {100 * r.pair_acc:.0f} %",
               xlabel="відв. 1, мВ", ylabel="відв. 2, мВ")
        a_.legend(fontsize=7)
    save(fig, "fig13_hard_pairs.png")


def fig_ablation():
    """Рис. 14. Абляції: Rank-1 серед 47 і чутливість «один до всіх»."""
    a = pd.read_csv(C.RESULTS_DIR / "ablation.csv")
    g = a.groupby("variant", sort=False).agg(r=("rank1", "mean"), rs=("rank1", "std"),
                                             o=("ova_sens", "mean"), os=("ova_sens", "std")).reset_index()
    y = np.arange(len(g))
    fig, ax = plt.subplots(1, 2, figsize=(11, 2.9), sharey=True)
    for a_, col, sd, title in [(ax[0], "r", "rs", "(а) Rank-1 серед 47 осіб, %"),
                               (ax[1], "o", "os", "(б) чутливість «один до всіх», %")]:
        a_.barh(y, 100 * g[col], xerr=100 * g[sd], color=[INK] + [BLUE] * (len(g) - 1), height=0.6,
                error_kw=dict(ecolor=GRAY, lw=0.8))
        a_.set(xlim=(0, 100), title=title)
    ax[0].set_yticks(y, g.variant, fontsize=8)
    ax[0].invert_yaxis()
    save(fig, "fig14_ablation.png")


def main() -> None:
    """Будує всі рисунки звіту."""
    FIG.mkdir(parents=True, exist_ok=True)
    ds = build_dataset()
    fig_pipeline()
    fig_ecgs(ds)
    fig_hodograph(ds)
    fig_bezier(ds)
    fig_features(ds)
    fig_ann()
    fig_paper_vs_ours()
    fig_verification()
    fig_cmc()
    fig_per_subject()
    fig_pair_matrix(ds)
    fig_factors()
    fig_hard_pairs(ds)
    fig_ablation()


if __name__ == "__main__":
    main()
