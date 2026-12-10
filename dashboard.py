"""Науковий дашборд: відтворення Вишневський, Романенко, Кізуб (2016) «Використання електрокардіограм
і їх характеристик для ідентифікації особи» на базі MIT-BIH Arrhythmia.

Запуск:  venv\\Scripts\\streamlit run dashboard.py
Усі дані беруться з кешу (`cache/`, `results/`), створеного `python -m src.run_experiment` і `src.identification`.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import config as C
from src.features import bezier_curve, feature_names, fit_bezier
from src.metrics import verification_curves

st.set_page_config(page_title="ECG · годограф QRS + Безьє (Кізуб, 2016)", page_icon="❤️", layout="wide")


# ----------------------------------------------------------------------------- кеш при першому запуску
def _dataset():
    from src.run_experiment import build_dataset
    build_dataset()


def _run_experiment():
    from src import run_experiment
    run_experiment.main()


def _identification():
    from src import identification
    identification.main()


CACHE_STEPS = [
    ("Дуги QRS-годографа 47 осіб (~1 хв, з завантаженням MIT-BIH)",
     lambda: not (C.CACHE_DIR / "dataset_main.pkl").exists(), _dataset),
    ("Експеримент: 3 режими, групи 7/5, абляції (~6 хв)", lambda: not all(
        p.exists() for p in (C.CACHE_DIR / f"main_seed{C.SEED}.npz", C.RESULTS_DIR / "summary.json")), _run_experiment),
    ("Аналіз 47 осіб (~1 хв)", lambda: not (C.RESULTS_DIR / "identification_per_subject.csv").exists(),
     _identification),
]


def ensure_cache() -> None:
    """Якщо кешу чи результатів немає (наприклад, на Streamlit Cloud без cache/), перераховує їх один раз.

    Дані завантажуються з PhysioNet автоматично; у репозиторії кеш уже є, тож зазвичай ця функція нічого не робить.
    """
    steps = [(label, fn) for label, need, fn in CACHE_STEPS if need()]
    if not steps:
        return
    with st.status("Кешу немає — перераховую результати (лише при першому запуску)…", expanded=True) as box:
        for label, fn in steps:
            box.write(label)
            fn()
        box.update(label="Кеш створено", state="complete")
    st.cache_data.clear()


ensure_cache()

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GRAY, LIGHT_GRAY, INK = "#8a8984", "#c3c2b7", "#52514e"
SEQ_BLUE = [[0, "#f0efec"], [0.25, "#9ec5f4"], [0.5, "#3987e5"], [0.75, "#1c5cab"], [1, "#0d366b"]]
DIVERGING = [[0, "#e34948"], [0.5, "#f0efec"], [1, BLUE]]
LEAD_COLOR = {"V1": BLUE, "V2": ORANGE, "V5": AQUA, "V4": YELLOW, "MLII": MAGENTA}


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    """Єдиний стриманий стиль графіків."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=70, b=10), template="plotly_white",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0), font=dict(size=13),
                      title=dict(y=0.98, yanchor="top"))
    fig.update_xaxes(gridcolor="#ecebe8", zeroline=False)
    fig.update_yaxes(gridcolor="#ecebe8", zeroline=False)
    return fig


def name(s) -> str:
    """Підпис особи (201 і 202 — одна людина)."""
    return "201+202" if int(s) == 201 else str(int(s))


# ----------------------------------------------------------------------------- дані
@st.cache_data
def load_summary():
    """Зведені метрики, конфігурація та середовище."""
    return json.load(open(C.RESULTS_DIR / "summary.json", encoding="utf-8"))


@st.cache_data
def load_tables():
    """Результати по згортках, попарно, «один до всіх», групи, абляції, валідація, метадані осіб."""
    r = C.RESULTS_DIR
    return {k: pd.read_csv(r / f"{k}.csv") for k in
            ("identification_all_seeds", "pairwise_all", "one_vs_all_all", "groups_7_5", "ablation",
             "validation_grid", "subjects_meta", "identification_per_subject", "identification_cmc",
             "identification_top_confusions", "pairwise_hardest", "identification_per_query")}


@st.cache_data
def load_main():
    """Детальні результати згортки 0 (ідентифікація серед 47 осіб)."""
    z = np.load(C.CACHE_DIR / f"main_seed{C.SEED}.npz")
    return {k: z[k] for k in z.files}


@st.cache_resource
def load_dataset():
    """Дуги QRS-годографа, сигнали 10-с ЕКГ, ознаки й репрезентативні цикли."""
    return pickle.load(open(C.CACHE_DIR / "dataset_main.pkl", "rb"))


summary = load_summary()
S = summary["summary"]
T = load_tables()
M = load_main()
DS = load_dataset()
SUBJ = DS["subjects"]
META = T["subjects_meta"].set_index("subject")

st.title("Ідентифікація за формою QRS-годографа і кривою Безьє — відтворення")
st.caption("Вишневський В. В., Романенко Т. М., Кізуб Л. А. *Використання електрокардіограм і їх характеристик для "
           "ідентифікації особи.* Вісник Вінницького політехнічного інституту, 2016, № 5, с. 7–10 · "
           "База: MIT-BIH Arrhythmia (PhysioNet), 47 осіб, 2 відведення")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Огляд і метрики", "🫀 ЕКГ, годограф і крива Безьє", "🧮 Класифікатор",
                                        "📏 Оцінки та верифікація", "🧑‍🤝‍🧑 Ідентифікація 47 осіб"])


def pct(d, k="mean"):
    """Відсоток із 2 знаками."""
    return f"{100 * d[k]:.2f}"


def ci(d):
    """«середнє (95 % ДІ)»."""
    return f"{100 * d['mean']:.2f} (95% ДІ {100 * d['ci95'][0]:.2f}–{100 * d['ci95'][1]:.2f})"


# ============================================================================ Вкладка 1
with tab1:
    c = st.columns(5)
    c[0].metric("Попарно: чутл. / спец. (7 осіб)", f"{pct(S['g7_pair_sens'])} / {pct(S['g7_pair_spec'])}%",
                f"{100 * S['g7_pair_sens']['mean'] - C.PAPER['exp1_pair']['sens']:+.2f} п.п. до статті")
    c[1].metric("«Один до всіх»: чутл. (7 осіб)", f"{pct(S['g7_ova_sens'])}%",
                f"{100 * S['g7_ova_sens']['mean'] - C.PAPER['exp1_ova']['sens']:+.2f} п.п. до статті")
    c[2].metric("Попарно: чутл. (47 осіб)", f"{pct(S['pair_sens'])}%", help="1081 пара × 10 згорток")
    c[3].metric("Rank-1 серед 47 осіб", f"{pct(S['rank1'])}%", help="Нейромережа з 47 виходами")
    c[4].metric("EER (47 осіб)", f"{pct(S['eer'])}%", help="У статті верифікацію не наведено")
    st.caption("Протокол статті: навчання — за всіма циклами однієї ЕКГ особи, ідентифікація — за репрезентативним "
               "циклом кожної з решти 9 ЕКГ; 10 згорток (кожна ЕКГ по черзі навчальна). Групи по 7 і 5 осіб — "
               f"{C.N_GROUPS} випадкових груп кожного розміру.")

    st.subheader("Стаття vs наш експеримент")
    rows = []
    for key, grp, n in (("exp1", "g7", 7), ("exp2", "g5", 5)):
        for mode, lab in (("pair", "попарно"), ("ova", "«один до всіх»")):
            p = C.PAPER[f"{key}_{mode}"]
            for m_, ml in (("sens", "чутливість"), ("spec", "специфічність")):
                d = S[f"{grp}_{mode}_{m_}"]
                rows.append([f"Експ. {key[-1]} ({p['leads']}), {n} осіб, {lab}: {ml}, %", f"{p[m_]:.2f}", ci(d),
                             f"t = {d['t']:.2f}, p = {d['p']:.2g}"])
    for mode, lab in (("pair", "попарно"), ("ova", "«один до всіх»")):
        for m_, ml in (("sens", "чутливість"), ("spec", "специфічність")):
            rows.append([f"Усі 47 осіб, {lab}: {ml}, %", "—", ci(S[f"{mode}_{m_}"]), "у статті немає"])
    rows += [["Ідентифікація серед 47: Rank-1, %", "—", ci(S["rank1"]), "у статті немає"],
             ["Ідентифікація серед 47: EER, %", "—", ci(S["eer"]), "у статті немає"]]
    st.dataframe(pd.DataFrame(rows, columns=["Показник", "Стаття", "Наш експеримент", "t-тест"]),
                 hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        labels = ["попарно, 7", "один-до-всіх, 7", "попарно, 5", "один-до-всіх, 5"]
        keys = [("g7_pair", "exp1_pair"), ("g7_ova", "exp1_ova"), ("g5_pair", "exp2_pair"), ("g5_ova", "exp2_ova")]
        fig = go.Figure()
        for m_, ml, c_ in (("sens", "чутливість", BLUE), ("spec", "специфічність", AQUA)):
            fig.add_trace(go.Bar(x=labels, y=[100 * S[f"{a}_{m_}"]["mean"] for a, _ in keys], name=f"наш: {ml}",
                                 marker_color=c_))
            fig.add_trace(go.Bar(x=labels, y=[C.PAPER[b][m_] for _, b in keys], name=f"стаття: {ml}",
                                 marker_color=c_, opacity=0.35, marker_pattern_shape="/"))
        fig.update_layout(title="Чутливість і специфічність: стаття vs наш (MIT-BIH)", yaxis_range=[50, 101],
                          yaxis_title="%", bargap=0.2)
        st.plotly_chart(style(fig), width="stretch")
    with right:
        ab = T["ablation"].groupby("variant", sort=False).agg(r=("rank1", "mean"), rs=("rank1", "std"),
                                                             o=("ova_sens", "mean")).reset_index()
        fig = go.Figure(go.Bar(y=ab.variant, x=100 * ab.r, orientation="h",
                               marker_color=[INK] + [BLUE] * (len(ab) - 1),
                               error_x=dict(type="data", array=100 * ab.rs, color=GRAY),
                               text=[f"{100 * v:.1f}%  (OvA {100 * o:.1f}%)" for v, o in zip(ab.r, ab.o)],
                               textposition="inside", insidetextanchor="end", textfont=dict(color="white")))
        fig.update_layout(title="Абляції: Rank-1 серед 47 осіб (± SD)", xaxis_range=[0, 100],
                          yaxis_autorange="reversed", xaxis_title="Rank-1, %")
        st.plotly_chart(style(fig), width="stretch")

    st.subheader("Результати по кожній згортці (номер навчальної ЕКГ)")
    pw = T["pairwise_all"].groupby("seed")[["sens", "spec"]].mean()
    ov = T["one_vs_all_all"].groupby("seed")[["sens", "spec"]].mean()
    tb = T["identification_all_seeds"].set_index("seed")[["rank1", "eer", "epochs", "fit_s"]].join(
        pw.add_prefix("pair_")).join(ov.add_prefix("ova_")).reset_index()
    for col in ["rank1", "eer", "pair_sens", "pair_spec", "ova_sens", "ova_spec"]:
        tb[col] = (100 * tb[col]).round(2)
    tb["seed"] += 1
    tb["fit_s"] = (1000 * tb["fit_s"]).round(0)
    tb.columns = ["Навч. ЕКГ №", "Rank-1, %", "EER, %", "Епох", "Навчання, мс", "Попарно чутл., %",
                  "Попарно спец., %", "OvA чутл., %", "OvA спец., %"]
    st.dataframe(tb, hide_index=True, width="stretch")

    with st.expander("Вибір невизначених параметрів (лише валідаційні 10-с ЕКГ між тестовими)"):
        v = T["validation_grid"].pivot_table(index=["qrs_pre_ms", "qrs_post_ms"], columns="hidden",
                                             values="val_rank1").mul(100).round(1)
        st.write("Валідаційний Rank-1 серед 47 осіб, %: рядки — вікно QRS [R − pre, R + post] мс, стовпці — "
                 "нейронів у прихованому шарі. Обрано 60/80 мс і 20 нейронів (правило однієї стандартної похибки).")
        st.dataframe(v, width="stretch")
    with st.expander("Якість детекції R-піків і склад відведень"):
        mt = T["subjects_meta"].copy()
        st.write(f"Pan-Tompkins проти анотацій MIT-BIH: Se = **{100 * mt.rpeak_Se.mean():.2f}%**, "
                 f"+P = **{100 * mt.rpeak_PPV.mean():.2f}%**. Друге відведення: "
                 + ", ".join(f"{k} — {v}" for k, v in mt.lead2.value_counts().items()) + ".")
        st.dataframe(mt.round(4), hide_index=True, width="stretch")
    with st.expander("Параметри та середовище (для відтворюваності)"):
        st.json({"config": summary["config"], "environment": summary["environment"]})

# ============================================================================ Вкладка 2
with tab2:
    c = st.columns([1, 1, 2])
    s = c[0].selectbox("Особа (запис MIT-BIH)", SUBJ, format_func=name, index=SUBJ.index(100))
    e = c[1].selectbox("ЕКГ", list(range(C.N_ECG)), format_func=lambda k: f"№ {k + 1} ({C.ECG_STARTS_S[k] // 60} хв)")
    it = DS["ecg"][s][e]
    arcs = DS["arcs"][(s, e)].astype(float)
    rep = it["rep"]
    m_ = META.loc[s]
    k = st.columns(5)
    k[0].metric("Відведення", f"{m_.lead1} × {m_.lead2}")
    k[1].metric("Циклів у ЕКГ", len(arcs))
    k[2].metric("Репрезентативний цикл", f"№ {rep + 1}", help="Медоїд за метрикою Хаусдорфа")
    k[3].metric("Домінантний тип удару", m_.dominant_type, help=f"{100 * m_.dominant_share:.1f}% ударів запису")
    k[4].metric("RMSE Безьє (особа)", f"{m_.bezier_rmse:.3f} мВ")

    x = DS["signals"][(s, e)].astype(float)
    t = np.arange(len(x)) / C.FS
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=(f"Відведення 1 ({m_.lead1})", f"Відведення 2 ({m_.lead2})"))
    for j, c_ in ((0, BLUE), (1, ORANGE)):
        fig.add_trace(go.Scatter(x=t, y=x[:, j], line=dict(color=c_, width=1.2), showlegend=False), j + 1, 1)
    for i, rr in enumerate(it["r"]):
        for row in (1, 2):
            fig.add_vrect(x0=(rr - C.QRS_PRE_MS * C.FS / 1000) / C.FS, x1=(rr + C.QRS_POST_MS * C.FS / 1000) / C.FS,
                          fillcolor=AQUA if i == rep else LIGHT_GRAY, opacity=0.35 if i == rep else 0.25,
                          line_width=0, row=row, col=1)
    fig.update_xaxes(title_text="Час, с", row=2, col=1)
    fig.update_yaxes(title_text="мВ")
    st.plotly_chart(style(fig, 420).update_layout(title="10-секундна ЕКГ; сірим — вікна QRS, зеленим — "
                                                        "репрезентативний цикл"), width="stretch")

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for i, a in enumerate(arcs):
            fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="lines", line=dict(color=LIGHT_GRAY, width=1),
                                     showlegend=i == 0, name="усі цикли", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=arcs[rep][:, 0], y=arcs[rep][:, 1], mode="lines", name="репрезентативний",
                                 line=dict(color=BLUE, width=3)))
        fig.update_layout(title="Дуги QRS-годографа (відв. 1 × відв. 2)", xaxis_title=f"{m_.lead1}, мВ",
                          yaxis_title=f"{m_.lead2}, мВ")
        st.plotly_chart(style(fig, 420), width="stretch")
    with right:
        cyc = st.slider("Цикл для апроксимації", 1, len(arcs), rep + 1) - 1
        a = arcs[cyc]
        ctrl = fit_bezier(a)
        cu = bezier_curve(ctrl)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="markers", marker=dict(color=LIGHT_GRAY, size=6),
                                 name="точки дуги"))
        fig.add_trace(go.Scatter(x=cu[:, 0], y=cu[:, 1], mode="lines", line=dict(color=BLUE, width=3),
                                 name="крива Безьє"))
        fig.add_trace(go.Scatter(x=ctrl[:, 0], y=ctrl[:, 1], mode="lines+markers+text", text=[f"P{i}" for i in range(4)],
                                 textposition="top right", line=dict(color=INK, dash="dash", width=1.5),
                                 marker=dict(size=10, symbol="square"), name="керувальні точки"))
        fig.update_layout(title=f"Апроксимація циклу № {cyc + 1} кубічною кривою Безьє",
                          xaxis_title=f"{m_.lead1}, мВ", yaxis_title=f"{m_.lead2}, мВ")
        st.plotly_chart(style(fig, 420), width="stretch")
    st.dataframe(pd.DataFrame([ctrl.ravel()], columns=feature_names(2)).round(4), hide_index=True, width="stretch")

    st.subheader("Репрезентативні дуги всіх 10 ЕКГ особи і їхні 3D-годографи (з часом)")
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for ee, it2 in enumerate(DS["ecg"][s]):
            if len(it2["F"]):
                a2 = DS["arcs"][(s, ee)][it2["rep"]]
                fig.add_trace(go.Scatter(x=a2[:, 0], y=a2[:, 1], mode="lines", name=f"ЕКГ {ee + 1}",
                                         line=dict(width=3 if ee == e else 1.5, color=BLUE if ee == e else None)))
        fig.update_layout(title="Стабільність форми: репрезентативні дуги 10 ЕКГ", xaxis_title=f"{m_.lead1}, мВ",
                          yaxis_title=f"{m_.lead2}, мВ")
        st.plotly_chart(style(fig, 440), width="stretch")
    with right:
        tt = np.linspace(-C.QRS_PRE_MS, C.QRS_POST_MS, arcs.shape[1])
        fig = go.Figure()
        P3 = np.c_[arcs[rep], tt]
        c3 = fit_bezier(P3)
        cu3 = bezier_curve(c3)
        fig.add_trace(go.Scatter3d(x=P3[:, 0], y=P3[:, 1], z=P3[:, 2], mode="markers", marker=dict(size=2, color=GRAY),
                                   name="точки дуги"))
        fig.add_trace(go.Scatter3d(x=cu3[:, 0], y=cu3[:, 1], z=cu3[:, 2], mode="lines", line=dict(color=BLUE, width=6),
                                   name="Безьє"))
        fig.add_trace(go.Scatter3d(x=c3[:, 0], y=c3[:, 1], z=c3[:, 2], mode="lines+markers",
                                   line=dict(color=INK, dash="dash"), marker=dict(size=4), name="керувальні точки"))
        fig.update_layout(title="3D-варіант (як рис. 1 статті): відв. 1 × відв. 2 × час",
                          scene=dict(xaxis_title=m_.lead1, yaxis_title=m_.lead2, zaxis_title="мс", aspectmode="cube"))
        st.plotly_chart(style(fig, 440), width="stretch")

# ============================================================================ Вкладка 3
with tab3:
    st.subheader("Класифікатор статті")
    st.caption("Окремий блок коду `src/classifiers/patternnet_scg.py`; параметри — `config.CLASSIFIER`. "
               "Та сама мережа використовується в усіх трьох режимах: попарно, «один до всіх», 47 класів.")
    st.dataframe(pd.DataFrame(list(S["classifier"].items()), columns=["Пункт", "Значення"]), hide_index=True,
                 width="stretch")
    st.subheader("Специфіка класифікатора: навчання і ваги (47 класів, згортка 1)")
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=M["hist_epoch"], y=M["hist_train"], name="навчання", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=M["hist_epoch"], y=M["hist_val"], name="валідація", line=dict(color=ORANGE)))
        fig.add_vline(x=int(M["best_epoch"]), line_dash="dot", line_color=INK,
                      annotation_text=f"найкраща епоха {int(M['best_epoch'])}")
        fig.update_layout(title="Перехресна ентропія по епохах SCG", yaxis_type="log", xaxis_title="Епоха")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        W = M["W1"]
        fig = go.Figure(go.Heatmap(z=W, x=feature_names(2), y=[f"h{i + 1}" for i in range(W.shape[0])],
                                   colorscale=DIVERGING, zmid=0))
        fig.update_layout(title=f"Ваги прихованого шару W₁ ({W.shape[0]} × {W.shape[1]})", xaxis_title="Ознака")
        st.plotly_chart(style(fig), width="stretch")
    imp = np.abs(W).mean(0)
    fig = go.Figure(go.Bar(x=feature_names(2), y=imp, marker_color=BLUE))
    fig.update_layout(title="Середній |W₁| для кожної координати керувальних точок", yaxis_title="|вага|")
    st.plotly_chart(style(fig, 300), width="stretch")

    st.subheader("Залежність від розміру групи: чим менше осіб, тим легше")
    g = T["groups_7_5"]
    fig = go.Figure()
    for size, c_ in ((7, BLUE), (5, ORANGE)):
        gg = g[g["size"] == size].groupby("group")[["ova_sens", "pair_sens", "rank1"]].mean()
        fig.add_trace(go.Box(y=100 * gg.ova_sens, name=f"{size} осіб: OvA чутл.", marker_color=c_, boxpoints="all"))
        fig.add_trace(go.Box(y=100 * gg.pair_sens, name=f"{size} осіб: попарно", marker_color=c_, opacity=0.5,
                             boxpoints="all"))
    fig.add_hline(y=C.PAPER["exp1_ova"]["sens"], line_dash="dot", line_color=BLUE, annotation_text="стаття, 7: OvA 83.86%")
    fig.add_hline(y=C.PAPER["exp2_ova"]["sens"], line_dash="dot", line_color=ORANGE, annotation_text="стаття, 5: OvA 87%")
    fig.update_layout(title=f"Розподіл по {C.N_GROUPS} випадкових групах (середнє по 10 згортках)", yaxis_title="%",
                      showlegend=False)
    st.plotly_chart(style(fig, 420), width="stretch")

# ============================================================================ Вкладка 4
with tab4:
    yte, cls = M["yte"], M["classes"]
    P = -M["D"].astype(float)
    vc = verification_curves(-P, yte, cls)
    thr = st.slider("Поріг прийняття: P(заявлена особа) ≥ поріг", 0.0, 1.0, float(-vc["eer_thr"]), 0.01)
    gen, imp = -vc["genuine"], -vc["impostor"]
    far, frr = float((imp >= thr).mean()), float((gen < thr).mean())
    pred = cls[P.argmax(1)]
    k = st.columns(4)
    k[0].metric("Rank-1 (47 осіб)", f"{100 * (pred == yte).mean():.2f}%")
    k[1].metric("EER", f"{100 * vc['eer']:.2f}%")
    k[2].metric("FAR при порозі", f"{100 * far:.2f}%")
    k[3].metric("FRR при порозі", f"{100 * frr:.2f}%")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=gen, histnorm="probability density", name=f"свої ({len(gen)})", marker_color=BLUE,
                               opacity=0.45, xbins=dict(start=0, end=1, size=0.025)))
    fig.add_trace(go.Histogram(x=imp, histnorm="probability density", name=f"чужі ({len(imp)})", marker_color=ORANGE,
                               opacity=0.45, xbins=dict(start=0, end=1, size=0.025)))
    fig.add_vline(x=thr, line_dash="dash", line_color=INK, annotation_text=f"поріг {thr:.2f}")
    fig.update_layout(barmode="overlay", yaxis_type="log", xaxis_title="P(заявлена особа | репрезентативний цикл)",
                      title="1. «Свої» проти «чужих» (згортка 1)")
    st.plotly_chart(style(fig, 380), width="stretch")

    st.subheader("2. Порівняння двох осіб")
    hp = T["pairwise_hardest"]
    a0, b0 = map(int, hp.key.iloc[0].split("–"))
    c = st.columns(2)
    a = c[0].selectbox("Особа A", SUBJ, format_func=name, index=SUBJ.index(a0), key="pa")
    b = c[1].selectbox("Особа B", SUBJ, format_func=name, index=SUBJ.index(b0 if b0 != a else SUBJ[0]), key=f"pb_{a}")
    pw = T["pairwise_all"]
    sel = pw[((pw.a == a) & (pw.b == b)) | ((pw.a == b) & (pw.b == a))]
    acc_a = np.where(sel.a == a, sel.sens, sel.spec).mean() if len(sel) else np.nan
    acc_b = np.where(sel.a == b, sel.sens, sel.spec).mean() if len(sel) else np.nan
    k = st.columns(3)
    k[0].metric(f"Попарно: ЕКГ {name(a)} віднесено правильно", f"{100 * acc_a:.1f}%" if len(sel) else "—")
    k[1].metric(f"Попарно: ЕКГ {name(b)} віднесено правильно", f"{100 * acc_b:.1f}%" if len(sel) else "—")
    ia = np.flatnonzero(yte == a)
    k[2].metric(f"Серед 47: середня P({name(b)}) для ЕКГ {name(a)}", f"{P[ia, list(cls).index(b)].mean():.3f}")
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for subj, c_ in ((a, BLUE), (b, ORANGE)):
            for ee, it2 in enumerate(DS["ecg"][subj]):
                if len(it2["F"]):
                    a2 = DS["arcs"][(subj, ee)][it2["rep"]]
                    fig.add_trace(go.Scatter(x=a2[:, 0], y=a2[:, 1], mode="lines", line=dict(color=c_, width=1.5),
                                             opacity=0.7, name=name(subj), showlegend=ee == 0, legendgroup=str(subj)))
        fig.update_layout(title="Репрезентативні дуги QRS-годографа 10 ЕКГ кожної особи", xaxis_title="відв. 1, мВ",
                          yaxis_title="відв. 2, мВ")
        st.plotly_chart(style(fig, 420), width="stretch")
    with right:
        Pa = P[ia]
        order = np.argsort(Pa.mean(0))[::-1][:15]
        colors = [BLUE if cls[i] == a else ORANGE if cls[i] == b else LIGHT_GRAY for i in order]
        fig = go.Figure(go.Bar(x=[name(cls[i]) for i in order], y=Pa.mean(0)[order], marker_color=colors,
                               error_y=dict(type="data", array=Pa.std(0)[order], color=INK)))
        fig.update_layout(title=f"Середня P(особа) для 9 тестових ЕКГ {name(a)} (15 найімовірніших)",
                          xaxis_type="category", yaxis_title="P")
        st.plotly_chart(style(fig, 420), width="stretch")

    st.subheader("3. Матриця попарної точності і ROC / DET")
    left, mid, right = st.columns([1.3, 1, 1])
    with left:
        idx = {sv: i for i, sv in enumerate(SUBJ)}
        Mx = np.full((len(SUBJ), len(SUBJ)), np.nan)
        for (aa, bb), r in pw.groupby(["a", "b"])[["sens", "spec"]].mean().iterrows():
            Mx[idx[aa], idx[bb]], Mx[idx[bb], idx[aa]] = r.sens, r.spec
        lab = [name(sv) for sv in SUBJ]
        fig = go.Figure(go.Heatmap(z=100 * Mx, x=lab, y=lab, colorscale=SEQ_BLUE, zmin=50, zmax=100,
                                   hovertemplate="%{y} проти %{x}: %{z:.1f}%<extra></extra>"))
        fig.update_layout(title="Попарна точність, % (рядок — чиї ЕКГ)", xaxis_type="category", yaxis_type="category",
                          yaxis_autorange="reversed")
        st.plotly_chart(style(fig, 480), width="stretch")
    FAR, FRR = vc["far"], vc["frr"]
    with mid:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=100 * FAR, y=100 * (1 - FRR), name="ROC", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=[100 * far], y=[100 * (1 - frr)], mode="markers", name="поточний поріг",
                                 marker=dict(color=ORANGE, size=11)))
        fig.update_layout(title=f"ROC (AUC = {np.trapezoid(1 - FRR, FAR):.4f})", xaxis_title="FAR, %", yaxis_title="GAR, %")
        st.plotly_chart(style(fig, 480), width="stretch")
    with right:
        eps = 1e-3
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=100 * np.clip(FAR, eps, 1), y=100 * np.clip(FRR, eps, 1), name="DET",
                                 line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=[100 * vc["eer"]], y=[100 * vc["eer"]], mode="markers",
                                 name=f"EER = {100 * vc['eer']:.2f}%", marker=dict(color=ORANGE, size=11)))
        fig.update_xaxes(type="log", title="FAR, % (лог.)")
        fig.update_yaxes(type="log", title="FRR, % (лог.)")
        fig.update_layout(title="DET-крива")
        st.plotly_chart(style(fig, 480), width="stretch")

# ============================================================================ Вкладка 5
with tab5:
    pp, cmc = T["identification_per_subject"], T["identification_cmc"]
    cor = json.load(open(C.RESULTS_DIR / "identification_correlations.json"))
    cm_ = cmc.groupby("k").rate.agg(["mean", "std"])
    k = st.columns(5)
    k[0].metric("Rank-1", f"{100 * cm_.loc[1, 'mean']:.2f}%")
    k[1].metric("Rank-5", f"{100 * cm_.loc[5, 'mean']:.2f}%")
    k[2].metric("Попарна точність (сер.)", f"{100 * pp.pair_acc.mean():.2f}%")
    k[3].metric("Rank-1 ≥ 90%", f"{(pp.rank1 >= 0.9).sum()} / 47")
    k[4].metric("Rank-1 < 50%", f"{(pp.rank1 < 0.5).sum()} / 47")
    left, right = st.columns([1, 2])
    with left:
        a_ = cm_.loc[:20]
        fig = go.Figure(go.Scatter(x=a_.index, y=100 * a_["mean"], mode="lines+markers", line=dict(color=BLUE),
                                   error_y=dict(type="data", array=100 * a_["std"], color=GRAY)))
        fig.update_layout(title="Крива CMC (47 осіб)", xaxis_title="Ранг k", yaxis_title="%")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        p_ = pp.sort_values("rank1", ascending=False)
        fig = go.Figure()
        for l, c_ in LEAD_COLOR.items():
            g = p_[p_.lead2 == l]
            if len(g):
                fig.add_trace(go.Bar(x=g.patient.astype(str), y=100 * g.rank1, name=f"друге відв. {l}", marker_color=c_))
        fig.add_trace(go.Scatter(x=p_.patient.astype(str), y=100 * p_.pair_acc, mode="markers", name="попарна точність",
                                 marker=dict(color=INK, symbol="line-ew", size=12, line=dict(width=2, color=INK))))
        fig.update_layout(title="Rank-1 кожної особи і попарна точність", yaxis_title="%",
                          xaxis=dict(type="category", categoryorder="array", categoryarray=p_.patient.astype(str).tolist(),
                                     tickfont=dict(size=10)))
        st.plotly_chart(style(fig), width="stretch")

    st.subheader("Особа крупним планом")
    sel = st.selectbox("Особа (від найгіршої до найкращої)", pp.sort_values("rank1").subject.tolist(), format_func=name,
                       key="id_s")
    r_ = pp[pp.subject == sel].iloc[0]
    k = st.columns(5)
    k[0].metric("Rank-1 (90 запитів)", f"{100 * r_.rank1:.1f}%")
    k[1].metric("Попарна точність", f"{100 * r_.pair_acc:.1f}%", help=f"Найважче — з {r_.pair_worst_with} "
                                                                      f"({100 * r_.pair_worst_acc:.0f}%)")
    k[2].metric("«Один до всіх»: чутл. / спец.", f"{100 * r_.ova_sens:.0f} / {100 * r_.ova_spec:.0f}%")
    k[3].metric("Мінливість між ЕКГ", f"{r_.within_spread:.3f}", help="Відносно міжособового розкиду")
    k[4].metric("Домінантний удар", f"{r_.dominant_type} ({100 * r_.dominant_share:.0f}%)")
    q = T["identification_per_query"]
    g = q[q.subject == sel]
    left, right = st.columns(2)
    with left:
        by = g.groupby("ecg").apply(lambda d: (d["rank"] == 1).mean(), include_groups=False)
        fig = go.Figure(go.Bar(x=[f"ЕКГ {i + 1}" for i in by.index], y=100 * by.values, marker_color=BLUE))
        fig.update_layout(title=f"Rank-1 за тестовою ЕКГ (особа {name(sel)}, 9 згорток на ЕКГ)", yaxis_title="%",
                          yaxis_range=[0, 100])
        st.plotly_chart(style(fig, 340), width="stretch")
    with right:
        fig = go.Figure(go.Scatter(x=pp.within_spread, y=100 * pp.rank1, mode="markers", text=pp.patient.astype(str),
                                   marker=dict(color=BLUE, size=9, line=dict(color="white", width=1)),
                                   hovertemplate="%{text}: мінливість %{x:.3f}, Rank-1 %{y:.0f}%<extra></extra>"))
        fig.update_layout(title=f"Rank-1 vs мінливість форми між ЕКГ<br><sup>Спірмен ρ = "
                                f"{cor['within_spread']['rho']:.2f}, p = {cor['within_spread']['p']:.2g}</sup>",
                          xaxis_title="Мінливість керувальних точок між 10 ЕКГ", yaxis_title="Rank-1, %")
        st.plotly_chart(style(fig, 340), width="stretch")
    left, right = st.columns(2)
    with left:
        st.markdown("**Найважче розрізнювані пари** (попарний режим)")
        st.dataframe(T["pairwise_hardest"].assign(pair_acc=lambda d: (100 * d.pair_acc).round(1))
                     .rename(columns={"key": "пара", "pair_acc": "точність, %"}), hide_index=True, width="stretch")
    with right:
        st.markdown("**Найчастіші помилки ідентифікації** (серед 47)")
        st.dataframe(T["identification_top_confusions"].rename(columns={"pair": "справжня → прогноз",
                                                                       "count": "кількість"}),
                     hide_index=True, width="stretch")
    st.markdown("**Повна таблиця 47 осіб**")
    t_ = pp[["patient", "lead2", "dominant_type", "rank1", "rank5", "mean_rank", "pair_acc", "pair_worst_with",
             "ova_sens", "ova_spec", "within_spread", "bezier_rmse", "most_confused_with", "rpeak_Se"]].copy()
    for c_ in ["rank1", "rank5", "pair_acc", "ova_sens", "ova_spec", "rpeak_Se"]:
        t_[c_] = 100 * t_[c_]
    t_.columns = ["Особа", "Відв. 2", "Тип", "Rank-1, %", "Rank-5, %", "Сер. ранг", "Попарно, %", "Найважча пара",
                  "OvA чутл., %", "OvA спец., %", "Мінливість", "RMSE Безьє", "Плутається з", "Se R, %"]
    st.dataframe(t_.round(2), hide_index=True, width="stretch", height=420)

# ============================================================================ Фреше замість Хаусдорфа (вкладка 1)
with tab1:
    cmp_path = C.RESULTS_DIR / "frechet" / "comparison.csv"
    if cmp_path.exists():
        st.divider()
        st.subheader("Варіант: репрезентативний цикл за Фреше замість Хаусдорфа")
        cj = json.load(open(C.RESULTS_DIR / "frechet" / "comparison.json", encoding="utf-8"))
        cm = pd.read_csv(cmp_path)
        ag = cj["agreement"]
        k = st.columns(3)
        k[0].metric("Той самий цикл обрано", f"{100 * ag['same_share']:.1f}%", f"{ag['n_different']} з {ag['n_ecg']} ЕКГ — інший",
                    delta_color="off")
        r1 = cm.set_index("metric").loc["Rank-1 серед 47"]
        k[1].metric("Rank-1 серед 47: Фреше", f"{r1.frechet:.2f}%", f"{r1['diff']:+.2f} п.п. до Хаусдорфа", delta_color="off")
        k[2].metric("Найбільша зміна", f"{cm['diff'].abs().max():.2f} п.п.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cm["diff"], y=cm.metric, mode="markers", marker=dict(color=BLUE, size=9),
                                 error_x=dict(type="data", symmetric=False, array=cm.ci_hi - cm["diff"],
                                              arrayminus=cm["diff"] - cm.ci_lo), name="Фреше − Хаусдорф"))
        fig.add_vline(x=0, line_dash="dot", line_color=GRAY)
        fig.update_layout(title="Різниця Фреше − Хаусдорф за 10 згортками (95 % ДІ), п.п.", xaxis_title="п.п.",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(style(fig, 460), width="stretch")
        st.dataframe(cm[["metric", "hausdorff", "frechet", "diff", "p_t", "p_holm", "p_wilcoxon"]].round(4).rename(
            columns=dict(metric="Метрика", hausdorff="Хаусдорф, %", frechet="Фреше, %", diff="Різниця, п.п.",
                         p_t="p (парний t)", p_holm="p (Холм)", p_wilcoxon="p (Вілкоксон)")),
            hide_index=True, width="stretch")
        st.caption("Відмінність лише в метриці медоїда; ЕКГ, ознаки, навчання і seed однакові. Зміни < 0.4 п.п.: "
                   "відстань Фреше обирає інший цикл у ~20 % ЕКГ, але ці цикли майже однакові за формою.")
