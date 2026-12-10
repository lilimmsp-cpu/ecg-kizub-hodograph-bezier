"""MIT-BIH Arrhythmia: завантаження, фільтрація, R-піки, «10 ЕКГ на особу» і дуги QRS-годографа.

Годограф — траєкторія вектора (відведення 1, відведення 2) у часі; дуга QRS — його відрізок
[R − 60 мс, R + 80 мс]. У статті годограф тривимірний (3 ортогональні відведення); у MIT-BIH є лише
2 відведення, тому основний варіант — двовимірний годограф (ПРИПУЩЕННЯ, див. config.HODOGRAPH).
"""
from __future__ import annotations

import numpy as np
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, find_peaks

from . import config as C


# ------------------------------------------------------------------------------------ дані
def data_dir():
    """Тека з MIT-BIH: власна data/mit-bih або вже завантажена копія з еталонного проєкту."""
    if all((C.DATA_DIR / f"{r}.dat").exists() for r in C.RECORDS):
        return C.DATA_DIR
    if all((C.MITDB_LOCAL / f"{r}.dat").exists() for r in C.RECORDS):
        return C.MITDB_LOCAL
    return C.DATA_DIR


def ensure_database() -> None:
    """Завантажує MIT-BIH з PhysioNet у data/mit-bih, якщо локальної копії немає."""
    if data_dir() == C.MITDB_LOCAL:
        return
    missing = [r for r in C.RECORDS if not (C.DATA_DIR / f"{r}.dat").exists()]
    if missing:
        print(f"Завантажую MIT-BIH ({len(missing)} записів) у {C.DATA_DIR} ...")
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        wfdb.dl_database("mitdb", dl_dir=str(C.DATA_DIR), records=[str(r) for r in missing])


BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")


def load_record(rec: int):
    """Обидва відведення (мВ), їхні назви, R-піки й символи ударів з анотацій (лише для аналізу)."""
    path = str(data_dir() / str(rec))
    r = wfdb.read_record(path, layout="uniform")
    ann = wfdb.read_annotations(path, annotator="atr")
    keep = [i for i, s in enumerate(ann.symbol) if s in BEAT_SYMBOLS]
    return (r.p_signal[:, list(C.LEADS)].astype(np.float64), [r.sig_name[i] for i in C.LEADS],
            np.asarray(ann.sample)[keep], np.asarray(ann.symbol)[keep])


# ------------------------------------------------------------------------------------ фільтрація
def preprocess(x: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """Дрейф ізолінії (медіанні 200/600 мс) і ФНЧ Баттерворта 40 Гц для кожного відведення."""
    w1, w2 = (int(v * fs / 1000) | 1 for v in C.BASELINE_MEDIAN_MS)
    b, a = butter(C.LOWPASS_ORDER, C.LOWPASS_HZ / (fs / 2), btype="low")
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        base = median_filter(median_filter(x[:, j], w1, mode="nearest"), w2, mode="nearest")
        out[:, j] = filtfilt(b, a, x[:, j] - base)
    return out


def pan_tompkins(x: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """Детектор QRS Pan & Tompkins (1985), та сама реалізація, що в еталонному проєкті."""
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    bp = filtfilt(b, a, x)
    deriv = np.convolve(bp, np.array([1, 2, 0, -2, -1]) * fs / 8.0, mode="same")
    mwi = np.convolve(deriv ** 2, np.ones(int(0.15 * fs)) / int(0.15 * fs), mode="same")
    cand, _ = find_peaks(mwi, distance=int(0.2 * fs))
    init = mwi[: 2 * fs]
    spki, npki = 0.25 * init.max(), 0.5 * init.mean()
    thr = npki + 0.25 * (spki - npki)
    w = int(0.075 * fs)
    slope = lambda c: np.abs(deriv[max(c - 2 * w, 0): c + 1]).max()
    qrs: list[int] = []
    rr_avg, refractory = float(fs), int(0.2 * fs)
    last, last_slope = 0, None
    for p in cand:
        for _ in range(6):
            if p - last <= 1.66 * rr_avg:
                break
            gap = cand[(cand > last + int(0.36 * fs)) & (cand < p - refractory)]
            gap = gap[mwi[gap] > 0.5 * thr]
            if len(gap):
                best = int(gap[np.argmax(mwi[gap])])
                qrs.append(best)
                spki = 0.25 * mwi[best] + 0.75 * spki
                last, last_slope = best, slope(best)
            elif p - last > 2.5 * fs:
                spki *= 0.5
            else:
                break
            thr = npki + 0.25 * (spki - npki)
        is_qrs = mwi[p] > thr and (not qrs or p - qrs[-1] > refractory)
        if is_qrs and qrs and p - qrs[-1] < 0.36 * fs and last_slope is not None and slope(p) < 0.5 * last_slope:
            is_qrs = False
        if is_qrs:
            qrs.append(int(p))
            last, last_slope = int(p), slope(p)
            spki = 0.125 * mwi[p] + 0.875 * spki
            if len(qrs) > 1:
                rr_avg = float(np.diff(qrs[-9:]).mean())
        else:
            npki = 0.125 * mwi[p] + 0.875 * npki
        thr = npki + 0.25 * (spki - npki)
    qrs.sort()
    half = int(0.075 * fs)
    r = [lo + int(np.argmax(np.abs(x[lo:hi]))) for q in qrs
         for lo, hi in [(max(q - 2 * half, 0), min(q + half, len(x)))]]
    return np.unique(np.array(r, dtype=int))


def detection_quality(detected: np.ndarray, reference: np.ndarray, fs: int = C.FS, tol_ms: int = 150):
    """Чутливість (Se) і позитивна прогностична цінність (+P) детектора відносно анотацій."""
    tol = int(tol_ms * fs / 1000)
    idx = np.searchsorted(detected, reference)
    tp = sum(any(abs(detected[j] - r) <= tol for j in (i - 1, i) if 0 <= j < len(detected))
             for r, i in zip(reference, idx))
    return tp / max(len(reference), 1), tp / max(len(detected), 1)


def match_symbols(peaks: np.ndarray, ref: np.ndarray, sym: np.ndarray, fs: int = C.FS, tol_ms: int = 150):
    """Тип удару з анотацій для кожного виявленого R ('-' — хибне спрацювання)."""
    tol = int(tol_ms * fs / 1000)
    idx = np.clip(np.searchsorted(ref, peaks), 1, len(ref) - 1)
    near = np.where(np.abs(peaks - ref[idx - 1]) <= np.abs(ref[idx] - peaks), idx - 1, idx)
    return np.where(np.abs(ref[near] - peaks) <= tol, sym[near], "-")


# ------------------------------------------------------------------------------------ годограф
def qrs_arcs(x: np.ndarray, r_peaks: np.ndarray, pre_ms: float = C.QRS_PRE_MS, post_ms: float = C.QRS_POST_MS,
             n_points: int = C.QRS_POINTS, mode: str = C.HODOGRAPH, fs: int = C.FS) -> np.ndarray:
    """Дуги QRS-годографа (n_beats, n_points, d): відрізок [R − pre, R + post], лінійна передискретизація.

    mode = "2d": (відв. 1, відв. 2); "3d_time": + час (с) як третя вісь; "1d": (час, відв. 1) — одне відведення.
    """
    pre, post = pre_ms * fs / 1000, post_ms * fs / 1000
    t_rel = np.linspace(-pre, post, n_points)
    arcs = []
    for r in r_peaks:
        idx = r + t_rel
        cols = [np.interp(idx, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])]
        tt = t_rel / fs
        arc = {"2d": cols[:2], "3d_time": [cols[0], cols[1], tt], "1d": [tt, cols[0]]}[mode]
        arcs.append(np.stack(arc, 1))
    return np.array(arcs)


def hausdorff_matrix(arcs: np.ndarray) -> np.ndarray:
    """Попарні (симетричні) відстані Хаусдорфа між дугами (n, L, d) → (n, n)."""
    n = len(arcs)
    D = np.zeros((n, n))
    for i in range(n):
        d = np.linalg.norm(arcs[i][None, :, None, :] - arcs[:, None, :, :], axis=-1)   # (n, L, L)
        D[i] = np.maximum(d.min(2).max(1), d.min(1).max(1))
    return D


def frechet_matrix(arcs: np.ndarray) -> np.ndarray:
    """Попарні дискретні відстані Фреше (Eiter & Mannila, 1994) між дугами (n, L, d) → (n, n).

    На відміну від Хаусдорфа, Фреше враховує порядок точок уздовж кривої («відстань між собакою і власником на
    повідку»): δ_F(A, B) = min по монотонних узгодженнях max ‖a_i − b_j‖. Динамічне програмування
    c[i, j] = max(d[i, j], min(c[i−1, j], c[i−1, j−1], c[i, j−1])) векторизовано по всіх парах одночасно.
    """
    n, L = arcs.shape[:2]
    d = np.linalg.norm(arcs[:, None, :, None, :] - arcs[None, :, None, :, :], axis=-1)   # (n, n, L, L)
    c = np.empty_like(d)
    c[:, :, 0, 0] = d[:, :, 0, 0]
    for j in range(1, L):
        c[:, :, 0, j] = np.maximum(c[:, :, 0, j - 1], d[:, :, 0, j])
    for i in range(1, L):
        c[:, :, i, 0] = np.maximum(c[:, :, i - 1, 0], d[:, :, i, 0])
        for j in range(1, L):
            c[:, :, i, j] = np.maximum(d[:, :, i, j], np.minimum(np.minimum(c[:, :, i - 1, j], c[:, :, i - 1, j - 1]),
                                                                  c[:, :, i, j - 1]))
    return c[:, :, -1, -1]


def distance_matrix(arcs: np.ndarray, metric: str = C.REP_METRIC) -> np.ndarray:
    """Матриця відстаней між дугами за обраною метрикою: "hausdorff" (стаття) або "frechet"."""
    return {"hausdorff": hausdorff_matrix, "frechet": frechet_matrix}[metric](arcs)


def representative(arcs: np.ndarray, metric: str = C.REP_METRIC) -> int:
    """Репрезентативний цикл ЕКГ: медоїд за обраною метрикою (мінімальна сума відстаней до решти циклів)."""
    if len(arcs) <= 2:
        return 0
    return int(np.argmin(distance_matrix(arcs, metric).sum(1)))


def ecg_windows(starts_s, fs: int = C.FS) -> list[tuple[int, int]]:
    """Межі «електрокардіограм» (відліки): 10-с фрагменти з вказаних моментів запису."""
    return [(int(s * fs), int((s + C.ECG_S) * fs)) for s in starts_s]
