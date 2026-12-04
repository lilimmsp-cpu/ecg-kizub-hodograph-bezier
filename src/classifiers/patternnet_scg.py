"""Класифікатор статті Вишневський, Романенко, Кізуб (2016): нейромережа.

У статті сказано лише «для класифікації використовували нейромережу», тому взято класичну двошарову
мережу розпізнавання образів (MATLAB `patternnet`): входи — 8 координат керувальних точок Безьє,
прихований шар (sigmoid), вихід softmax — 2 класи (попарно, «один до всіх») або 47 (ідентифікація).
Навчання — масштабований спряжений градієнт (Scaled Conjugate Gradient, Møller, 1993).

Щоб відтворити поведінку MATLAB R2014a, реалізовано типові налаштування `patternnet`:
- вхідна обробка `removeconstantrows` + `mapminmax` у [−1, 1] (параметри — з навчальних даних);
- ініціалізація шарів Нгуєна–Відроу (`initnw`), для softmax-шару — рівномірна [−1, 1];
- функція втрат — перехресна ентропія (`crossentropy`), усереднена по всіх елементах цілей;
- поділ навчальних даних `dividerand` 70/15/15 і рання зупинка за валідацією (`max_fail` = 6);
- повертаються ваги з найменшою валідаційною помилкою.
"""
from __future__ import annotations

import time

import numpy as np

from .base import Classifier


def _tansig(z):
    return np.tanh(z)


def _logsig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class PatternNetSCG(Classifier):
    """Нейромережа розпізнавання образів 72-22-12 з навчанням SCG (як `patternnet(22)` у MATLAB)."""

    key = "patternnet_scg"
    label = "Нейромережа: двошаровий перцептрон (sigmoid + softmax), навчання SCG (Вишневський, Романенко, Кізуб, 2016)"
    online = False

    def __init__(self, m: int, seed: int = 0, hidden: int = 22, hidden_act: str = "tansig",
                 divide=(0.70, 0.15, 0.15), max_epochs: int = 1000, max_fail: int = 6,
                 min_grad: float = 1e-6, sigma: float = 5e-5, lambda_: float = 5e-7):
        super().__init__(m, seed, hidden=hidden, hidden_act=hidden_act, divide=divide, max_epochs=max_epochs,
                         max_fail=max_fail, min_grad=min_grad, sigma=sigma, lambda_=lambda_)
        self.hidden, self.hidden_act = hidden, hidden_act
        self.divide, self.max_epochs, self.max_fail = divide, max_epochs, max_fail
        self.min_grad, self.sigma, self.lambda_ = min_grad, sigma, lambda_
        self.rng = np.random.default_rng(seed)
        self.history: dict[str, list] = {}

    # ------------------------------------------------------------------ вхідна обробка
    def _prep(self, X: np.ndarray) -> np.ndarray:
        """removeconstantrows + mapminmax у [−1, 1] з параметрами, обчисленими на навчанні."""
        X = X[:, self.keep_]
        return 2 * (X - self.xmin_) / (self.xmax_ - self.xmin_) - 1

    # ------------------------------------------------------------------ параметри мережі
    def _unpack(self, w: np.ndarray):
        h, m, k = self.hidden, self.m_in_, self.k_
        i = 0
        W1 = w[i:i + h * m].reshape(h, m); i += h * m
        b1 = w[i:i + h]; i += h
        W2 = w[i:i + k * h].reshape(k, h); i += k * h
        b2 = w[i:i + k]
        return W1, b1, W2, b2

    def _init_weights(self) -> np.ndarray:
        """Нгуєн–Відроу для прихованого шару (активна зона tansig [−2, 2]); softmax — rands."""
        h, m, k = self.hidden, self.m_in_, self.k_
        beta = 0.7 * h ** (1.0 / m)
        W1 = 2 * self.rng.random((h, m)) - 1
        W1 = beta * W1 / np.linalg.norm(W1, axis=1, keepdims=True)
        b1 = beta * (np.linspace(-1, 1, h) if h > 1 else np.zeros(1)) * np.sign(W1[:, 0])
        half = 2.0 if self.hidden_act == "tansig" else 4.0     # активна зона: tansig [−2, 2], logsig [−4, 4]
        W1, b1 = W1 * half, b1 * half
        W2 = 2 * self.rng.random((k, h)) - 1
        b2 = 2 * self.rng.random(k) - 1
        return np.concatenate([W1.ravel(), b1, W2.ravel(), b2])

    def _forward(self, w: np.ndarray, X: np.ndarray):
        W1, b1, W2, b2 = self._unpack(w)
        act = _tansig if self.hidden_act == "tansig" else _logsig
        A1 = act(X @ W1.T + b1)
        return A1, _softmax(A1 @ W2.T + b2)

    def _perf(self, w, X, Tt) -> float:
        """Перехресна ентропія MATLAB: сума −t·ln(y) / кількість елементів цілей."""
        _, Y = self._forward(w, X)
        return float(-(Tt * np.log(np.maximum(Y, 1e-300))).sum() / Tt.size)

    def _grad(self, w, X, Tt) -> tuple[float, np.ndarray]:
        W1, b1, W2, b2 = self._unpack(w)
        A1, Y = self._forward(w, X)
        n = Tt.size
        perf = float(-(Tt * np.log(np.maximum(Y, 1e-300))).sum() / n)
        dZ2 = (Y - Tt) / n
        gW2, gb2 = dZ2.T @ A1, dZ2.sum(0)
        dA1 = dZ2 @ W2
        dZ1 = dA1 * (1 - A1 ** 2) if self.hidden_act == "tansig" else dA1 * A1 * (1 - A1)
        gW1, gb1 = dZ1.T @ X, dZ1.sum(0)
        return perf, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

    # ------------------------------------------------------------------ навчання
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.classes_ = np.unique(y)
        self.k_ = len(self.classes_)
        rng_ = X.max(0) - X.min(0)
        self.keep_ = rng_ > 0
        self.xmin_, self.xmax_ = X[:, self.keep_].min(0), X[:, self.keep_].max(0)
        Xp = self._prep(X)
        self.m_in_ = Xp.shape[1]
        Tt = (y[:, None] == self.classes_[None, :]).astype(float)

        # dividerand: випадковий поділ навчальних зразків на train / val / test
        n = len(y)
        perm = self.rng.permutation(n)
        n_tr = int(round(self.divide[0] * n))
        n_va = int(round(self.divide[1] * n))
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        self.split_ = dict(train=tr, val=va, test=te)
        Xtr, Ttr = Xp[tr], Tt[tr]

        w = self._init_weights()
        nw = len(w)
        hist = dict(epoch=[], train=[], val=[], test=[])
        E, g = self._grad(w, Xtr, Ttr)
        r = -g
        p = r.copy()
        success, lambdak, lambdab = True, self.lambda_, 0.0
        best_w, best_val, fails = w.copy(), np.inf, 0
        self.stop_reason_ = "max_epochs"
        delta = pnorm2 = 0.0
        for epoch in range(self.max_epochs + 1):
            v = self._perf(w, Xp[va], Tt[va]) if len(va) else E
            hist["epoch"].append(epoch)
            hist["train"].append(E)
            hist["val"].append(v)
            hist["test"].append(self._perf(w, Xp[te], Tt[te]) if len(te) else np.nan)
            if v < best_val:
                best_val, best_w, fails, self.best_epoch_ = v, w.copy(), 0, epoch
            elif len(va):
                fails += 1
            if fails >= self.max_fail:
                self.stop_reason_ = "validation stop"
                break
            if np.linalg.norm(-r) < self.min_grad:
                self.stop_reason_ = "min_grad"
                break
            if epoch == self.max_epochs:
                break
            # ---- один крок SCG (Møller, 1993; як у trainscg.m)
            if success:
                pnorm2 = float(p @ p)
                sigmak = self.sigma / np.sqrt(pnorm2)
                _, g_step = self._grad(w + sigmak * p, Xtr, Ttr)
                s = (g_step - (-r)) / sigmak
                delta = float(p @ s)
            delta = delta + (lambdak - lambdab) * pnorm2
            if delta <= 0:
                lambdab = 2 * (lambdak - delta / pnorm2)
                delta = -delta + lambdak * pnorm2
                lambdak = lambdab
            mu = float(p @ r)
            alpha = mu / delta
            w_new = w + alpha * p
            E_new = self._perf(w_new, Xtr, Ttr)
            Delta = 2 * delta * (E - E_new) / mu ** 2
            if Delta >= 0:
                w, E = w_new, E_new
                r_old = r
                E, g = self._grad(w, Xtr, Ttr)
                r = -g
                lambdab, success = 0.0, True
                if (epoch + 1) % nw == 0:
                    p = r.copy()
                else:
                    beta = float(r @ r - r @ r_old) / mu
                    p = r + beta * p
                if Delta >= 0.75:
                    lambdak = 0.25 * lambdak
            else:
                lambdab, success = lambdak, False
            if Delta < 0.25:
                lambdak = lambdak + delta * (1 - Delta) / pnorm2
        self.w_ = best_w
        self.history = hist
        self.n_epochs_ = hist["epoch"][-1]

    # ------------------------------------------------------------------ рішення
    def predict_proba(self, Xq: np.ndarray) -> np.ndarray:
        """Виходи softmax (запити × класи) у порядку self.classes_."""
        return self._forward(self.w_, self._prep(Xq))[1]

    def scores(self, Q: np.ndarray, E: np.ndarray | None, e_labels: np.ndarray) -> np.ndarray:
        """Оцінка «запит → особа» = −P(особа | запит); менше = ближче.

        Еталонами для мережі є самі класи (особи), тому E не використовується;
        стовпці впорядковано як e_labels.
        """
        P_ = self.predict_proba(Q)
        col = np.searchsorted(self.classes_, e_labels)
        return -P_[:, col]

    def hidden_weights(self) -> np.ndarray:
        """Матриця ваг прихованого шару W1 (22 × 72) для аналізу внеску ознак."""
        W1 = np.zeros((self.hidden, self.m))
        W1[:, self.keep_] = self._unpack(self.w_)[0]
        return W1

    def describe(self) -> dict:
        """Однакові пункти опису класифікатора для звіту й дашборду."""
        k = getattr(self, "k_", None)
        n_w = self.hidden * (self.m + 1) + (k or 2) * (self.hidden + 1)
        return {
            "Тип": self.label,
            "Вхід": f"координати 4 керувальних точок кривої Безьє дуги QRS-годографа, m = {self.m} "
                    "(mapminmax у [−1, 1])",
            "Вихід": "ймовірності softmax для класів: 2 (попарно і «один до всіх») або 47 (ідентифікація); "
                     "оцінка = −P(особа | цикл), менше = ближче",
            "Гіперпараметри": f"{self.m}-{self.hidden}-K; прихований шар {self.hidden_act}, вихідний softmax; "
                              f"SCG: σ = {self.sigma:g}, λ = {self.lambda_:g}; до {self.max_epochs} епох, "
                              f"max_fail = {self.max_fail}; розмір прихованого шару — ПРИПУЩЕННЯ (валідація)",
            "Режим навчання": "batch: навчання за всіма циклами ОДНІЄЇ ЕКГ кожної особи (як у статті), "
                              f"поділ {int(100 * self.divide[0])}/{int(100 * self.divide[1])} train/val, рання зупинка",
            "Пам'ять/стан": f"ваги мережі ({n_w} параметрів для K = {k or 2}) і параметри mapminmax",
            "Правило рішення": "репрезентативний цикл ЕКГ (медоїд за Хаусдорфом) → клас із найбільшою ймовірністю; "
                               "чутливість і специфічність — рівн. (1)–(2) статті",
        }
