"""第 2 轮。依据第 1 轮训练段归因：市场价比模型准，但模型和 5 秒动量在市场价之外仍有增量信息；
5 秒后信息被吸收，费用+价差约 1.5 分。故以市场价为先验合并信号，并检验较冷清的 15 分钟盘。

所有模型只在训练段拟合；训练段自身的分数用按 3 天分块的 5 折样本外预测。
训练段探索结果：各项 t 值均 < 3，多数约 0，预期绝大多数不通过。
"""
import os
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from .features import build15
from .hypotheses import cost_side, tw, value
from .pricing import fee, prob_up
from .run import cached_build, cut, fit_scale, to_dict

NF = 5


def folds(t0):
    return (t0 // 86400 // 3) % NF


def lg(x):
    return logit(np.clip(np.asarray(x, float), .01, .99))


def oof_or_full(make, X, y, ok, t0, state, key):
    """训练段：样本外预测并存下全量模型；其他段：用全量模型。"""
    p = np.full(len(X), np.nan)
    if key not in state:
        f = folds(t0)
        for k in range(NF):
            tr, te = ok & (f != k), ok & (f == k)
            p[te] = make(X[tr], y[tr])(X[te])
        state[key] = make(X[ok], y[ok])
    elif ok.any():
        p[ok] = state[key](X[ok])
    return p


def make_lin(X, y):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=.01, max_iter=300).fit((X - mu) / sd, y)
    return lambda Z: m.predict_proba((Z - mu) / sd)[:, 1]


def make_gbm(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier as G
    m = G(max_iter=120, learning_rate=.04, max_leaf_nodes=10, min_samples_leaf=3000, l2_regularization=50,
          early_stopping=False, random_state=0).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


def make_reg(X, y):
    from sklearn.ensemble import HistGradientBoostingRegressor as R
    m = R(max_iter=100, learning_rate=.03, max_leaf_nodes=8, min_samples_leaf=5000, l2_regularization=100,
          early_stopping=False, random_state=0).fit(X, y)
    return m.predict


def cached15(a, lat, slip):
    n = len([f for f in os.listdir(f"{a.data}/trades")])
    fn = f"{a.data}/f15_{n}_{lat}_{slip}.parquet"
    if not os.path.exists(fn):
        build15(a.data, lat, slip).to_parquet(fn, index=False)
    return pd.read_parquet(fn)


class Views:
    def __init__(self, a):
        warnings.filterwarnings("ignore", category=FutureWarning)
        self.a, self.st = a, {}
        self.sc = fit_scale(cut(cached_build(a, a.latency, 0.0), "train"))
        self.first = self("train", a.latency, 0.0)      # 先跑训练段，拟合全部模型

    def __call__(self, split, lat, slip):
        if split == "train" and hasattr(self, "first"):
            return self.first
        return {"5": self.v5(split, lat, slip), "15": self.v15(split, lat, slip)}

    def v5(self, split, lat, slip):
        D = to_dict(cut(cached_build(self.a, lat, slip), split), self.sc)
        t0, y, left = D["t0"], D["up"], (300 - D["s"]) / 300
        mid = (D["ask"] + D["bid"]) / 2
        ok = np.isfinite(mid)
        lo = np.where(ok, lg(mid), 0)
        X = [lo, np.clip(lg(D["p"]) - lo, -4, 4)] + [np.clip(D[f"mv{k}"], -8, 8) for k in (5, 10, 20)] + [D["bimb30"], D["pimb10"], D["pimb30"], D["pimb60"]]
        g = 1 / np.sqrt(left + .05)
        XL = np.c_[tuple(X) + tuple(x * g for x in X[:6])]
        XG = np.c_[tuple(X) + (D["s"], D["vr"], D["sig"], D["ask"] - D["bid"], D["z"])]
        D["lin"], D["gbm"] = oof_or_full(make_lin, XL, y, ok, t0, self.st, "lin5"), oof_or_full(make_gbm, XG, y, ok, t0, self.st, "gbm5")
        for sd, nm in ((1, "vu"), (-1, "vd")):        # 直接预测“追 2 分吃单”的每股净盈亏
            c = np.where(sd > 0, D["ask"], 1 - D["bid"]); px = np.where(sd > 0, D["fask"], 1 - D["fbid"])
            fill = ok & np.isfinite(px) & (px <= c + .02) & (px > 0) & (px < 1)
            Y = np.where(sd > 0, y, 1 - y) - px - fee(px)
            key = f"reg{sd}"
            if key not in self.st:
                f, v = folds(t0), np.full(len(y), np.nan)
                for k in range(NF):
                    tr = fill & (f != k); v[f == k] = make_reg(XG[tr], Y[tr])(XG[f == k])
                self.st[key] = make_reg(XG[fill], Y[fill])
            else:
                v = self.st[key](XG)
            D[nm] = np.where(ok, v, -9)
        return D

    def v15(self, split, lat, slip):
        b = cut(cached15(self.a, lat, slip), split)
        D = {c: b[c].values for c in b}
        s, left = D["s"].astype(float), (900 - D["s"]) / 900
        mid = (D["ask"] + D["bid"]) / 2
        ok = np.isfinite(mid) & np.isfinite(D["z"])
        D["p"] = prob_up(np.nan_to_num(D["z"].astype(float)) * .85)
        lo = np.where(ok, lg(mid), 0)
        d5 = np.clip(lg((D["ask5"] + D["bid5"]) / 2) - lg(prob_up(D["z5"] * .85)), -3, 3)
        d5 = np.where(np.isfinite(d5), d5, 0)
        last = s > 600
        X = [lo, np.clip(lg(D["p"]) - lo, -4, 4)] + [np.clip(D[f"mv{k}"], -8, 8) for k in (5, 10, 20, 60)] + [D["bimb30"], D["pimb30"], D["pimb60"], d5, d5 * last]
        g = 1 / np.sqrt(left + .02)
        XL = np.c_[tuple(X) + tuple(x * g for x in X[:8]) + tuple(x * last for x in X[:6])]
        XG = np.c_[tuple(X) + (s, D["vr"], D["sig"], D["ask"] - D["bid"], D["z"])]
        D["lin"], D["gbm"] = oof_or_full(make_lin, XL, D["up"], ok, D["t0"], self.st, "lin15"), oof_or_full(make_gbm, XG, D["up"], ok, D["t0"], self.st, "gbm15")
        return D


def use(ds, key, th, w):
    inner = value(th, w)
    f = lambda D: inner(dict(D, p=D[key]))
    f.ds = ds
    return f


def direct(th, w):
    def f(D):
        sd = np.where(D["vu"] >= D["vd"], 1, -1)
        c = cost_side(D, sd)
        return np.where(tw(D, w) & (np.maximum(D["vu"], D["vd"]) > th), sd, 0), "take", c + .02
    f.ds = "5"
    return f


def registry():
    H = []
    for key in ("lin", "gbm"):
        for w in ((10, 180), (185, 290)):
            for th in (.01, .02, .04):
                H.append(("9市场先验合并5m", f"{key} 优势≥{th:.0%} s{w[0]}-{w[1]}", use("5", key, th, w)))
    for w in ((10, 180), (185, 290)):
        for th in (.005, .01, .02):
            H.append(("10直接回归盈亏", f"预测净利>{th * 100:g}分 s{w[0]}-{w[1]}", direct(th, w)))
    for key in ("lin", "gbm"):
        for w in ((10, 600), (610, 780), (790, 890)):
            for th in (.02, .04):
                H.append(("11市场先验合并15m", f"{key} 优势≥{th:.0%} s{w[0]}-{w[1]}", use("15", key, th, w)))
    assert len(H) == 30
    return H
