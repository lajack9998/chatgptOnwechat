"""第 6 轮：第 5 轮同一机制（低费资产 15m 盘最后 100 秒定价迟缓），改为五资产合并训练以降低噪声。

训练段依据：只用过去预测未来的滚动口径下，8 秒延迟 t=3.0-3.8；五个资产各自为正；BTC 特征无帮助，故不用。
事先声明：验证段已被本机制使用过（第 4、5 轮）。这是最后一次；不过就不再换模型重试。
"""
import types
import numpy as np
from . import pricing
from .pricing import prob_up
from .round_2 import cached15, folds, lg, make_lin
from .round_4 import pool, use
from .round_5 import ASSETS
from .run import cut


def make_gbm(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier as G
    m = G(max_iter=150, learning_rate=.04, max_leaf_nodes=10, min_samples_leaf=2000, l2_regularization=50,
          early_stopping=False, random_state=0).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


class Views:
    def __init__(self, a):
        assert pricing.FEE == 0.01, "请设 PM_FEE=0.01"
        self.args = [types.SimpleNamespace(data=f"{a.data}/{x}") for x in ASSETS]
        self.models = None
        self.first = self("train", a.latency, 0.0)

    def __call__(self, split, lat, slip):
        if split == "train" and hasattr(self, "first"):
            return self.first
        fr = [cut(cached15(b, lat, slip), split) for b in self.args]
        D = pool([{c: q[c].values for c in q} for q in fr])
        k = D["s"] >= 600
        D = {a: v[k] for a, v in D.items()}
        s = D["s"].astype(float)
        mid = (D["ask"] + D["bid"]) / 2
        ok = np.isfinite(mid) & np.isfinite(D["z"])
        lo = np.where(ok, lg(mid), 0)
        D["p"] = prob_up(np.nan_to_num(D["z"].astype(float)) * .85)
        d5 = np.clip(lg((D["ask5"] + D["bid5"]) / 2) - lg(prob_up(D["z5"] * .85)), -3, 3)
        X = [lo, np.clip(lg(D["p"]) - lo, -4, 4)] + [np.clip(D[f"mv{w}"], -8, 8) for w in (5, 10, 20, 60)] \
            + [D["bimb30"], D["pimb30"], D["pimb60"], np.where(np.isfinite(d5), d5, 0)]
        g = 1 / np.sqrt((900 - s) / 900 + .02)
        Z = dict(lin=np.c_[tuple(X) + tuple(x * g for x in X[:6])],
                 gbm=np.c_[tuple(X) + (s, D["vr"], D["sig"], D["ask"] - D["bid"], D["z"])])
        make, y = dict(lin=make_lin, gbm=make_gbm), D["up"]
        for nm in Z:
            D[nm] = np.full(len(y), np.nan)
            if split == "train":
                f = folds(D["t0"])
                for j in range(5):
                    te = ok & (f == j)
                    D[nm][te] = make[nm](Z[nm][ok & (f != j)], y[ok & (f != j)])(Z[nm][te])
            else:
                D[nm][ok] = self.models[nm](Z[nm][ok])
        if split == "train":
            self.models = {nm: make[nm](Z[nm][ok], y[ok]) for nm in Z}
        D["avg"] = (D["lin"] + D["gbm"]) / 2
        return {"15": D}


def registry():
    return [("20低费资产15m末段合训", f"{key} 优势≥{th:.0%} s800-890", use("15", key, th, (800, 890)))
            for key in ("lin", "gbm", "avg") for th in (.02, .04, .06)]
