"""第 3 轮。依据训练段的地址分析：持续盈利的地址靠 2-3 秒的速度优势，跟单（晚 3-5 秒）为负，故不登记跟单。
但部分赢家集中在开盘瞬间成交 -> 起始价是过去 60 秒均价，开盘前可预估，而冷清的 15m 盘反应不足
（市场对 z 的斜率约 0.3，真实约 1.0）。训练段 t 约 2-2.6，8 秒延迟仍为正；但与市场价合并的模型未见优势。
另登记：5m 大单反向（训练段 t=2.0，但换统计口径后归零，预期不通过）。
"""
import os
import numpy as np
import pandas as pd
from .features import Spot, big_trades, build_pre
from .hypotheses import cost_side, value
from .pricing import prob_up
from .run import cached_build, cut
from .round_2 import folds


def cached_pre(a, dur, lat, slip, spot=[None]):
    n = len(os.listdir(f"{a.data}/trades"))
    fn = f"{a.data}/pre{dur}_{n}_{lat}_{slip}.parquet"
    if not os.path.exists(fn):
        spot[0] = spot[0] or Spot(a.data)
        build_pre(a.data, dur, lat, slip, spot[0]).to_parquet(fn, index=False)
    return pd.read_parquet(fn)


def fit_k(z, y):
    from scipy.optimize import minimize_scalar
    from .run import logloss
    return float(minimize_scalar(lambda c: logloss(prob_up(z, c), y).mean(), bounds=(0, 2), method="bounded").x)


class Views:
    def __init__(self, a):
        self.a, self.k = a, {}
        self.big = big_trades(a.data)
        self.first = self("train", a.latency, 0.0)

    def __call__(self, split, lat, slip):
        if split == "train" and hasattr(self, "first"):
            return self.first
        out = {}
        for dur in (300, 900):
            b = cut(cached_pre(self.a, dur, lat, slip), split)
            D = {c: b[c].values for c in b}
            z = D["z"].astype(float)
            D["raw"] = prob_up(z)
            if dur not in self.k:                 # 训练段：样本外校准系数
                f = folds(D["t0"]); D["cal"] = np.full(len(z), np.nan)
                for k in range(5):
                    D["cal"][f == k] = prob_up(z[f == k], fit_k(z[f != k], D["up"][f != k]))
                self.k[dur] = fit_k(z, D["up"])
            else:
                D["cal"] = prob_up(z, self.k[dur])
            D["p"] = D["raw"]
            out[f"pre{dur}"] = D
        b = cut(cached_build(self.a, lat, slip), split)
        D = {c: b[c].values for c in ("t0", "s", "up", "ask", "bid", "fask", "fbid", "mv10")}
        D["big"] = self.big.reindex(pd.MultiIndex.from_arrays([b.t0, b.s.astype(float)])).fillna(0).values
        D["p"] = np.full(len(b), .5)
        out["5"] = D
        return out


def pre(dur, key, th, w):
    def f(D):
        E = dict(D, p=D[key])
        return value(th, w)(E)
    f.ds = f"pre{dur}"
    return f


def fade(quiet):
    def f(D):
        sd = -np.sign(D["big"])
        c = cost_side(D, sd)
        ok = (c > .05) & (c < .95) & (~quiet | (np.abs(D["mv10"]) < 1))
        return np.where(ok, sd, 0), "take", c + .02
    f.ds = "5"
    return f


def registry():
    H = []
    for w in ((-45, -15), (-10, 0), (-45, 10)):
        for th in (.01, .02, .04):
            H.append(("12开盘前预估起始价15m", f"原始 优势≥{th:.0%} s{w[0]}~{w[1]}", pre(900, "raw", th, w)))
    for w in ((-10, 0), (-45, 10)):
        for th in (.01, .02):
            H.append(("12开盘前预估起始价15m", f"校准 优势≥{th:.0%} s{w[0]}~{w[1]}", pre(900, "cal", th, w)))
    for w in ((-45, -15), (-10, 0)):
        for th in (.01, .04):
            H.append(("13开盘前预估起始价5m", f"原始 优势≥{th:.0%} s{w[0]}~{w[1]}", pre(300, "raw", th, w)))
    H += [("14大单反向5m", "单笔≥1000股 反向", fade(False)), ("14大单反向5m", "单笔≥1000股且币安平静 反向", fade(True))]
    assert len(H) == 19
    return H
