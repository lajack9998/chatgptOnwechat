"""撮合模拟：每个假设每个市场最多一笔（首个能成交的信号），单位 = 1 股。"""
import numpy as np
import pandas as pd
from .pricing import fee


def simulate(D, f):
    D = D[f.ds] if hasattr(f, "ds") else D      # 多数据集时由假设自己指明用哪张表
    side, kind, limit = f(D)
    side = np.asarray(side)
    if kind == "take":
        px = np.where(side > 0, D["fask"], 1 - D["fbid"])
        hit = (side != 0) & (px <= limit + 1e-6) & (px > 0) & (px < 1)
        cost, pay = px + fee(px), np.where(side > 0, D["up"], 1 - D["up"])
    elif kind == "arb":
        lo15 = D["k15"] < 0                        # 15m 起始价更低 -> 买 Up15 + Down5
        seen = np.where(lo15, D["ask15"] + 1 - D["bid"], D["ask"] + 1 - D["bid15"])
        a = np.where(lo15, D["fask15"], D["fask"]); b = np.where(lo15, 1 - D["fbid"], 1 - D["fbid15"])
        seen_fee = fee(np.where(lo15, D["ask15"], D["ask"])) + fee(np.where(lo15, D["bid"], D["bid15"]))
        # 看到有利可图就两腿都下单，两腿按延迟后的价格成交，不许事后挑选
        hit = (side != 0) & (seen + seen_fee <= limit) & (a > 0) & (b > 0) & (D["k15"] != 0)
        cost = a + b + fee(a) + fee(b)
        pay = np.where(lo15, D["up15"] + 1 - D["up"], D["up"] + 1 - D["up15"])
        px = a + b
    else:
        h = kind[4:]                                # 挂单：必须有成交严格穿过挂单价才算成交
        thru = np.where(side > 0, D[f"minbid{h}"] < limit - 1e-6, 1 - D[f"maxask{h}"] < limit - 1e-6)
        hit = (side != 0) & thru & (limit > 0)
        px, cost, pay = limit, limit, np.where(side > 0, D["up"], 1 - D["up"])
    i = np.flatnonzero(hit)
    t0 = D["t0"][i]
    first = np.r_[True, t0[1:] != t0[:-1]] if len(i) else np.zeros(0, bool)   # 表已按 (t0, s) 排序
    i = i[first]
    return pd.DataFrame(dict(t0=D["t0"][i], s=D["s"][i], side=side[i], price=np.asarray(px)[i],
                             cost=np.asarray(cost)[i], pay=pay[i], pnl=(pay - cost)[i], p=D["p"][i],
                             asset=D["asset"][i] if "asset" in D else 0))


def summary(tr):
    """按天聚类的均值检验（同一天内的交易相关，不能当独立样本）。"""
    n = len(tr)
    if n < 30:
        return dict(n=n, mean=np.nan, t=np.nan, p=1.0, lo=np.nan, win=np.nan, cost=np.nan, roi=np.nan)
    from scipy.stats import t as T
    m = tr.pnl.mean()
    g = (tr.pnl - m).groupby(tr.t0 // 86400).sum()
    k = len(g)
    # 聚类稳健方差，与简单方差取较大者，防止小样本低估
    se = max(np.sqrt((g ** 2).sum() * k / max(k - 1, 1)) / n, tr.pnl.std() / np.sqrt(n), 1e-9)
    ts = m / se
    return dict(n=n, mean=m, t=ts, p=float(T.sf(ts, max(k - 1, 1))), lo=m - T.ppf(.95, max(k - 1, 1)) * se,
                win=tr.pay.mean(), cost=tr.cost.mean(), roi=tr.pnl.sum() / tr.cost.sum())


def bh(p, q):
    """Benjamini-Hochberg，返回是否通过。"""
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.flatnonzero(ok).max() + 1 if ok.any() else 0
    r = np.zeros(m, bool); r[o[:k]] = True
    return r
