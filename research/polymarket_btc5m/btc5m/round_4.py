"""第 4 轮：ETH/SOL/XRP（费率系数 0.01，运行时须设 PM_FEE=0.01；--data 指向含 eth/ sol/ xrp/ 的目录）。

依据：BTC 上信号有增量信息但不够付 0.05 的费用；这三个市场规则相同、费用为其五分之一。
训练段（样本外预测）：合并模型在最后约 2 分钟净利随门槛上升 0.7/1.2/2.1 分，t=2.1/2.6/3.6，两半皆正。
模型结构与第 2 轮完全相同，每个资产各自拟合；三个资产合并检验，按天聚类（同日各资产相关）。
"""
import types
import numpy as np
from . import pricing
from .hypotheses import value
from .pricing import prob_up
from .round_2 import Views as Views2
from .round_3 import cached_pre
from .run import cut

ASSETS = ("eth", "sol", "xrp")


def pool(ds):
    """各资产依次拼接（每段内部按 t0, s 排序）；只保留共有的数组字段。"""
    keys = set.intersection(*[{k for k, v in d.items() if isinstance(v, np.ndarray)} for d in ds])
    out = {k: np.concatenate([d[k] for d in ds]) for k in keys}
    out["asset"] = np.concatenate([np.full(len(d["t0"]), i) for i, d in enumerate(ds)])
    return out


class Views:
    def __init__(self, a):
        assert pricing.FEE == 0.01, "请设 PM_FEE=0.01"
        self.args = [types.SimpleNamespace(data=f"{a.data}/{x}", latency=a.latency) for x in ASSETS]
        self.v = [Views2(b) for b in self.args]

    def __call__(self, split, lat, slip):
        per = [v(split, lat, slip) for v in self.v]
        out = {ds: pool([p[ds] for p in per]) for ds in ("5", "15")}
        for ds in out:
            out[ds]["avg"] = (out[ds]["lin"] + out[ds]["gbm"]) / 2
        for dur in (300, 900):
            fr = [cut(cached_pre(b, dur, lat, slip), split) for b in self.args]
            D = pool([{c: f[c].values for c in f} for f in fr])
            D["p"] = prob_up(D["z"].astype(float) * .8)
            out[f"pre{dur}"] = D
        return out


def use(ds, key, th, w):
    def f(D):
        return value(th, w)(dict(D, p=D[key]))
    f.ds = ds
    return f


def registry():
    H, late = [], (185, 290)
    for key in ("lin", "gbm", "avg"):
        for th in (.01, .03, .06):
            H.append(("15低费资产5m合并", f"{key} 优势≥{th:.0%} s185-290", use("5", key, th, late)))
    for key in ("lin", "gbm"):
        H.append(("15低费资产5m合并", f"{key} 优势≥1% s10-180", use("5", key, .01, (10, 180))))
    H.append(("16低费资产5m模型", "纯模型 优势≥3% s185-290", use("5", "p", .03, late)))
    for key in ("lin", "gbm"):
        for th in (.03, .06):
            H.append(("17低费资产15m合并", f"{key} 优势≥{th:.0%} s610-890", use("15", key, th, (610, 890))))
    for dur in (300, 900):
        for th in (.01, .03):
            H.append(("18低费资产开盘前", f"{dur // 60}m 优势≥{th:.0%} s-10~0", use(f"pre{dur}", "p", th, (-10, 0))))
    assert len(H) == 20
    return H
