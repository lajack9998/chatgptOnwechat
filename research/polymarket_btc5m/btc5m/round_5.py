"""第 5 轮：把第 4 轮唯一在验证段压力测试下均值仍为正的一族（低费资产 15m 盘后段）集中检验。

训练段依据：3 种模型 × 4 窗口 × 6 门槛 = 72 格净利全部为正，最强在最后约 100 秒（s800-890，t 最高 3.6）。
样本：ETH/SOL/XRP 补齐全部区块，另加 BNB/DOGE。模型结构与第 2 轮相同，每个资产各自拟合。
注意：ETH/SOL/XRP 的验证段与第 4 轮重叠，不是全新数据；累计 FDR 与上锁的测试段负责兜底。
"""
import types
import numpy as np
from . import pricing
from .hypotheses import value
from .round_2 import Views as Views2
from .round_4 import pool, use

ASSETS = ("eth", "sol", "xrp", "bnb", "doge")


class Only15(Views2):
    def __init__(self, a):
        self.a, self.st = a, {}
        self.first = self.v15("train", a.latency, 0.0)

    def __call__(self, split, lat, slip):
        return self.first if split == "train" else self.v15(split, lat, slip)


class Views:
    assets = ASSETS

    def __init__(self, a):
        assert pricing.FEE == 0.01, "请设 PM_FEE=0.01"
        self.v = [Only15(types.SimpleNamespace(data=f"{a.data}/{x}", latency=a.latency)) for x in self.assets]

    def __call__(self, split, lat, slip):
        D = pool([v(split, lat, slip) for v in self.v])
        D["avg"] = (D["lin"] + D["gbm"]) / 2
        return {"15": D}


def registry():
    H = []
    for key in ("lin", "gbm", "avg"):
        for th in (.01, .02, .04):
            H.append(("19低费资产15m末段", f"5资产 {key} 优势≥{th:.0%} s800-890", use("15", key, th, (800, 890))))
    for th in (.02, .04):
        H.append(("19低费资产15m末段", f"5资产 avg 优势≥{th:.0%} s610-890", use("15", "avg", th, (610, 890))))
    assert len(H) == 11
    return H
