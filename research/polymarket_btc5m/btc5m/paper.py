"""冻结规则的每日模拟交易。只读公开行情，不含钱包、签名或下单代码。

规则（2026-12-22 冻结，来自第 4 轮，未通过全部关卡，仅作观察）：
  ETH/SOL/XRP 15 分钟盘，开盘后第 610-890 秒每 10 秒判断一次；
  GBM 合并模型的胜率 - 卖一价 - 费用 >= 6% 时吃单买入，每场最多一笔，持有到结算。
  成交价取时间戳 >= 决策 + 5 秒、5 秒窗口内的第一笔同向真实成交，且不高于仍有 6% 优势的限价。

判定（事先写定，不得更改）：
  满 28 天：每股净利均值 <= 0 则淘汰并停止；否则继续。
  满 56 天：按天聚类单侧 p < 0.05 才算有效，否则淘汰。

用法: python -m btc5m.paper run --work 临时目录      # 补齐所有未记录的完整 UTC 日
      python -m btc5m.paper report
"""
import argparse
import os
os.environ["PM_FEE"] = "0.01"
import pickle
import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import pricing
from .collect import day_ts
from .engine import simulate, summary
from .features import build15
from .hypotheses import value
from .round_2 import Views as Views2
from .round_4 import pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL, OUT = f"{ROOT}/frozen/round4_gbm15.pkl", f"{ROOT}/results/paper.csv"
ASSETS, START = ("eth", "sol", "xrp"), "2026-12-22"
TH, WINDOW, LATENCY = .06, (610, 890), 5
BANK, KELLY, CAP, MAX_USD = 1000.0, .25, .02, 20.0     # 模拟本金、1/4 凯利、单笔占比上限、单笔金额上限（盘口很薄）


class Frozen(Views2):
    """用给定特征表和已冻结的模型生成 15m 视图。"""

    def __init__(self, models, frame):
        # models 为 {} 时重新拟合；否则为冻结的 GBM（lin 不参与规则，填常数）
        self.st = models if not hasattr(models, "predict_proba") else {
            "gbm15": lambda Z: models.predict_proba(Z)[:, 1], "lin15": lambda Z: np.full(len(Z), .5)}
        self.frame = frame

    def view(self):
        import btc5m.round_2 as r2
        keep = r2.cached15, r2.cut
        r2.cached15, r2.cut = (lambda *_: self.frame), (lambda b, _: b)
        try:
            self.a = None
            return self.v15("paper", LATENCY, 0.0)
        finally:
            r2.cached15, r2.cut = keep


def trades_from(frames, models):
    D = pool([Frozen(models[x], f).view() for x, f in frames.items()])
    D["p"] = D["gbm"]
    t = simulate(D, value(TH, WINDOW))
    t["asset"] = [list(frames)[i] for i in t.asset]
    return t.sort_values(["t0", "asset"], kind="stable").reset_index(drop=True)


def bankroll(t):
    """同一场次的各笔用同一份开场权益算仓位。返回 (期末权益, 最大回撤, 每日权益)。"""
    eq, peak, mdd, days = BANK, BANK, 0.0, {}
    for t0, g in t.sort_values("t0").groupby("t0"):
        p = np.where(g.side > 0, g.p, 1 - g.p)
        f = np.minimum(pricing.kelly(p, g.cost.values, KELLY), CAP)
        eq += float((np.minimum(eq * f, MAX_USD) / g.cost.values * g.pnl.values).sum())
        peak = max(peak, eq); mdd = max(mdd, 1 - eq / peak)
        days[t0 // 86400] = eq
    return eq, mdd, days


def describe(t, name):
    s = summary(t)
    eq, mdd, _ = bankroll(t)
    if len(t) < 30:
        s.update(mean=t.pnl.mean(), win=t.pay.mean(), cost=t.cost.mean(), t=float("nan"), p=float("nan"))
    print(f"{name}: {len(t)} 笔 / {(t.t0 // 86400).nunique()} 天 | 胜率 {s['win']:.1%} | 平均成本 {s['cost'] * 100:.1f}分 | "
          f"每股净利 {s['mean'] * 100:+.2f}分 (t={s['t']:.2f}, 单侧p={s['p']:.3f}) | "
          f"模拟本金 {BANK:.0f} -> {eq:.0f} 美元 ({eq / BANK - 1:+.1%}) | 最大回撤 {mdd:.1%}")


def run_day(day, work, models):
    d0 = datetime.fromisoformat(day)
    prev, nxt = (str((d0 + timedelta(days=k)).date()) for k in (-1, 1))
    frames = {}
    for x in ASSETS:
        data = f"{work}/{day}/{x}"
        call = lambda *c: subprocess.run([sys.executable, "-m", "btc5m.collect", *c, "--asset", x, "--data", data],
                                         check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        call("meta", "--start", prev, "--end", nxt)
        m = pd.read_parquet(f"{data}/meta.parquet")
        today = m[(m.t0 >= day_ts(day)) & (m.t0 < day_ts(nxt))]
        if len(today) < 380 or today.up.isna().mean() > .02:
            raise RuntimeError(f"{day} {x} 市场未全部结算: {len(today)} 场, 未结算 {today.up.isna().sum()}")
        call("binance", "--start", prev, "--end", nxt)
        # 成交只抓当天；元数据保留前一天，供基差使用
        full = m.copy(); m.loc[m.t0 < day_ts(day), "up"] = np.nan
        m.to_parquet(f"{data}/meta.parquet", index=False)
        call("trades", "--minutes", "20", "--rate", "15")
        full.to_parquet(f"{data}/meta.parquet", index=False)
        got = pd.concat([pd.read_parquet(f"{data}/trades/{f}", columns=["block"]) for f in os.listdir(f"{data}/trades")]).block.nunique()
        if got < 94:
            raise RuntimeError(f"{day} {x} 只抓到 {got}/96 个区块")
        frames[x] = build15(data, LATENCY, 0.0)
    t = trades_from(frames, models)
    t.insert(0, "day", day)
    return t


def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["run", "report"]); p.add_argument("--work", default="/tmp/paper")
    a = p.parse_args()
    log = f"{ROOT}/results/paper_days.csv"
    days = pd.read_csv(log) if os.path.exists(log) else pd.DataFrame(columns=["day", "trades"])
    if a.cmd == "run":
        models = pickle.load(open(MODEL, "rb"))
        d, today = datetime.fromisoformat(START).date(), datetime.now(timezone.utc).date()
        while d < today:
            if str(d) not in set(days.day):
                t = run_day(str(d), a.work, models)
                t.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                days.loc[len(days)] = [str(d), len(t)]; days.to_csv(log, index=False)
                if len(t):
                    describe(t, str(d))
            d += timedelta(days=1)
    if not os.path.exists(OUT):
        print("还没有完整的模拟日"); return
    t = pd.read_csv(OUT)
    describe(t, f"累计（{len(days)} 天）")
    n, s = len(days), summary(t)
    if n >= 56:
        print("最终判定:", "有效" if s["p"] < .05 else "淘汰")
    elif n >= 28 and s["mean"] <= 0:
        print("28 天判定: 淘汰，停止模拟")
    else:
        print("判定: 观察中，尚无结论")


if __name__ == "__main__":
    main()
