"""归因（只读训练段）：把每股盈亏拆成 信号优势 - 半价差 - 延迟漂移 - 费用。

  信号优势 = 兑付 - 决策时中间价；半价差 = 观测报价 - 中间价；延迟漂移 = 成交价 - 观测报价
用法: python -m btc5m.diagnose --data DATA --module hypotheses
"""
import argparse, importlib
import numpy as np
import pandas as pd
from .engine import simulate, summary
from .run import cached_build, cut, fit_scale, to_dict


def decompose(df, D, f):
    tr = simulate(D, f)
    if len(tr) < 30:
        return None
    q = df[["t0", "s", "ask", "bid"]].set_index(["t0", "s"])
    x = q.reindex(pd.MultiIndex.from_arrays([tr.t0, tr.s]))
    up = tr.side.values > 0
    mid = (x.ask.values + x.bid.values) / 2
    mid = np.where(up, mid, 1 - mid)
    seen = np.where(up, x.ask.values, 1 - x.bid.values)
    maker = f(D)[1].startswith("make")
    if maker:
        seen = tr.price.values
    return dict(n=len(tr), alpha=np.nanmean(tr.pay - mid), half_spread=np.nanmean(seen - mid),
                drift=np.nanmean(tr.price - seen), fee=(tr.cost - tr.price).mean(), net=tr.pnl.mean(), t=summary(tr)["t"])


def main(a):
    a.latency = 5
    base = cut(cached_build(a, 5, 0.0), "train")
    D = to_dict(base, fit_scale(base))
    rows = []
    for fam, name, f in importlib.import_module(f"btc5m.{a.module}").registry():
        if f(D)[1] == "arb":
            continue
        r = decompose(base, D, f)
        if r:
            rows.append(dict(family=fam, name=name, **r))
    r = pd.DataFrame(rows)
    print(r.round(4).to_string())
    w = r.groupby("family").apply(lambda g: pd.Series({c: np.average(g[c], weights=g.n) for c in ("alpha", "half_spread", "drift", "fee", "net")}), include_groups=False)
    print(w.round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--module", default="hypotheses")
    main(p.parse_args())
