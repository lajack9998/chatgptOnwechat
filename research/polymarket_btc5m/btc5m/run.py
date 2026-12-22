"""主流程：python -m btc5m.run --data DATA --out OUT

切分（按时间，事先固定）：
  训练 08-14..10-15  只用来拟合概率校准
  验证 10-16..11-20  100 个假设做 BH-FDR
  测试 11-21..12-21  现行费率期，只对幸存者下结论
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtri
from .collect import day_ts
from .engine import bh, simulate, summary
from .features import build
from .hypotheses import registry
from .pricing import kelly, log_growth, prob_up

SPLIT = {"train": ("2026-08-14", "2026-10-16"), "val": ("2026-10-16", "2026-11-21"), "test": ("2026-11-21", "2026-12-22")}
BUCKETS = [(10, 60), (61, 120), (121, 180), (181, 235), (236, 260), (261, 291)]
FDR_Q, MIN_VAL, MIN_TOTAL = 0.10, 300, 1000


def cut(df, k):
    a, b = (day_ts(x) for x in SPLIT[k])
    return df[(df.t0 >= a) & (df.t0 < b)]


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_scale(tr):
    out = []
    for a, b in BUCKETS:
        g = tr[(tr.s >= a) & (tr.s <= b)]
        z, y = g.z.values.astype(float), g.up.values
        out.append(float(minimize_scalar(lambda c: logloss(prob_up(z, c), y).mean(), bounds=(.3, 2), method="bounded").x))
    return out


def scale_of(s, sc):
    e = np.array([b[1] for b in BUCKETS])
    return np.asarray(sc)[np.searchsorted(e, s)]


def to_dict(df, sc):
    D = {c: df[c].values for c in df.columns}
    k = scale_of(D["s"], sc)
    D["p"] = np.clip(prob_up(D["z"].astype(float), k), .005, .995)
    D["pfun"] = lambda dz, zm: prob_up(k * dz + zm)
    return D


def model_vs_market(df, sc):
    """模型概率 vs 市场中间价：谁更准？负值 = 模型更准。"""
    D = to_dict(df, sc)
    mid = (D["ask"] + D["bid"]) / 2
    rows = []
    for a, b in BUCKETS:
        i = (D["s"] >= a) & (D["s"] <= b) & np.isfinite(mid)
        y, day = D["up"][i], D["t0"][i] // 86400
        lp, lm = logloss(D["p"][i], y), logloss(mid[i], y)
        g = pd.Series(lp - lm).groupby(day).mean()
        rows.append(dict(bucket=f"{a}-{b}s", n=int(i.sum()), model=lp.mean(), market=lm.mean(),
                         diff=(lp - lm).mean(), t=g.mean() / (g.std() / np.sqrt(len(g))),
                         spread=float(np.nanmedian((D["ask"] - D["bid"])[i]))))
    return pd.DataFrame(rows)


def evaluate(D, H):
    T = [simulate(D, f) for _, _, f in H]
    return T, pd.DataFrame([summary(t) for t in T])


def kelly_path(tr):
    """测试段按 1/4 凯利、单笔上限 2% 逐笔复利（理论值，未计容量）。"""
    f = np.minimum(kelly(tr.p.where(tr.side > 0, 1 - tr.p), tr.cost), .02)
    g = np.cumsum(log_growth(f, tr.pay.values == 1, tr.cost.values))
    return dict(final=float(np.exp(g[-1])), mdd=float(1 - np.exp((g - np.maximum.accumulate(g)).min()))) if len(tr) else {}


def main(a):
    os.makedirs(a.out, exist_ok=True)
    H = registry()
    base = build(a.data, latency=a.latency)
    base = base[np.isfinite(base.z) & np.isfinite(base.up)]
    sc = fit_scale(cut(base, "train"))
    res = pd.DataFrame([(f, n) for f, n, _ in H], columns=["family", "name"])
    trades = {}
    for k in SPLIT:
        trades[k], s = evaluate(to_dict(cut(base, k), sc), H)
        res = res.join(s.add_prefix(k + "_"))
    ntot = res.train_n + res.val_n + res.test_n
    res["G1_训练为正"] = res.train_mean > 0
    res["G2_验证FDR"] = bh(res.val_p, FDR_Q) & (res.val_n >= MIN_VAL)
    res["G3_测试下限为正"] = (res.test_lo > 0) & (ntot >= MIN_TOTAL)
    for lat, slip, nm in ((8, 0, "慢8秒"), (a.latency, .01, "多滑1分")):
        d = build(a.data, latency=lat, slip=slip)
        d = d[np.isfinite(d.z) & np.isfinite(d.up)]
        d = d[d.t0 >= day_ts(SPLIT["val"][0])]
        _, s = evaluate(to_dict(d, sc), H)
        res[f"压力_{nm}_mean"], res[f"压力_{nm}_lo"] = s["mean"], s["lo"]
    res["G4_压力为正"] = (res["压力_慢8秒_mean"] > 0) & (res["压力_多滑1分_mean"] > 0)
    res["通过"] = res[[c for c in res if c.startswith("G")]].all(axis=1)
    res.to_csv(f"{a.out}/results.csv", index=False)
    mm = {k: model_vs_market(cut(base, k), sc) for k in ("val", "test")}
    for k, v in mm.items():
        v.to_csv(f"{a.out}/model_vs_market_{k}.csv", index=False)
    surv = {}
    for i in np.flatnonzero(res["通过"]):
        surv[res.name[i]] = kelly_path(trades["test"][i])
        trades["test"][i].to_csv(f"{a.out}/trades_test_{i}.csv", index=False)
    info = dict(markets={k: int(cut(base, k).t0.nunique()) for k in SPLIT}, days={k: int((cut(base, k).t0 // 86400).nunique()) for k in SPLIT},
                scales=sc, latency=a.latency, funnel=[int(res[[c for c in res if c.startswith("G")][:j]].all(axis=1).sum()) for j in range(5)],
                raw_p05=int((res.val_p < .05).sum()), survivors=surv)
    json.dump(info, open(f"{a.out}/info.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    for k, v in mm.items():
        print(k); print(v.round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--latency", type=int, default=5)
    main(p.parse_args())
