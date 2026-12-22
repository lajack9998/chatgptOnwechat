"""主流程：python -m btc5m.run --data DATA --out OUT

切分（按时间，事先固定）：
  训练 08-14..10-15  只用来拟合概率校准
  验证 10-16..11-20  100 个假设做 BH-FDR
  测试 11-21..12-21  现行费率期，默认上锁
"""
import argparse, glob, importlib, json, os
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


def cached_build(a, lat, slip):
    """特征表按 (数据文件数, 延迟, 滑点) 缓存，迭代轮次不必重建。"""
    n = len(glob.glob(f"{a.data}/trades/*.parquet"))
    fn = f"{a.data}/feat_{n}_{lat}_{slip}.parquet"
    if not os.path.exists(fn):
        build(a.data, latency=lat, slip=slip).to_parquet(fn, index=False)
    d = pd.read_parquet(fn)
    return d[np.isfinite(d.z) & np.isfinite(d.up)]


def main(a):
    """多轮迭代规则（在计算任何盈亏之前定下）：
      G1 训练段均值为正
      G2 验证段 BH-FDR，检验总数 = 历轮全部假设（见 ledger.csv）
      G3 验证段压力测试（慢 8 秒 / 多滑 1 分）均值仍为正
      G4 测试段：默认上锁。只对通过 G1-G3 者开启，每个假设只开一次；
         单侧 p < 0.05 / 历史累计开启次数
    """
    os.makedirs(a.out, exist_ok=True)
    H = importlib.import_module(f"btc5m.{a.module}").registry()
    base = cached_build(a, a.latency, 0.0)
    sc = fit_scale(cut(base, "train"))
    res = pd.DataFrame([(a.round, f, n) for f, n, _ in H], columns=["round", "family", "name"])
    for k in ("train", "val"):
        res = res.join(evaluate(to_dict(cut(base, k), sc), H)[1].add_prefix(k + "_"))
    for lat, slip, nm in ((8, 0.0, "slow8"), (a.latency, .01, "slip1c")):
        _, s = evaluate(to_dict(cut(cached_build(a, lat, slip), "val"), sc), H)
        res[f"{nm}_mean"] = s["mean"]
    lf = f"{a.out}/ledger.csv"
    old = pd.read_csv(lf) if os.path.exists(lf) else pd.DataFrame(columns=["round", "test_p"])
    old = old[old["round"] != a.round]
    allp = np.r_[old["val_p"].values if len(old) else [], res.val_p.values].astype(float)
    res["G1"] = res.train_mean > 0
    res["G2"] = bh(allp, FDR_Q)[len(old):] & (res.val_n >= MIN_VAL)
    res["G3"] = (res.slow8_mean > 0) & (res.slip1c_mean > 0)
    opened = np.flatnonzero(res.G1 & res.G2 & res.G3 & (res.train_n + res.val_n >= MIN_TOTAL))
    n_open = int(old.test_p.notna().sum()) + len(opened)
    res["test_n"], res["test_mean"], res["test_lo"], res["test_p"], res["G4"] = 0, np.nan, np.nan, np.nan, False
    paths = {}
    if len(opened) and a.open_test:
        D = to_dict(cut(base, "test"), sc)
        for i in opened:
            t = simulate(D, H[i][2]); m = summary(t)
            res.loc[i, ["test_n", "test_mean", "test_lo", "test_p"]] = [m["n"], m["mean"], m["lo"], m["p"]]
            res.loc[i, "G4"] = m["p"] < .05 / n_open
            paths[H[i][1]] = kelly_path(t)
    pd.concat([old, res], ignore_index=True).to_csv(lf, index=False)
    print("markets", {k: int(cut(base, k).t0.nunique()) for k in SPLIT}, "scales", np.round(sc, 3))
    print("total hypotheses", len(allp), "| raw val p<.05:", int((res.val_p < .05).sum()),
          "| G1", int(res.G1.sum()), "| G1+G2", int((res.G1 & res.G2).sum()),
          "| G1-3", len(opened), "| test opened", a.open_test, "| PASS", int(res.G4.sum()))
    for k in ("train", "val"):
        v = model_vs_market(cut(base, k), sc)
        v.to_csv(f"{a.out}/model_vs_market_{k}.csv", index=False); print(k); print(v.round(4).to_string())
    cols = ["family", "name", "train_n", "train_mean", "train_t", "val_n", "val_mean", "val_t", "val_p", "slow8_mean", "slip1c_mean", "test_n", "test_mean", "test_p", "G4"]
    print(res.sort_values("val_p")[cols].head(a.top).round(4).to_string())
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--latency", type=int, default=5)
    p.add_argument("--round", type=int, default=1); p.add_argument("--module", default="hypotheses")
    p.add_argument("--open-test", action="store_true"); p.add_argument("--top", type=int, default=25)
    main(p.parse_args())
