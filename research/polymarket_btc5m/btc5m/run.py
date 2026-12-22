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
    tr = tr.sort_values(["t0", "s"], kind="stable")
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


class Views:
    """(时间段, 延迟, 滑点) -> 特征字典。模型只在训练段、基准延迟下拟合一次。"""

    def __init__(self, a):
        self.a = a
        self.sc = fit_scale(cut(cached_build(a, a.latency, 0.0), "train"))

    def __call__(self, split, lat, slip):
        return to_dict(cut(cached_build(self.a, lat, slip), split), self.sc)


def load_ledger(fn, rnd):
    """历轮账本。同一轮不许重跑：测试段只能看一次，旧记录不可覆盖。"""
    old = pd.read_csv(fn) if os.path.exists(fn) else pd.DataFrame(columns=["round", "name", "val_p", "test_p"])
    if (old["round"] == rnd).any():
        raise SystemExit(f"第 {rnd} 轮已在账本中，拒绝重跑")
    return old


def gate_fdr(old_p, new_p):
    """BH-FDR，总数包含历轮全部假设；返回本轮各假设是否通过。"""
    allp = np.r_[np.asarray(old_p, float), np.asarray(new_p, float)]
    return bh(allp, FDR_Q)[len(old_p):]


def main(a):
    """多轮迭代规则（在计算任何盈亏之前定下）：
      G1 训练段均值为正
      G2 验证段 BH-FDR，检验总数 = 历轮全部假设（见 ledger.csv）
      G3 验证段压力测试（慢 8 秒 / 多滑 1 分）均值仍为正
      G4 测试段：默认上锁。只对通过 G1-G3 者开启，每个假设只开一次；
         单侧 p < 0.05 / 历史累计开启次数
    """
    os.makedirs(a.out, exist_ok=True)
    lf = f"{a.out}/ledger.csv"
    old = load_ledger(lf, a.round)
    mod = importlib.import_module(f"btc5m.{a.module}")
    H = mod.registry()
    view = getattr(mod, "Views", Views)(a)      # 模块可自带模型；默认只有概率校准
    res = pd.DataFrame([(a.round, f, n) for f, n, _ in H], columns=["round", "family", "name"])
    for k in ("train", "val"):
        res = res.join(evaluate(view(k, a.latency, 0.0), H)[1].add_prefix(k + "_"))
    for lat, slip, nm in ((8, 0.0, "slow8"), (a.latency, .01, "slip1c")):
        res[f"{nm}_mean"] = evaluate(view("val", lat, slip), H)[1]["mean"]
    res["G1"] = res.train_mean > 0
    res["G2"] = gate_fdr(old.val_p, res.val_p) & (res.val_n >= MIN_VAL)
    res["G3"] = (res.slow8_mean > 0) & (res.slip1c_mean > 0)
    opened = np.flatnonzero(res.G1 & res.G2 & res.G3 & (res.train_n + res.val_n >= MIN_TOTAL))
    n_open = int(old.test_p.notna().sum()) + len(opened)
    res["test_n"], res["test_mean"], res["test_lo"], res["test_p"], res["G4"] = 0, np.nan, np.nan, np.nan, False
    paths = {}
    if len(opened) and a.open_test:
        D = view("test", a.latency, 0.0)
        for i in opened:
            t = simulate(D, H[i][2]); m = summary(t)
            res.loc[i, ["test_n", "test_mean", "test_lo", "test_p"]] = [m["n"], m["mean"], m["lo"], m["p"]]
            res.loc[i, "G4"] = m["p"] < .05 / n_open
            paths[H[i][1]] = kelly_path(t)
    pd.concat([old, res], ignore_index=True).to_csv(lf, index=False)
    print("total hypotheses", len(old) + len(res),
          "| G1", int(res.G1.sum()), "| G1+G2", int((res.G1 & res.G2).sum()),
          "| G1-3", len(opened), "| test opened", a.open_test, "| PASS", int(res.G4.sum()))
    # 验证段明细只写入账本，不打印：新假设只能从训练段得来
    cols = ["family", "name", "train_n", "train_mean", "train_t", "G1", "G2", "G3", "test_n", "test_mean", "test_p", "G4"]
    print(res.sort_values("train_t", ascending=False)[cols].head(a.top).round(4).to_string())
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--latency", type=int, default=5)
    p.add_argument("--round", type=int, default=1); p.add_argument("--module", default="hypotheses")
    p.add_argument("--open-test", action="store_true"); p.add_argument("--top", type=int, default=25)
    main(p.parse_args())
