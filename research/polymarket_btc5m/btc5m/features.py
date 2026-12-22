"""把原始数据变成 (市场 × 决策时刻) 特征表。

防偷看规则：在时刻 t，
  * 币安只用已收盘的秒（收盘时间 <= t）；
  * Polymarket 只用时间戳 <= t 的成交（链上时间戳比撮合晚，所以这是保守的）；
  * 成交价取时间戳 >= t + latency 的第一笔同方向成交，latency 必须大于链上时间戳滞后。
"""
import glob
import numpy as np
import pandas as pd
from .pricing import twap_moments, TWAP_W, TWAP_LAG

GRID = np.arange(10, 291, 5)
PRE, SECS = 60, 370      # 稠密表覆盖 [t0-60, t0+310)
STALE = 20               # 观察到的报价最多允许多旧（秒）
FILL_W = 5               # 吃单等待成交的窗口（秒）


class Spot:
    """币安 1 秒数据。约定：at(t) = 时刻 t 之前最后一个已收盘的秒。"""

    def __init__(self, data):
        b = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{data}/binance/*.parquet"))])
        b = b.drop_duplicates("ts").set_index("ts")
        b = b.reindex(range(b.index[0], b.index[-1] + 1))
        b["close"] = b.close.ffill()
        b = b.fillna(0.0)
        self.t0, px = int(b.index[0]), b.close.values
        self.px, self.lp = px, np.log(px)
        self.c = np.r_[0.0, np.cumsum(px)]
        r5 = np.r_[np.zeros(5), self.lp[5:] - self.lp[:-5]]
        self.v = np.r_[0.0, np.cumsum(r5 ** 2)] / 5         # 5 秒收益估每秒方差，减轻买卖价跳动
        self.flow = np.r_[0.0, np.cumsum(2 * b.buyvol.values.astype(float) - b.vol.values)]
        self.vol = np.r_[0.0, np.cumsum(b.vol.values.astype(float))]

    def at(self, t): return self.px[t - self.t0 - 1]
    def psum(self, a, b): return self.c[b - self.t0] - self.c[a - self.t0]      # [a, b) 的价格和
    def var1(self, t, w): return (self.v[t - self.t0] - self.v[t - self.t0 - w]) / w
    def ret(self, t, w): return self.lp[t - self.t0 - 1] - self.lp[t - self.t0 - 1 - w]

    def imb(self, t, w):
        i = t - self.t0
        return (self.flow[i] - self.flow[i - w]) / np.maximum(self.vol[i] - self.vol[i - w], 1e-9)

    def twap(self, t):
        """时刻 t 的结算 TWAP 的币安复制品。"""
        e = t - TWAP_LAG
        return self.psum(e - TWAP_W, e) / TWAP_W


def load_meta(data):
    m = pd.read_parquet(f"{data}/meta.parquet")
    return {d: m[m.dur == d].set_index("t0").sort_index() for d in (300, 900)}


def dense(tr, t0s, start=0, SECS=SECS):
    """逐笔成交 -> 每秒稠密表。返回以 Up 价格表示的卖一/买一观测和主动买卖流。

    主动买 Up@p 和主动卖 Down@1-p 吃的是同一个卖一；反之亦然。
    start: 表格起点相对 t0 的偏移（15m 市场取最后 5 分钟时用 600）。
    """
    n = len(t0s)
    row = pd.Series(np.arange(n), index=t0s).reindex(tr.t0).values
    sec = tr.ts.values - tr.t0.values - start + PRE
    ok = ~np.isnan(row) & (sec >= 0) & (sec < SECS)
    tr, key = tr[ok], (row[ok].astype(np.int64) * SECS + sec[ok])
    up, buy = tr.is_up.values.astype(bool), tr.buy.values.astype(bool)
    pu = np.where(up, tr.price.values, 1 - tr.price.values).astype(np.float64)
    is_ask, sz = up == buy, tr["size"].values.astype(np.float64)
    out = {}
    for nm, sel in (("ask", is_ask), ("bid", ~is_ask)):
        g = pd.Series(pu[sel]).groupby(key[sel])
        for stat, s in (("last", g.last()), ("med", g.median()), ("ext", g.max() if nm == "ask" else g.min())):
            a = np.full(n * SECS, np.nan, np.float32); a[s.index.values] = s.values
            out[f"{nm}_{stat}"] = a.reshape(n, SECS)
    out["flow"] = np.bincount(key, np.where(is_ask, sz, -sz), n * SECS).reshape(n, SECS)
    out["vol"] = np.bincount(key, sz, n * SECS).reshape(n, SECS)
    return out


def last_obs(a, cols, stale=STALE):
    """a[:, <=col] 中最近一个非空值，过旧则为 nan。"""
    idx = np.where(np.isnan(a), -10 ** 6, np.arange(a.shape[1]))
    idx = np.maximum.accumulate(idx, 1)[:, cols]
    v = np.take_along_axis(a, np.maximum(idx, 0), 1)
    return np.where(cols[None] - idx <= stale, v, np.nan)


def next_obs(a, cols, w=FILL_W):
    """a[:, col:col+w] 中第一个非空值。"""
    out = np.full((a.shape[0], len(cols)), np.nan, np.float32)
    for k in range(w):
        out = np.where(np.isnan(out), a[:, np.minimum(cols + k, a.shape[1] - 1)], out)
    return out


def ext_obs(a, cols, w, fn):
    out = np.full((a.shape[0], len(cols)), np.nan, np.float32)
    for k in range(w):
        out = fn(out, a[:, np.minimum(cols + k, a.shape[1] - 1)])
    return out


def fair_z(spot, t, end, strike, basis, var1):
    """结算价 >= strike 的标准化距离 z。"""
    wend = end - TWAP_LAG
    s_left = wend - t
    a = np.minimum(np.maximum(wend - TWAP_W, 0), t)
    acc = np.where(t > wend - TWAP_W, spot.psum(a, np.minimum(np.maximum(t, a), wend)), 0.0)
    mean, var = twap_moments(s_left, acc, spot.at(t), var1)
    noise = (0.35e-4) ** 2                      # 币安复制 TWAP 的残差
    return (np.log(mean / strike) - basis) / np.sqrt(var + noise)


def build(data, latency=5, slip=0.0):
    spot, meta = Spot(data), load_meta(data)
    m5, m15 = meta[300], meta[900]
    tr = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{data}/trades/*.parquet")], ignore_index=True)
    has = np.sort(tr.t0[tr.dur == 300].unique())
    # 滚动基差：最近 3 个起始价（在开盘时均已知）
    ks = m5.strike.dropna()
    basis = pd.Series(np.log(spot.twap(ks.index.values) / ks.values), index=ks.index).rolling(3).mean()
    ok = np.isin(has, basis.dropna().index) & np.isin(has, m5.index[m5.up.notna()])
    t0s = has[ok]
    D = dense(tr[tr.dur == 300], t0s)
    cols = GRID + PRE
    t = t0s[:, None] + GRID[None]
    F = dict(t0=np.broadcast_to(t0s[:, None], t.shape), s=np.broadcast_to(GRID[None], t.shape))
    F["up"] = np.broadcast_to(m5.up.reindex(t0s).values[:, None], t.shape)
    v5, v30 = spot.var1(t, 300), spot.var1(t, 1800)
    var1 = 0.5 * (v5 + v30)
    F["vr"], F["sig"] = np.sqrt(v5 / v30), np.sqrt(var1)
    K, B = m5.strike.reindex(t0s).values[:, None], basis.reindex(t0s).values[:, None]
    F["z"] = fair_z(spot, t, t0s[:, None] + 300, K, B, var1)
    for w in (5, 10, 20):
        F[f"mv{w}"] = spot.ret(t, w) / np.sqrt(var1 * w)
    F["bimb30"] = spot.imb(t, 30)
    lat = cols + latency
    F["ask"], F["bid"] = last_obs(D["ask_last"], cols), last_obs(D["bid_last"], cols)
    F["fask"], F["fbid"] = next_obs(D["ask_med"], lat) + slip, next_obs(D["bid_med"], lat) - slip
    for h in (15, 30):
        F[f"minbid{h}"] = ext_obs(D["bid_ext"], lat, h, np.fmin)
        F[f"maxask{h}"] = ext_obs(D["ask_ext"], lat, h, np.fmax)
    cf, cv = (np.pad(np.cumsum(D[x], 1), ((0, 0), (1, 0))) for x in ("flow", "vol"))
    for w in (10, 30, 60):
        vv = cv[:, cols + 1] - cv[:, cols + 1 - w]
        F[f"pimb{w}"] = np.where(vv >= 100, (cf[:, cols + 1] - cf[:, cols + 1 - w]) / np.maximum(vv, 1), 0)
    # 连涨连跌：只用已结束的市场；上一场结算与本场开盘同时刻，决策 >= t0+10 时已知
    streak, cur, prev, sd = {}, 0, None, m5.up
    for ts, u in sd.items():
        streak[ts] = cur if prev == ts - 300 else 0
        d = 1 if u == 1 else -1
        cur = cur + d if (prev == ts - 300 and np.sign(cur) == d) else d
        prev = ts
    F["streak"] = np.broadcast_to(pd.Series(streak).reindex(t0s).values[:, None], t.shape)
    # 15 分钟市场最后 5 分钟与本场共用同一个结算价，只是起始价不同
    p0 = t0s // 900 * 900
    D15 = dense(tr[tr.dur == 900], p0[t0s % 900 == 600], start=600)
    last3 = np.where(t0s % 900 == 600)[0]

    def spread(a):
        o = np.full(t.shape, np.nan); o[last3] = a; return o
    F["ask15"], F["bid15"] = spread(last_obs(D15["ask_last"], cols)), spread(last_obs(D15["bid_last"], cols))
    F["fask15"] = spread(next_obs(D15["ask_med"], lat)) + slip
    F["fbid15"] = spread(next_obs(D15["bid_med"], lat)) - slip
    K15 = m15.strike.reindex(p0).values[:, None]
    F["k15"] = np.broadcast_to(np.log(K15 / K), t.shape)
    F["up15"] = np.broadcast_to(m15.up.reindex(p0).values[:, None], t.shape)
    F["z15"] = np.where(t0s[:, None] % 900 == 600, fair_z(spot, t, t0s[:, None] + 300, K15, B, var1), np.nan)
    df = pd.DataFrame({k: np.asarray(v).ravel().astype(np.int64 if k == "t0" else np.float32) for k, v in F.items()})
    return df


GRID15 = np.arange(10, 891, 10)


def load_trades(data, dur):
    """只读入一种期限，省内存。"""
    fs = sorted(glob.glob(f"{data}/trades/*.parquet"))
    return pd.concat([pd.read_parquet(f, filters=[("dur", "==", dur)]) for f in fs], ignore_index=True)


def build15(data, latency=5, slip=0.0):
    """完整 15 分钟市场的特征表，防偷看规则与 build 相同。另附同时刻 5 分钟盘的报价。"""
    spot, meta = Spot(data), load_meta(data)
    m5, m15 = meta[300], meta[900]
    ks = m5.strike.dropna()
    basis = pd.Series(np.log(spot.twap(ks.index.values) / ks.values), index=ks.index).rolling(3).mean()
    tr = load_trades(data, 900)
    t0s = np.sort(tr.t0.unique())
    ok = np.isin(t0s, m15.index[m15.up.notna() & m15.strike.notna()]) & np.isin(t0s, basis.dropna().index)
    t0s = t0s[ok]
    D = dense(tr, t0s, SECS=PRE + 910)
    del tr
    cols, lat = GRID15 + PRE, GRID15 + PRE + latency
    t = t0s[:, None] + GRID15[None]
    v5, v30 = spot.var1(t, 300), spot.var1(t, 1800)
    var1 = .5 * (v5 + v30)
    # 基差用决策时已知的最近一个 5 分钟起始价更新
    B = basis.reindex(((t - 10) // 300 * 300).ravel()).values.reshape(t.shape)
    B = np.where(np.isnan(B), basis.reindex(t0s).values[:, None], B)
    F = dict(t0=np.broadcast_to(t0s[:, None], t.shape), s=np.broadcast_to(GRID15[None], t.shape),
             up=np.broadcast_to(m15.up.reindex(t0s).values[:, None], t.shape), vr=np.sqrt(v5 / v30), sig=np.sqrt(var1),
             z=fair_z(spot, t, t0s[:, None] + 900, m15.strike.reindex(t0s).values[:, None], B, var1))
    for w in (5, 10, 20, 60):
        F[f"mv{w}"] = spot.ret(t, w) / np.sqrt(var1 * w)
    F["bimb30"] = spot.imb(t, 30)
    F["ask"], F["bid"] = last_obs(D["ask_last"], cols), last_obs(D["bid_last"], cols)
    F["fask"], F["fbid"] = next_obs(D["ask_med"], lat) + slip, next_obs(D["bid_med"], lat) - slip
    for h in (15, 30):
        F[f"minbid{h}"], F[f"maxask{h}"] = ext_obs(D["bid_ext"], lat, h, np.fmin), ext_obs(D["ask_ext"], lat, h, np.fmax)
    cf, cv = (np.pad(np.cumsum(D[x], 1), ((0, 0), (1, 0))) for x in ("flow", "vol"))
    for w in (30, 60):
        vv = cv[:, cols + 1] - cv[:, cols + 1 - w]
        F[f"pimb{w}"] = np.where(vv >= 100, (cf[:, cols + 1] - cf[:, cols + 1 - w]) / np.maximum(vv, 1), 0)
    del D, cf, cv
    # 同时刻 5 分钟盘报价：逐个三分之一段取
    tr5 = load_trades(data, 300)
    a5, b5, z5 = (np.full(t.shape, np.nan) for _ in range(3))
    for third in range(3):
        g = np.flatnonzero((GRID15 > third * 300) & (GRID15 < (third + 1) * 300))
        q0 = t0s + third * 300
        E = dense(tr5[tr5.t0 % 900 == third * 300], q0)
        c5 = GRID15[g] - third * 300 + PRE
        a5[:, g], b5[:, g] = last_obs(E["ask_last"], c5), last_obs(E["bid_last"], c5)
        z5[:, g] = fair_z(spot, t[:, g], q0[:, None] + 300, m5.strike.reindex(q0).values[:, None], B[:, g], var1[:, g])
    F.update(ask5=a5, bid5=b5, z5=z5)
    return pd.DataFrame({k: np.asarray(v).ravel().astype(np.int64 if k == "t0" else np.float32) for k, v in F.items()})


GRIDP = np.arange(-45, 11, 5)


def build_pre(data, dur, latency=5, slip=0.0, spot=None):
    """开盘前后的特征表。起始价是 [t0-64, t0-4) 的均价，开盘前可用已实现部分 + 现价预估。

    只用时刻 t 之前的数据；不使用官方起始价（它在 t0 之后才公布），也不需要基差（两端同源，相互抵消）。
    """
    spot = spot or Spot(data)
    m = load_meta(data)[dur]
    tr = load_trades(data, dur)
    t0s = np.sort(tr.t0.unique())
    t0s = t0s[np.isin(t0s, m.index[m.up.notna()])]
    D = dense(tr, t0s, SECS=PRE + 60)
    cols, lat = GRIDP + PRE, GRIDP + PRE + latency
    t, o = t0s[:, None] + GRIDP[None], t0s[:, None]
    var1 = .5 * (spot.var1(t, 300) + spot.var1(t, 1800))
    e = o - TWAP_LAG
    a = e - TWAP_W
    done, S = np.clip(t, a, e), spot.at(t)
    r = e - done                                              # 起始价窗口内尚未实现的秒数
    khat = (spot.psum(np.broadcast_to(a, t.shape), done) + r * S) / TWAP_W
    h = (o + dur - TWAP_LAG - TWAP_W - np.maximum(t, e)) + TWAP_W / 3 + r / 3
    F = dict(t0=np.broadcast_to(o, t.shape), s=np.broadcast_to(GRIDP[None], t.shape),
             up=np.broadcast_to(m.up.reindex(t0s).values[:, None], t.shape),
             z=np.log(S / khat) / np.sqrt(var1 * h + (.35e-4) ** 2),
             ask=last_obs(D["ask_last"], cols), bid=last_obs(D["bid_last"], cols),
             fask=next_obs(D["ask_med"], lat) + slip, fbid=next_obs(D["bid_med"], lat) - slip)
    return pd.DataFrame({k: np.asarray(v).ravel().astype(np.int64 if k == "t0" else np.float32) for k, v in F.items()})


def big_trades(data, thr=1000):
    """5m 市场每 5 秒格内（(t-5, t]）最大单笔 >= thr 的方向（+1 = 主动推高 Up）。"""
    tr = load_trades(data, 300)
    tr = tr[tr["size"] >= thr]
    s = np.ceil((tr.ts - tr.t0) / 5) * 5
    d = np.where(tr.is_up == tr.buy, 1.0, -1.0) * tr["size"]
    return pd.DataFrame(dict(t0=tr.t0.values, s=s.values, big=d.values)).groupby(["t0", "s"]).big.sum()
