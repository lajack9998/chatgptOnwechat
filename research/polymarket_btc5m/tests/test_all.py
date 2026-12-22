import numpy as np, pandas as pd, pytest
from btc5m import features as F
from btc5m.engine import bh, simulate, summary
from btc5m.hypotheses import registry, et, weekday, value_limit
from btc5m.pricing import fee, kelly, twap_moments, prob_up
from btc5m.run import to_dict, BUCKETS, load_ledger, gate_fdr

T0 = 1790000100 // 900 * 900


def make(tmp, n=60, seed=0, edit=None):
    """合成数据：市场价格 = 真实公允概率 + 对称价差。edit(binance, trades) 可篡改。"""
    rng = np.random.default_rng(seed)
    start = T0 - 7200
    N = 7200 + n * 300 + 600
    px = 60000 * np.exp(np.cumsum(rng.normal(0, 5e-5, N)))
    vol = rng.uniform(1, 2, N)
    b = pd.DataFrame(dict(ts=np.arange(start, start + N), close=px, vol=vol, buyvol=vol * rng.uniform(0, 1, N)))
    (tmp / "binance").mkdir(exist_ok=True); (tmp / "trades").mkdir(exist_ok=True)
    c = np.r_[0, np.cumsum(px)]
    tw = lambda t: (c[t - 4 - start] - c[t - 64 - start]) / 60
    meta, tr = [], []
    for dur in (300, 900):
        for t0 in range(T0 - (1500 if dur == 300 else 900), T0 + n * 300, dur):
            k, f = tw(t0), tw(min(t0 + dur, start + N))
            meta.append(dict(t0=t0, dur=dur, up=float(f >= k), strike=k, final=f))
            if t0 < T0: continue
            for s in range(1, dur + 5):
                left = dur - 4 - s
                t = t0 + s
                acc = c[t - start] - c[max(t0 + dur - 64, 0) - start] if left < 60 else 0
                m, v = twap_moments(left, acc, px[t - start - 1], 25e-10) if left > 0 else (f, 0)
                p = float(np.clip(prob_up(np.log(m / k) / np.sqrt(v + 1e-12)), .02, .98))
                tr += [(t, True, True, p + .01, 50, t0, dur, t0 // 900 * 900), (t, True, False, p - .01, 50, t0, dur, t0 // 900 * 900)]
    tr = pd.DataFrame(tr, columns=["ts", "is_up", "buy", "price", "size", "t0", "dur", "block"])
    if edit: b, tr = edit(b, tr)
    b.to_parquet(tmp / "binance/x.parquet"); tr.to_parquet(tmp / "trades/x.parquet")
    pd.DataFrame(meta).to_parquet(tmp / "meta.parquet")
    return str(tmp)


def test_fee_matches_docs():
    assert fee(.5) * 100 == pytest.approx(1.25) and fee(.3) * 100 == pytest.approx(1.05)


def test_twap_variance_by_simulation():
    rng = np.random.default_rng(1)
    for left in (200, 60, 25):
        w = np.cumsum(rng.normal(0, 1e-4, (20000, left)), 1)
        r = min(left, 60)
        _, v = twap_moments(left, (60 - r) * 1.0, 1.0, 1e-8)
        assert (w[:, -r:].sum(1) / 60).var() == pytest.approx(float(v), rel=.06)


def test_no_lookahead(tmp_path):
    """篡改时刻 t 之后的一切，t 时刻的信号特征必须一字不变。"""
    t = T0 + 300 * 10 + 150
    def future(b, tr):
        b = b.copy(); b.loc[b.ts >= t, ["close", "vol", "buyvol"]] *= 1.05
        tr = tr.copy(); tr.loc[tr.ts > t, "price"] = .5
        return b, tr
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    A, B = F.build(make(tmp_path / "a", 20)), F.build(make(tmp_path / "b", 20, edit=future))
    sig = [c for c in A if c not in ("fask", "fbid", "minbid15", "minbid30", "maxask15", "maxask30", "fask15", "fbid15", "up", "up15")]
    past = A.t0 + A.s <= t
    pd.testing.assert_frame_equal(A.loc[past, sig], B.loc[past, sig])
    assert not A.loc[~past, sig].equals(B.loc[~past, sig])


def test_fill_after_latency(tmp_path):
    def mark(b, tr):
        tr = tr.copy(); tr["price"] = np.where(tr.buy, .3 + (tr.ts - tr.t0) / 1000, .1); return b, tr
    d = F.build(make(tmp_path, 6, edit=mark), latency=5)
    assert np.allclose(d.fask, .3 + (d.s + 5) / 1000, atol=1e-5) and np.allclose(d.ask, .3 + d.s / 1000, atol=1e-5)


def test_fair_market_yields_no_strategy(tmp_path):
    """公平市场 + 费用：不应有任何假设通过 FDR。"""
    d = F.build(make(tmp_path, 900, seed=3)); d = d[np.isfinite(d.z)]
    D = to_dict(d, [1.0] * len(BUCKETS))
    s = pd.DataFrame([summary(simulate(D, f)) for _, _, f in registry()])
    assert not (bh(s.p, .10) & (s.n >= 300)).any()
    assert s["mean"][s.n >= 300].mean() < 0


def test_detects_planted_edge(tmp_path):
    """把市场价格整体压低 10 分：买 Up 必须被识别为有利可图。"""
    def cheap(b, tr):
        tr = tr.copy(); tr["price"] = (tr.price - .10).clip(.02, .98); return b, tr
    d = F.build(make(tmp_path, 900, seed=4, edit=cheap)); d = d[np.isfinite(d.z)]
    s = summary(simulate(to_dict(d, [1.0] * len(BUCKETS)), registry()[1][2]))
    assert s["n"] > 300 and s["t"] > 3 and s["mean"] > .02   # 仅 4 天，自由度 3，故看 t 而非 p


def test_misc():
    assert len({(a, b) for a, b, _ in registry()}) == 100
    assert kelly(.55, .5125) == pytest.approx(.25 * .0375 / .4875) and kelly(.5, .5125) == 0
    assert bh([.001, .02, .9, .8], .1).tolist() == [True, True, False, False]
    D = dict(p=np.array([.6])); c = value_limit(D, np.array([1]), .02)
    assert c + fee(c) == pytest.approx(.58)
    D = dict(t0=np.array([pd.Timestamp("2026-10-30 13:30", tz="UTC").timestamp(), pd.Timestamp("2026-11-02 14:30", tz="UTC").timestamp()]))
    assert et(D).tolist() == [9.5, 9.5] and weekday(D).tolist() == [4, 0]


def test_round_cannot_be_rerun(tmp_path):
    fn = str(tmp_path / "ledger.csv")
    assert len(load_ledger(fn, 1)) == 0
    pd.DataFrame([dict(round=1, name="x", val_p=.5, test_p=np.nan)]).to_csv(fn, index=False)
    assert len(load_ledger(fn, 2)) == 1
    with pytest.raises(SystemExit):
        load_ledger(fn, 1)


def test_fdr_counts_all_rounds():
    assert gate_fdr([], [.004]).tolist() == [True]
    assert gate_fdr([.5] * 99, [.004]).tolist() == [False]      # 0.004 > 0.1/100
    assert gate_fdr([.5] * 99, [.0009]).tolist() == [True]


def test_no_lookahead_15m(tmp_path):
    t = T0 + 900 * 4 + 750
    def future(b, tr):
        b = b.copy(); b.loc[b.ts >= t, ["close", "vol", "buyvol"]] *= 1.05
        tr = tr.copy(); tr.loc[tr.ts > t, "price"] = .5
        return b, tr
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    A, B = F.build15(make(tmp_path / "a", 21)), F.build15(make(tmp_path / "b", 21, edit=future))
    sig = [c for c in A if c not in ("fask", "fbid", "minbid15", "minbid30", "maxask15", "maxask30", "up")]
    past = A.t0 + A.s <= t
    assert A.loc[past, ["ask", "ask5", "z", "z5"]].notna().mean().min() > .9
    pd.testing.assert_frame_equal(A.loc[past, sig], B.loc[past, sig])
    assert not A.loc[~past, sig].equals(B.loc[~past, sig])


@pytest.mark.parametrize("dur", [300, 900])
def test_no_lookahead_preopen(tmp_path, dur):
    t = T0 + 900 * 4 - 15                      # 开盘前 15 秒
    def future(b, tr):
        b = b.copy(); b.loc[b.ts >= t, "close"] *= 1.05
        tr = tr.copy(); tr.loc[tr.ts > t, "price"] = .5
        return b, tr
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    A, B = F.build_pre(make(tmp_path / "a", 21), dur), F.build_pre(make(tmp_path / "b", 21, edit=future), dur)
    past, sig = A.t0 + A.s <= t, ["t0", "s", "z", "ask", "bid"]
    pd.testing.assert_frame_equal(A.loc[past, sig], B.loc[past, sig])
    assert not A.loc[~past, sig].equals(B.loc[~past, sig])


def test_preopen_z_uses_forming_strike(tmp_path):
    """开盘前 z 的符号应能预测真实起始价与现价的关系。"""
    d = F.build_pre(make(tmp_path, 60, seed=5), 300)
    m = pd.read_parquet(tmp_path / "meta.parquet"); k = m[m.dur == 300].set_index("t0").strike.reindex(d.t0).values
    sp = F.Spot(str(tmp_path)); real = np.log(sp.at((d.t0 + d.s).values.astype(int)) / k)
    i = (d.s == 0).values
    assert np.corrcoef(d.z[i], real[i])[0, 1] > .95


def test_pooled_assets_do_not_collapse():
    """两个资产在同一 t0 都有信号时应算两笔。"""
    from btc5m.round_4 import pool
    d = dict(t0=np.array([300, 300, 600]), s=np.array([10, 15, 10]), up=np.ones(3), p=np.full(3, .9), fask=np.full(3, .5),
             fbid=np.full(3, .49), pfun=lambda: 0)
    P = pool([d, d])
    r = simulate(P, lambda D: (np.ones(6), "take", np.full(6, .6)))
    assert len(r) == 4 and r.asset.tolist() == [0, 0, 1, 1]


def test_paper_bankroll_caps_stake():
    """单笔不超过 20 美元；同场次共用开场权益。"""
    import subprocess, sys, os
    code = ("import numpy as np, pandas as pd; from btc5m import paper as P;"
            "t=pd.DataFrame(dict(t0=[900,900],side=[1,-1],p=[.9,.1],cost=[.5,.5],pay=[1.,0.],pnl=[.5,-.5]));"
            "e,m,_=P.bankroll(t); assert abs(e-1000)<1e-9, e;"
            "e,m,_=P.bankroll(t[:1]); assert abs(e-1020)<1e-9, e")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root)
