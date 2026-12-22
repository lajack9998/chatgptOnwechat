"""采集真实数据：Gamma 市场元数据、Data API v2 逐笔成交、币安 1 秒 K 线。

用法:
  python -m btc5m.collect meta    --data DATA --start 2026-08-14 --end 2026-12-21
  python -m btc5m.collect binance --data DATA --start 2026-08-13 --end 2026-12-21
  python -m btc5m.collect trades  --data DATA --minutes 60
"""
import argparse, asyncio, io, json, os, random, time, zipfile
from datetime import datetime, timedelta, timezone

import aiohttp
import numpy as np
import pandas as pd

GAMMA = "https://gamma-api.polymarket.com/events"
TRADES = "https://data-api.polymarket.com/v2/trades"
BINANCE = "https://data.binance.vision/data/spot/daily/klines/{0}USDT/1s/{0}USDT-1s-{1}.zip"
MIN_SHARES = 5  # 平台最小下单量；更小的成交对撮合模拟没有意义


def day_ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


class Limiter:
    """全局匀速限流。"""

    def __init__(self, rate):
        self.gap, self.next = 1 / rate, 0.0

    async def wait(self):
        now = time.monotonic()
        self.next = max(self.next + self.gap, now)
        await asyncio.sleep(self.next - now)


async def get(sess, lim, url, params, tries=8):
    for k in range(tries):
        await lim.wait()
        try:
            async with sess.get(url, params=params) as r:
                if r.status == 200:
                    return await r.json()
                if r.status not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"{r.status} {(await r.text())[:200]}")
                await asyncio.sleep(float(r.headers.get("Retry-After", 0)) + 1 + k)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            await asyncio.sleep(1 + 2 * k)
    raise RuntimeError(f"giving up: {url} {str(params)[:120]}")


def session():
    return aiohttp.ClientSession(trust_env=True, timeout=aiohttp.ClientTimeout(total=60),
                                 connector=aiohttp.TCPConnector(limit=32))


def parse_event(e, dur):
    m = e["markets"][0]
    md = e.get("eventMetadata") or {}
    px = json.loads(m.get("outcomePrices") or "[]")
    outs = json.loads(m["outcomes"])
    up = None
    if m.get("closed") and len(px) == 2 and {float(x) for x in px} == {0.0, 1.0}:
        up = float(px[outs.index("Up")])
    return dict(t0=int(e["slug"].rsplit("-", 1)[1]), dur=dur, cond=m["conditionId"],
                up_index=outs.index("Up"), up=up, strike=md.get("priceToBeat"),
                final=md.get("finalPrice"), config=m.get("cryptoMarketConfigId"),
                volume=float(m.get("volumeNum") or 0))


async def meta(a):
    lim, sem, rows = Limiter(12), asyncio.Semaphore(12), []
    async with session() as s:
        async def one(dur, ts):
            async with sem:
                tag = f"{a.asset}-updown-{dur // 60}m-"
                q = [("slug", f"{tag}{t}") for t in ts] + [("limit", "100")]
                for e in await get(s, lim, GAMMA, q):
                    if e.get("markets"):
                        rows.append(parse_event(e, dur))
        jobs = []
        for dur in (300, 900):
            ts = list(range(day_ts(a.start), day_ts(a.end), dur))
            jobs += [one(dur, ts[i:i + 50]) for i in range(0, len(ts), 50)]
        await asyncio.gather(*jobs)
    df = pd.DataFrame(rows).drop_duplicates(["dur", "t0"]).sort_values(["dur", "t0"])
    df.to_parquet(f"{a.data}/meta.parquet", index=False)
    print(df.groupby(["dur", "config"], dropna=False).agg(
        n=("t0", "size"), resolved=("up", "count"), strike=("strike", "count"), final=("final", "count")))


async def binance(a):
    os.makedirs(f"{a.data}/binance", exist_ok=True)
    lim, sem = Limiter(6), asyncio.Semaphore(6)
    days, d = [], datetime.fromisoformat(a.start)
    while d < datetime.fromisoformat(a.end):
        days.append(d.strftime("%Y-%m-%d")); d += timedelta(days=1)
    async with session() as s:
        async def one(day):
            out = f"{a.data}/binance/{day}.parquet"
            if os.path.exists(out):
                return
            async with sem:
                await lim.wait()
                async with s.get(BINANCE.format(a.asset.upper(), day)) as r:
                    r.raise_for_status()
                    raw = await r.read()
            z = zipfile.ZipFile(io.BytesIO(raw))
            df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4, 5, 9])
            df.columns = ["ts", "close", "vol", "buyvol"]
            df["ts"] = (df.ts // (10 ** 6 if df.ts.iloc[0] > 10 ** 14 else 10 ** 3)).astype("int64")
            df.astype({"close": "float64", "vol": "float32", "buyvol": "float32"}).to_parquet(out, index=False)
        await asyncio.gather(*[one(x) for x in days])
    print("binance days", len(days))


async def trades(a):
    """按随机顺序抓 15 分钟区块（1 个 15m 市场 + 其中 3 个 5m 市场），随时可中断/续抓。"""
    os.makedirs(f"{a.data}/trades", exist_ok=True)
    m = pd.read_parquet(f"{a.data}/meta.parquet")
    m = m[m.up.notna() & m.dur.isin([int(x) for x in a.durs.split(",")])]
    blocks = {k: g[["t0", "dur", "cond", "up_index"]].values.tolist() for k, g in m.groupby(m.t0 // 900 * 900)}
    done = {int(b) for f in os.listdir(f"{a.data}/trades")
            for b in pd.read_parquet(f"{a.data}/trades/{f}", columns=["block"]).block.unique()}
    order = sorted(blocks); random.Random(7).shuffle(order)
    order = [b for b in order if b not in done]
    lim, stop, t_begin = Limiter(a.rate), time.time() + a.minutes * 60, time.time()
    buf, stat = [], dict(blocks=0, fail=0)

    def flush():
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(f"{a.data}/trades/{time.time_ns()}.parquet", index=False)
            buf.clear()

    async with session() as s:
        async def market(t0, dur, cond, up_index):
            cur, rows = None, []
            while True:
                q = dict(condition=cond, limit=1000, filter_amount=MIN_SHARES)
                if cur:
                    q["cursor"] = cur
                j = await get(s, lim, TRADES, q)
                rows += [(x["timestamp"], x["outcome_index"] == up_index, x["side"] == "BUY", x["price"], x["size"])
                         for x in j["data"] if t0 - 60 <= x["timestamp"] <= t0 + dur + 10]
                cur = j["pagination"]["next_cursor"]
                if not cur or (j["data"] and j["data"][-1]["timestamp"] < t0 - 60):
                    break
            rows.reverse()  # 接口按时间倒序返回
            df = pd.DataFrame(rows, columns=["ts", "is_up", "buy", "price", "size"])
            df["t0"], df["dur"] = t0, dur
            return df

        async def worker():
            while order and time.time() < stop:
                b = order.pop()
                try:
                    dfs = await asyncio.gather(*[market(*x) for x in blocks[b]])
                except RuntimeError as e:
                    stat["fail"] += 1; print("fail", b, e, flush=True); continue
                d = pd.concat(dfs, ignore_index=True); d["block"] = b
                buf.append(d.astype({"price": "float32", "size": "float32", "dur": "int16"}))
                stat["blocks"] += 1
                if len(buf) >= 200:
                    flush(); print(int(time.time() - t_begin), "s", stat, "left", len(order), flush=True)
        await asyncio.gather(*[worker() for _ in range(8)])
        flush()
    print("done", stat)


async def wallets(a):
    """5m 市场的吃单+挂单双方成交，地址只存哈希编号。只抓 trades 已覆盖的区块，随机顺序、可中断。"""
    import hashlib
    out = f"{a.data}/wallets"; os.makedirs(out, exist_ok=True)
    m = pd.read_parquet(f"{a.data}/meta.parquet")
    m = m[(m.dur == 300) & m.up.notna()]
    done = {int(b) for f in os.listdir(out) for b in pd.read_parquet(f"{out}/{f}", columns=["block"]).block.unique()}
    blocks = {k: g[["t0", "cond", "up_index"]].values.tolist() for k, g in m.groupby(m.t0 // 900 * 900) if k not in done}
    order = sorted(blocks); random.Random(11).shuffle(order)
    lim, stop, buf, stat, ids = Limiter(a.rate), time.time() + a.minutes * 60, [], dict(blocks=0, fail=0), {}

    def wid(x):
        if x not in ids:
            ids[x] = int.from_bytes(hashlib.sha256(x.encode()).digest()[:8], "big", signed=True)
        return ids[x]

    def flush():
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(f"{out}/{time.time_ns()}.parquet", index=False); buf.clear()

    async with session() as s:
        async def market(t0, cond, up_index):
            cur, rows = None, []
            while True:
                q = dict(condition=cond, limit=1000, filter_amount=MIN_SHARES, taker_only="false")
                if cur:
                    q["cursor"] = cur
                j = await get(s, lim, TRADES, q)
                rows += [(t0, x["timestamp"], wid(x["proxy_wallet"]), x["outcome_index"] == up_index, x["side"] == "BUY", x["price"], x["size"])
                         for x in j["data"] if t0 - 60 <= x["timestamp"] <= t0 + 310]
                cur = j["pagination"]["next_cursor"]
                if not cur or (j["data"] and j["data"][-1]["timestamp"] < t0 - 60):
                    return rows

        async def worker():
            while order and time.time() < stop:
                b = order.pop()
                try:
                    r = sum(await asyncio.gather(*[market(*x) for x in blocks[b]]), [])
                except RuntimeError as e:
                    stat["fail"] += 1; print("fail", b, e, flush=True); continue
                d = pd.DataFrame(r, columns=["t0", "ts", "w", "is_up", "buy", "price", "size"]); d["block"] = b
                buf.append(d.astype({"price": "float32", "size": "float32"})); stat["blocks"] += 1
                if len(buf) >= 200:
                    flush(); print(stat, flush=True)
        await asyncio.gather(*[worker() for _ in range(8)])
        flush()
    print("done", stat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["meta", "binance", "trades", "wallets"])
    p.add_argument("--data", required=True); p.add_argument("--asset", default="btc")
    p.add_argument("--durs", default="300,900", help="trades 要抓的市场期限（秒）")
    p.add_argument("--start", default="2026-08-14"); p.add_argument("--end", default="2026-12-21")
    p.add_argument("--minutes", type=float, default=60); p.add_argument("--rate", type=float, default=22)
    a = p.parse_args()
    os.makedirs(a.data, exist_ok=True)
    asyncio.run({"meta": meta, "binance": binance, "trades": trades, "wallets": wallets}[a.cmd](a))
