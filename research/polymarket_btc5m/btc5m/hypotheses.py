"""预先登记的 100 个假设（8 族）。看结果后不得增删改；要改就算新假设，并计入多重检验总数。

每个假设是 f(D) -> (side, kind, limit)：
  side:  +1 买 Up, -1 买 Down, 0 不动
  kind:  'take' 吃单（limit 为该方向最高可接受买价）；'make15'/'make30' 挂单（limit 为挂单价，挂 15/30 秒后撤）
D 是特征字典，p 为已校准的 Up 概率。
"""
import numpy as np
from .pricing import fee

WIN = {"早10-90": (10, 90), "中95-180": (95, 180), "晚185-235": (185, 235), "末240-290": (240, 290)}
CHASE = 0.02     # 非定价类策略允许的追价


def tw(D, w):
    a, b = WIN[w] if isinstance(w, str) else w
    return (D["s"] >= a) & (D["s"] <= b)


def cost_side(D, side):
    """买入 side 方向的当前观测吃单价。"""
    return np.where(side > 0, D["ask"], 1 - D["bid"])


def p_side(D, side):
    return np.where(side > 0, D["p"], 1 - D["p"])


def edge(D, side):
    c = cost_side(D, side)
    return p_side(D, side) - c - fee(c)


def best_side(D):
    eu, ed = edge(D, np.ones_like(D["p"])), edge(D, -np.ones_like(D["p"]))
    return np.where(np.nan_to_num(eu, nan=-9) >= np.nan_to_num(ed, nan=-9), 1, -1)


def value_limit(D, side, th):
    """使 含费优势 >= th 的最高买价（解 c + r c(1-c) = p - th）。"""
    from .pricing import FEE as r
    y = np.clip(p_side(D, side) - th, 0, 1)
    return ((1 + r) - np.sqrt((1 + r) ** 2 - 4 * r * y)) / (2 * r)


def value(th, w, extra=None):
    def f(D):
        sd = best_side(D)
        ok = (edge(D, sd) >= th) & tw(D, w)
        if extra is not None:
            ok &= extra(D, sd)
        return np.where(ok, sd, 0), "take", value_limit(D, sd, th)
    return f


def directional(sig, w):
    """sig(D) -> 方向；按观测价吃单，最多追 2 分。"""
    def f(D):
        sd = np.where(tw(D, w), sig(D), 0)
        c = cost_side(D, sd)
        ok = (c > 0.03) & (c < 0.97)
        return np.where(ok, sd, 0), "take", c + CHASE
    return f


def maker(th, h, w):
    """在当前买一价挂单；仅当公允概率比挂单价高出 th。挂单免费，返佣按 0 计。"""
    def f(D):
        bu, bd = D["bid"], 1 - D["ask"]
        eu, ed = D["p"] - bu, (1 - D["p"]) - bd
        sd = np.where(np.nan_to_num(eu, nan=-9) >= np.nan_to_num(ed, nan=-9), 1, -1)
        px, e = np.where(sd > 0, bu, bd), np.where(sd > 0, eu, ed)
        ok = (e >= th) & tw(D, w) & (D["s"] % h == 10 % h) & (px > 0.03) & (px < 0.97)
        return np.where(ok, sd, 0), f"make{h}", px
    return f


def arb15(th):
    """同一结算价、两个起始价：低起始价的 Up + 高起始价的 Down 至少兑付 1。"""
    def f(D):
        return np.where(np.isfinite(D["k15"]) & (D["ask15"] > 0), 1, 0), "arb", np.full_like(D["p"], 1 - th)
    return f


def rel15(th, w):
    """用 15m 盘口隐含的 z 反推 5m 公允价，与 5m 市价比较。"""
    from scipy.special import ndtri
    def f(D):
        mid = np.clip((D["ask15"] + D["bid15"]) / 2, 0.01, 0.99)
        q = np.clip(D["pfun"](D["z"] - D["z15"], ndtri(mid)), 0.005, 0.995)
        E = dict(D, p=q)
        sd = best_side(E)
        ok = (edge(E, sd) >= th) & tw(D, w) & (mid > .03) & (mid < .97)
        return np.where(ok, sd, 0), "take", value_limit(E, sd, th)
    return f


def hour(D): return (D["t0"] % 86400) / 3600.0
def weekday(D): return (D["t0"] // 86400 + 3) % 7          # 0 = 周一
def et(D): return (hour(D) - np.where(D["t0"] < 1793512800, 4, 5)) % 24   # 2026-11-01 06:00 UTC 美国夏令时结束


SESS = {"亚洲0-7UTC": lambda D: hour(D) < 7, "欧洲7-13UTC": lambda D: (hour(D) >= 7) & (hour(D) < 13),
        "美国13-21UTC": lambda D: (hour(D) >= 13) & (hour(D) < 21), "周末": lambda D: weekday(D) >= 5}


def registry():
    H = []
    add = lambda fam, name, f: H.append((fam, name, f))
    for w in WIN:                                                             # 16
        for th in (.02, .04, .06, .08):
            add("1公允定价", f"优势≥{th:.0%} {w}", value(th, w))
    for k in (5, 10, 20):                                                     # 12
        for th in (2, 3):
            for w in ((10, 180), (185, 290)):
                add("2领先滞后", f"{k}秒动量>{th}σ s{w[0]}-{w[1]}",
                    directional(lambda D, k=k, th=th: np.where(np.abs(D[f"mv{k}"]) > th, np.sign(D[f"mv{k}"]), 0), w))
    for k in (10, 30, 60):                                                    # 12
        for th in (.5, .8):
            for d, nm in ((1, "跟随"), (-1, "反向")):
                add("3成交流失衡", f"{k}秒失衡>{th} {nm}",
                    directional(lambda D, k=k, th=th, d=d: np.where(np.abs(D[f"pimb{k}"]) > th, d * np.sign(D[f"pimb{k}"]), 0), (10, 290)))
    regs = {"低波": lambda D: D["vr"] < .7, "常态": lambda D: (D["vr"] >= .7) & (D["vr"] <= 1.3), "高波": lambda D: D["vr"] > 1.3}
    for r, g in regs.items():                                                 # 12
        for nm, fav in (("热门侧", True), ("冷门侧", False)):
            for w in ((10, 180), (185, 290)):
                add("4波动状态", f"{r} {nm} s{w[0]}-{w[1]}", value(.04, w,
                    lambda D, sd, g=g, fav=fav: g(D) & ((cost_side(D, sd) >= .5) == fav)))
    for th in (0, .02, .04, .06):                                             # 16
        for h in (15, 30):
            for w in ((10, 180), (185, 290)):
                add("5挂单做市", f"优势≥{th:.0%} 挂{h}秒 s{w[0]}-{w[1]}", maker(th, h, w))
    for th in (0, .01, .02):                                                  # 8
        add("6跨周期一致", f"5m/15m锁定套利≥{th:.0%}", arb15(th))
    for th in (.03, .06):
        for w in ((10, 180), (185, 290)):
            add("6跨周期一致", f"15m隐含价差≥{th:.0%} s{w[0]}-{w[1]}", rel15(th, w))
    add("6跨周期一致", "跟随15m领先方向", directional(
        lambda D: np.where(D["bid15"] > .8, 1, np.where(D["ask15"] < .2, -1, 0)), (10, 60)))
    for n in (2, 3, 4, 5):                                                    # 14
        for d, nm in ((-1, "反转"), (1, "延续")):
            add("7行为偏差", f"连{n}同向后押{nm}",
                directional(lambda D, n=n, d=d: np.where(np.abs(D["streak"]) >= n, d * np.sign(D["streak"]), 0), (10, 30)))
    for lo, hi in ((.80, .90), (.90, .95), (.95, .99), (.01, .05), (.05, .10), (.10, .20)):
        def lott(D, lo=lo, hi=hi):
            u, d = cost_side(D, np.ones_like(D["p"])), cost_side(D, -np.ones_like(D["p"]))
            sd = np.where((u >= lo) & (u < hi), 1, np.where((d >= lo) & (d < hi), -1, 0))
            c = cost_side(D, sd)
            return np.where(tw(D, (180, 270)), sd, 0), "take", np.minimum(c + CHASE, .995)
        add("7行为偏差", f"买价位{lo:.0%}-{hi:.0%} s180-270", lott)
    for nm, g in SESS.items():                                                # 10
        add("8时段事件", f"{nm} 优势≥4%", value(.04, (10, 290), lambda D, sd, g=g: g(D)))
    add("8时段事件", "美股开盘9:30-10:30ET 优势≥4%", value(.04, (10, 290),
        lambda D, sd: (et(D) >= 9.5) & (et(D) < 10.5) & (weekday(D) < 5)))
    add("8时段事件", "数据公布8:30-8:45ET 优势≥4%", value(.04, (10, 290),
        lambda D, sd: (et(D) >= 8.49) & (et(D) < 8.74) & (weekday(D) < 5)))
    for nm, g in SESS.items():
        add("8时段事件", f"{nm} 开盘押Up", directional(lambda D, g=g: np.where(g(D), 1, 0), (10, 30)))
    assert len(H) == 100, len(H)
    return H
