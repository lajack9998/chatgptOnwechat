"""定价与费用的纯函数。"""
import os
import numpy as np
from scipy.special import ndtr

# 吃单费率系数（2026-11-20 23:59 UTC 起）：BTC 5m/15m 为 0.05，其他加密资产为 0.01；挂单为 0
FEE = float(os.environ.get("PM_FEE", 0.05))
TWAP_W = 60      # 结算 TWAP 窗口（秒）
TWAP_LAG = 4     # Chainlink TWAP 相对币安成交的滞后（秒），由历史起始价拟合得到


def fee(p, rate=FEE):
    return rate * p * (1 - p)


def twap_moments(s_left, acc_sum, spot, var1):
    """给定现价，求结算 TWAP 的条件均值和方差（布朗运动近似）。

    s_left:  距离 TWAP 窗口结束的秒数
    acc_sum: 窗口内已实现价格之和（窗口未开始则为 0）
    var1:    每秒对数收益方差
    返回 (均值价格, 对数方差)
    """
    s_left = np.maximum(np.asarray(s_left, float), 0.0)
    r = np.minimum(s_left, TWAP_W)           # 窗口内尚未实现的秒数
    mean = (acc_sum + r * spot) / TWAP_W
    d = np.maximum(s_left - TWAP_W, 0.0)     # 窗口开始前的等待时间
    var = var1 * ((r / TWAP_W) ** 2 * d + r ** 3 / (3 * TWAP_W ** 2))
    return mean, var


def prob_up(z, scale=1.0):
    return ndtr(np.asarray(z) * scale)


def kelly(p, cost, k=0.25):
    """cost 为含费成本；返回分数凯利仓位（占资金比例）。"""
    return np.where(p > cost, k * (p - cost) / (1 - cost), 0.0)


def log_growth(f, win, cost):
    """每笔下注后的实际对数增长。"""
    return np.log1p(np.where(win, f * (1 - cost) / cost, -f))
