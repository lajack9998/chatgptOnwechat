"""低成本版真机的命令行（装配和使用步骤见 docs/LITE.md）。

    export PHONEHAND_LITE_TOKEN=固件里写的那串口令
    python -m phonehand.lite.run status                          # 控制板、舵机、相机、温度是否正常
    python -m phonehand.lite.run servo-id --set 2                # 只接一个舵机时给它编号：肩 1，肘 2
    python -m phonehand.lite.run center                          # 松开手臂，等你摆成中间姿势后记为零位
    python -m phonehand.lite.run pen --up 1900 --down 1100       # 调抬笔舵机的两个位置
    python -m phonehand.lite.run setup                           # 自动标定相机和手臂（不放手机）
    python -m phonehand.lite.run phone --name 我的手机 --thickness 9.5   # 换手机：屏幕上先打开设置页
    python -m phonehand.lite.run do "打开计算器，算 12+7"
    python -m phonehand.lite.run charge on | off
    python -m phonehand.lite.run watch                           # 没任务时每隔几分钟看一眼电量，按习惯随机充电
    python -m phonehand.lite.run shot 图.png                     # 存一张拉正的屏幕截图
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

from .robot import WHY, Device, DeviceError, LiteHands, LiteWorld, Setup, Stopped, add_phone, calibrate_arm


def device(host: str) -> Device:
    token = os.environ.get("PHONEHAND_LITE_TOKEN", "")
    if not token:
        raise SystemExit("先设置环境变量 PHONEHAND_LITE_TOKEN（和固件 secrets.h 里的 TOKEN 一样）")
    return Device(host, token)


def world(host: str) -> LiteWorld:
    from ..brain.habits import ChargingHabit
    try:
        s = Setup.load()
    except FileNotFoundError:
        raise RuntimeError("还没有标定：先运行 python -m phonehand.lite.run setup") from None
    if s.phone is None:
        raise RuntimeError("还没有录入手机：先运行 python -m phonehand.lite.run phone --name … --thickness …")
    w = LiteWorld(device(host), s, ChargingHabit(seed=random.SystemRandom().randrange(1 << 30)))
    w.hands.resume()                                         # a person started this command
    return w


def watch(w: LiteWorld, minutes=(5.0, 15.0)) -> None:
    from ..brain.agent import LLMBrain, make_provider
    prov = make_provider()
    while True:
        lt = time.localtime()
        hour = lt.tm_hour + lt.tm_min / 60
        day = lt.tm_yday - (hour < 5)                        # half past midnight still belongs to yesterday's night
        late = hour + 24 * (hour < 5)
        bed, _ = w.habit.night(day)
        try:
            print(time.strftime("%H:%M"), w.charge_by_habit(LLMBrain(prov), hour=hour, day=day, bedtime=late >= bed), flush=True)
        except Stopped:
            raise
        except (DeviceError, RuntimeError) as e:
            print(time.strftime("%H:%M"), "出错，稍后再试：", e, flush=True)
        end = time.time() + 60 * random.uniform(*minutes)
        time.sleep(max(0.0, end - time.time()))              # a charge that is not renewed ends after 30 min


def _minutes(s: str) -> int:
    if not (s.isdecimal() and 1 <= int(s) <= 360):
        raise argparse.ArgumentTypeError("分钟数要在 1–360 之间")
    return int(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("PHONEHAND_LITE_HOST", "phonehand.local"))
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("status", "center", "setup", "watch", "stop"):
        sp.add_parser(c)
    p = sp.add_parser("servo-id")
    p.add_argument("--set", type=int, choices=(1, 2), required=True)
    p = sp.add_parser("pen")
    p.add_argument("--up", type=int, required=True)
    p.add_argument("--down", type=int, required=True)
    p = sp.add_parser("phone")
    p.add_argument("--name", required=True)
    p.add_argument("--thickness", type=float, required=True, help="带壳厚度（mm，不算镜头凸起），用卡尺量")
    p.add_argument("--nav", choices=("gesture", "buttons"), default="gesture",
                   help="回主屏幕的方式：gesture 上滑手势；buttons 底部有三个按键的安卓手机")
    p.add_argument("--corners", help="自动找屏幕失败时手动给四角：x,y 左上 右上 右下 左下，共 8 个数（mm，底板坐标）")
    p = sp.add_parser("do")
    p.add_argument("task")
    p.add_argument("--pause-charge", action="store_true", help="触摸时暂停无线充电（充电干扰触摸屏时用）")
    p = sp.add_parser("charge")
    p.add_argument("state", choices=("on", "off"))
    p.add_argument("--minutes", type=_minutes, default=60, metavar="1-360", help="到时间自动停止")
    p = sp.add_parser("shot")
    p.add_argument("path")
    a = ap.parse_args()
    dev = device(a.host)
    try:
        if a.cmd == "status":
            print(json.dumps(dev.get("/status"), indent=1, ensure_ascii=False))
        elif a.cmd == "stop":
            LiteHands(dev, Setup()).stop()
            print("手臂已松开，正在跑的任务会停下。再运行任何一条动作命令，手臂就会重新动起来")
        elif a.cmd == "servo-id":
            st = 1 if a.set == 2 else 2
            try:
                r = dev.post("/servo_id", {"from": st, "to": a.set})
            except DeviceError:
                r = dev.post("/servo_id", {"from": a.set, "to": a.set})        # it already has this number
            print("好了" if r["ok"] else "没有应答：检查接线和供电")
        elif a.cmd == "center":
            LiteHands(dev, Setup()).stop()                   # the servos let go
            input("手臂已松开。用手摆成中间姿势，扶稳，按回车…")
            dev.post("/config", {"centre_servos": True})
            print("已记为中间位置")
        elif a.cmd == "pen":
            dev.post("/config", {"pen_up_us": a.up, "pen_down_us": a.down})
        elif a.cmd == "setup":
            calibrate_arm(dev).save()
            print("标定完成。放上手机，再运行 phone 命令")
        elif a.cmd == "phone":
            s = Setup.load()
            c = [float(v) for v in a.corners.replace("，", ",").split(",")] if a.corners else None
            if c is not None and len(c) != 8:
                raise SystemExit("--corners 要 8 个数")
            add_phone(dev, s, a.name, a.thickness, None if c is None else [c[i:i + 2] for i in range(0, 8, 2)], nav=a.nav)
            s.save()
            print("手机录入完成")
        elif a.cmd == "charge":
            r = dev.post("/charge", {"on": a.state == "on", "minutes": a.minutes})
            print({"charging": f"充电中，{a.minutes} 分钟后自动停止", "off": "已关闭"}.get(r["charge_state"]) or WHY.get(r["charge_state"], r["charge_state"]))
        elif a.cmd == "shot":
            from PIL import Image
            w = world(a.host)
            w.hands.park()
            img = w.see()
            if img is None:
                raise SystemExit("相机没有给出图片")
            Image.fromarray(img).save(a.path)
        elif a.cmd == "do":
            from ..brain.agent import Agent, LLMBrain, make_provider
            w = world(a.host)
            w.hands.pause_charge = a.pause_charge
            ag = Agent(w.hands, LLMBrain(make_provider()), w.see, habit=w.habit, icon_reader=False)
            ok = ag.run(a.task)
            for s in ag.log:
                print("✓" if s.ok else "✗", s.action.action, s.action.thought, s.note)
            sys.exit(0 if ok else 1)
        elif a.cmd == "watch":
            watch(world(a.host))
    except (DeviceError, RuntimeError, FileNotFoundError) as e:
        raise SystemExit(f"失败：{e}")


if __name__ == "__main__":
    main()
