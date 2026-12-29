"""控制面板：在浏览器里给机器人接上大模型大脑，用一句中文下任务，实时看它“眼睛”看到的画面和每一步动作。

    python -m phonehand.panel            # 然后打开 http://127.0.0.1:8765

* 大脑可以接 Claude（Anthropic 接口），也可以接 GPT / 通义千问 / Kimi 等任何 OpenAI 兼容接口，
  只要模型能看图（视觉模型）。
* API Key 只保存在这个进程的内存里，不写入任何文件，面板只监听本机 127.0.0.1。
* 默认驱动仿真里的机器人（sim/e2e.py 的 World：同样的眼睛、手和运动代码）；低成本版真机加 --lite 地址（docs/LITE.md）。
"""
from __future__ import annotations

import io
import json
import threading
import time
import traceback
from http.server import ThreadingHTTPServer
from typing import Optional

import numpy as np

from .localweb import LocalHandler, with_deadline
from .brain.agent import Agent, AnthropicMessages, LLMBrain, LLMConfig, OpenAICompatible

PRESETS = {   # 名称: (接口, 默认地址, 示例模型名 —— 模型名可以随意改成你账号里有的视觉模型)
    "Claude": ("anthropic", "https://api.anthropic.com", "claude-sonnet-5-5"),
    "GPT (OpenAI)": ("openai", "https://api.openai.com/v1", "gpt-4o"),
    "通义千问": ("openai", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-vl-max"),
    "Kimi": ("openai", "https://api.moonshot.cn/v1", "moonshot-v1-8k-vision-preview"),
    "其他 OpenAI 兼容": ("openai", "", ""),
}


class Robot:
    def __init__(self):
        self.lock = threading.Lock()
        self.world_lock = threading.Lock()
        self.world = None
        self.provider = None
        self.model = ""
        self.log = []
        self.busy = False
        self.stop = False
        self.eye: Optional[bytes] = None
        self.let_go = None                       # set by --lite: release the arm, whoever moves it
        self.stops = 0                           # how often stop was pressed
        self.make_world = None                   # set by --lite: the real low-cost robot instead of the simulator

    def say(self, s: str) -> None:
        self.log.append(time.strftime("%H:%M:%S ") + s)
        del self.log[:-300]

    def ensure_world(self):
        with self.world_lock:                    # the start-up thread and a first task must not build two
            if self.world is None and self.make_world is not None:
                n = self.stops                   # read first: a stop from here on is seen below
                if self.stop:                    # stopped while this task waited for the start-up thread
                    raise RuntimeError("连接前按了停止，手臂没有动")
                self.say("正在连接低成本版机器人……")
                w = self.make_world()
                if self.stops != n:
                    raise RuntimeError("连接时按了停止，手臂没有动")
                w.hands.park()
                self.world = w
                self.snap()
                self.say("机器人就绪。")
            elif self.world is None:
                from .sim.e2e import World
                self.say("正在启动机器人（仿真）……")
                self.world = World(seed=0)
                self.snap()
                self.say("机器人就绪：左手已拿起手机，眼睛已校准。")
        return self.world

    def start_task(self, text: str) -> None:
        text = (text or "").strip()[:500]
        if not text:
            raise ValueError("请输入任务")
        with self.lock:                          # check-and-set in one step: two clicks cannot start two tasks
            if self.provider is None:
                raise ValueError("请先连接大脑")
            if self.busy:
                raise ValueError("正在执行上一个任务")
            self.busy, self.stop = True, False
        threading.Thread(target=self.run_task, args=(text,), daemon=True).start()

    def request_stop(self) -> bool:
        with self.lock:
            self.stops += 1
            if self.busy:                        # stop only a running task; an idle stop must not cancel the next
                self.stop = True
            if self.let_go is not None:          # the real arm: also when another program moves it
                self.say("正在停止……紧急时请直接断电。")
                threading.Thread(target=self._let_go, daemon=True).start()
            return self.busy or self.let_go is not None

    def _let_go(self) -> None:
        try:
            self.let_go()
            self.say("手臂已松开，充电已关。")
        except Exception as e:                                   # noqa: BLE001 - shown in the panel
            self.say(f"⚠ 手臂可能还在动，请直接断电：{e}")

    def snap(self) -> None:
        img = self.world.see()
        if img is None:
            return
        from PIL import Image
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(img)).save(b, "PNG")
        self.eye = b.getvalue()

    def connect(self, d: dict) -> str:
        kind, base, model, key = (str(d.get(k) or "").strip() for k in ("kind", "base", "model", "key"))
        kind = kind or "openai"
        if kind not in ("openai", "anthropic"):
            raise ValueError("接口类型只能是 openai 或 anthropic")
        if not (base and model and key):
            raise ValueError("请填写接口地址、模型名和 API Key")
        if not base.startswith(("https://", "http://")):
            raise ValueError("接口地址要以 https:// 开头")
        cfg = LLMConfig(kind, model, key, base.rstrip("/"), timeout_s=20.0)   # a dead host fails in ~1 min, not 3
        prov = AnthropicMessages(cfg) if kind == "anthropic" else OpenAICompatible(cfg)
        reply = with_deadline(lambda: prov.complete("Reply with the single word OK.", [], "Say OK.",
                                                    np.full((64, 32, 3), 255, np.uint8)), 75.0, "连接测试")
        cfg.timeout_s = 60.0
        self.provider, self.model = prov, model
        self.say(f"大脑已连接：{model}（回复：{reply.strip()[:40]}）")
        return reply

    def run_task(self, text: str, max_steps: int = 30) -> None:
        try:
            w = self.ensure_world()
            if self.stop:
                self.say("已停止。")
                return
            getattr(w.hands, "resume", lambda: None)()           # a person pressed the button
            agent = Agent(w.hands, LLMBrain(self.provider), w.see, habit=getattr(w, "habit", None),
                          icon_reader=getattr(w, "icon_reader", True))
            self.say(f"任务：{text}")
            for _ in range(max_steps):
                if self.stop:
                    self.say("已停止。")
                    break
                a = agent.step(text)
                lg = agent.log[-1]
                where = f" ({a.x:.0f},{a.y:.0f})" if a.action in ("tap", "long_press", "swipe") else ""
                self.say(f"{'✓' if lg.ok else '✗'} {a.action}{where}  想法：{a.thought}"
                         + (f"  [{lg.note}]" if lg.note else ""))
                self.snap()
                if a.action in ("done", "fail"):
                    self.say("完成 ✅" if a.action == "done" else "放弃 ❌")
                    break
        except Exception as e:                                   # noqa: BLE001 - shown in the panel
            self.say(f"出错：{e}")
            traceback.print_exc()
        finally:
            self.busy, self.stop = False, False


R = Robot()

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>PhoneHand 控制面板</title>
<style>body{font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f3f4f6;color:#111}
header{background:#1f2937;color:#fff;padding:14px 22px;font-size:20px}main{display:flex;gap:18px;padding:18px}
section{background:#fff;border-radius:12px;padding:16px;box-shadow:0 1px 3px #0002}label{display:block;margin:8px 0 3px;font-size:14px;color:#444}
input,select,textarea{width:100%;box-sizing:border-box;padding:8px;border:1px solid #ccc;border-radius:8px;font-size:15px}
button{margin-top:10px;padding:9px 16px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-size:15px;cursor:pointer}
button.gray{background:#6b7280}#log{height:420px;overflow:auto;background:#111827;color:#d1fae5;font:13px monospace;padding:10px;border-radius:8px;white-space:pre-wrap}
img{max-height:560px;border-radius:10px;border:1px solid #ddd}.tip{font-size:12px;color:#666}</style>
<header>🤖 PhoneHand 控制面板 —— 给机器人接上大模型大脑</header><main>
<section style="width:330px"><h3>① 连接大脑</h3>
<label>选择大模型</label><select id="p"></select>
<label>接口地址</label><input id="base"><label>模型名（要能看图）</label><input id="model">
<label>API Key（只存在内存，不保存到文件）</label><input id="key" type="password">
<button onclick="conn()">连接并测试</button><div id="cs" class="tip"></div>
<h3>② 下任务</h3><textarea id="task" rows="3">打开计算器，算 12+7</textarea>
<button onclick="go()">开始</button> <button class="gray" onclick="post('/stop',{})">停止</button>
<p class="tip">例子：给 Bob 发消息 hi ／ 打开设置里的深色模式</p></section>
<section style="flex:1"><h3>机器人在做什么</h3><div id="log"></div></section>
<section><h3>👀 机器人眼睛看到的手机屏幕</h3><img id="eye" src="/eye.png"></section></main>
<script>const P=__PRESETS__;const s=document.getElementById('p');for(const k in P){s.add(new Option(k,k))}
s.onchange=()=>{const v=P[s.value];base.value=v[1];model.value=v[2]};s.onchange();
async function post(u,d){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});return r.json()}
async function conn(){cs.textContent='连接中…';const r=await post('/connect',{kind:P[s.value][0],base:base.value,model:model.value,key:key.value});if(r.ok)key.value='';cs.textContent=r.ok?'✅ 已连接（Key 已交给本机程序，输入框已清空）':'❌ '+r.error}
async function go(){const r=await post('/task',{text:task.value});if(!r.ok)alert(r.error)}
setInterval(async()=>{const r=await (await fetch('/state')).json();log.textContent=r.log.join('\\n');log.scrollTop=1e9;eye.src='/eye.png?'+r.n},1000)</script></html>"""


class H(LocalHandler):
    def get(self, path):
        if path == "/":
            self.send(200, PAGE.replace("__PRESETS__", json.dumps(PRESETS, ensure_ascii=False).replace("<", "\\u003c")).encode(),
                      "text/html; charset=utf-8")
        elif path.startswith("/eye.png"):
            if R.eye:
                self.send(200, R.eye, "image/png")
            else:
                self.send(404, b"")
        elif path == "/state":
            self.json({"log": R.log, "busy": R.busy, "model": R.model, "n": len(R.log)})
        else:
            self.send(404, b"")

    def post(self, path, d):
        if path == "/connect":
            self.json({"ok": True, "reply": R.connect(d)})
        elif path == "/task":
            R.start_task(str(d.get("text") or ""))
            self.json({"ok": True})
        elif path == "/stop":
            self.json({"ok": True, "stopping": R.request_stop()})
        else:
            self.send(404, b"")


def _start() -> None:
    try:
        R.ensure_world()
    except Exception as e:                                       # noqa: BLE001 - shown in the panel
        R.say(f"机器人没有就绪：{e}")


def main(port: int = 8765) -> None:
    threading.Thread(target=_start, daemon=True).start()
    print(f"打开 http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lite", metavar="地址", help="连接低成本版真机，例如 phonehand.local（口令放在环境变量 PHONEHAND_LITE_TOKEN）")
    args = ap.parse_args()
    if args.lite:
        from .lite.robot import LiteHands, Setup
        from .lite.run import device, world as _lite
        device(args.lite)                        # a missing token ends the program here, with a message
        R.let_go = lambda: LiteHands(device(args.lite), Setup()).stop()
        R.make_world = lambda: _lite(args.lite)
    main(args.port)
