"""控制面板：在浏览器里给机器人接上大模型大脑，用一句中文下任务，实时看它“眼睛”看到的画面和每一步动作。

    python -m phonehand.panel            # 然后打开 http://127.0.0.1:8765

* 大脑可以接 Claude（Anthropic 接口），也可以接 GPT / DeepSeek / 通义千问 / Kimi 等任何 OpenAI 兼容接口，
  只要模型能看图（视觉模型）。
* API Key 只保存在这个进程的内存里，不写入任何文件，面板只监听本机 127.0.0.1。
* 现在驱动的是仿真里的机器人（sim/e2e.py 的 World：同样的眼睛、手和运动代码）；接上实物后换成真机即可。
"""
from __future__ import annotations

import io
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import numpy as np

from .brain.agent import Agent, AnthropicMessages, LLMBrain, LLMConfig, OpenAICompatible

PRESETS = {   # 名称: (接口, 默认地址, 示例模型名 —— 模型名可以随意改成你账号里有的视觉模型)
    "Claude": ("anthropic", "https://api.anthropic.com", "claude-sonnet-5-5"),
    "GPT (OpenAI)": ("openai", "https://api.openai.com/v1", "gpt-4o"),
    "DeepSeek": ("openai", "https://api.deepseek.com/v1", "deepseek-chat"),
    "通义千问": ("openai", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-vl-max"),
    "Kimi": ("openai", "https://api.moonshot.cn/v1", "moonshot-v1-8k-vision-preview"),
    "其他 OpenAI 兼容": ("openai", "", ""),
}


class Robot:
    def __init__(self):
        self.lock = threading.Lock()
        self.world = None
        self.provider = None
        self.model = ""
        self.log = []
        self.busy = False
        self.stop = False
        self.eye: Optional[bytes] = None

    def say(self, s: str) -> None:
        self.log.append(time.strftime("%H:%M:%S ") + s)
        del self.log[:-300]

    def ensure_world(self):
        if self.world is None:
            from .sim.e2e import World
            self.say("正在启动机器人（仿真）……")
            self.world = World(seed=0)
            self.snap()
            self.say("机器人就绪：左手已拿起手机，眼睛已校准。")
        return self.world

    def snap(self) -> None:
        img = self.world.see()
        if img is None:
            return
        from PIL import Image
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(img)).save(b, "PNG")
        self.eye = b.getvalue()

    def connect(self, d: dict) -> str:
        kind, base, model, key = d.get("kind", "openai"), d.get("base", "").strip(), d.get("model", "").strip(), \
            d.get("key", "").strip()
        if not (base and model and key):
            raise ValueError("请填写接口地址、模型名和 API Key")
        cfg = LLMConfig(kind, model, key, base.rstrip("/"))
        prov = AnthropicMessages(cfg) if kind == "anthropic" else OpenAICompatible(cfg)
        reply = prov.complete("Reply with the single word OK.", [], "Say OK.", np.full((64, 32, 3), 255, np.uint8))
        self.provider, self.model = prov, model
        self.say(f"大脑已连接：{model}（回复：{reply.strip()[:40]}）")
        return reply

    def run_task(self, text: str, max_steps: int = 30) -> None:
        try:
            w = self.ensure_world()
            agent = Agent(w.hands, LLMBrain(self.provider), w.see)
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
async function post(u,d){const r=await fetch(u,{method:'POST',body:JSON.stringify(d)});return r.json()}
async function conn(){cs.textContent='连接中…';const r=await post('/connect',{kind:P[s.value][0],base:base.value,model:model.value,key:key.value});cs.textContent=r.ok?'✅ 已连接':'❌ '+r.error}
async function go(){const r=await post('/task',{text:task.value});if(!r.ok)alert(r.error)}
setInterval(async()=>{const r=await (await fetch('/state')).json();log.textContent=r.log.join('\\n');log.scrollTop=1e9;eye.src='/eye.png?'+r.n},1000)</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, d, code=200):
        self._send(code, json.dumps(d, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.replace("__PRESETS__", json.dumps(PRESETS, ensure_ascii=False)).encode(), "text/html; charset=utf-8")
        elif self.path.startswith("/eye.png"):
            if R.eye:
                self._send(200, R.eye, "image/png")
            else:
                self._send(404, b"")
        elif self.path == "/state":
            self._json({"log": R.log, "busy": R.busy, "model": R.model, "n": len(R.log)})
        else:
            self._send(404, b"")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/connect":
                self._json({"ok": True, "reply": R.connect(d)})
            elif self.path == "/task":
                if R.provider is None:
                    raise ValueError("请先连接大脑")
                if R.busy:
                    raise ValueError("正在执行上一个任务")
                R.busy = True
                threading.Thread(target=R.run_task, args=(d.get("text", ""),), daemon=True).start()
                self._json({"ok": True})
            elif self.path == "/stop":
                R.stop = True
                self._json({"ok": True})
            else:
                self._send(404, b"")
        except Exception as e:                                   # noqa: BLE001 - reported to the page
            self._json({"ok": False, "error": str(e)})


def main(port: int = 8765) -> None:
    threading.Thread(target=R.ensure_world, daemon=True).start()
    print(f"打开 http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    main(ap.parse_args().port)
