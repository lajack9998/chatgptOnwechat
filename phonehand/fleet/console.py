"""总控台网页：管理多台工位，下发同一个岗位流程，实时看每台的进度、屏幕和结果，查看共享经验库。

    python -m phonehand.fleet                 # 打开 http://127.0.0.1:8766
    python -m phonehand.fleet --run 01_calculator --stations 8     # 不开网页，直接跑一轮并写报告

工位并行数默认等于 CPU 核数（仿真工位很吃 CPU）；台数可以是几十上百，排队依次执行。
报告写到 out/fleet/run_<时间>/report.json。API Key 只在内存里。
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import Manager, Pool
from typing import Dict, List, Optional

from .memory import OUT, Experience
from .station import run_station
from .workflow import HERE, Workflow, library

PRESETS = {
    "仿真演示大脑（不用大模型）": ("demo", "", ""),
    "Claude": ("anthropic", "https://api.anthropic.com", "claude-sonnet-5-5"),
    "GPT (OpenAI)": ("openai", "https://api.openai.com/v1", "gpt-4o"),
    "DeepSeek": ("openai", "https://api.deepseek.com/v1", "deepseek-chat"),
    "通义千问": ("openai", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-vl-max"),
    "Kimi": ("openai", "https://api.moonshot.cn/v1", "moonshot-v1-8k-vision-preview"),
    "其他 OpenAI 兼容": ("openai", "", ""),
}


class Fleet:
    def __init__(self):
        self.st: Dict[str, dict] = {}
        self.log: List[str] = []
        self.running = False
        self.brain: Optional[dict] = None
        self.brain_name = "仿真演示大脑（不用大模型）"
        self.summary: dict = {}

    def say(self, s):
        self.log.append(time.strftime("%H:%M:%S ") + s)
        del self.log[:-200]

    def start(self, wf: Workflow, n: int, workers: int = 0) -> str:
        if self.running:
            raise RuntimeError("上一轮还没结束")
        n = max(1, min(int(n), 500))
        self.running = True
        self.st = {f"工位{i + 1:03d}": {"status": "排队", "step": "", "msg": "", "img": "", "i": 0, "n": len(wf.steps)}
                   for i in range(n)}
        threading.Thread(target=self._run, args=(wf, n, workers), daemon=True).start()
        return f"已下发「{wf.name}」到 {n} 个工位"

    def _run(self, wf: Workflow, n: int, workers: int):
        t0 = time.time()
        run_dir = os.path.join(OUT, time.strftime("run_%Y%m%d_%H%M%S"))
        os.makedirs(run_dir, exist_ok=True)
        self.say(f"开始：「{wf.name}」× {n} 个工位，大脑：{self.brain_name}")
        mgr = Manager()
        q = mgr.Queue()
        jobs = [dict(station=sid, seed=i, workflow=wf.to_dict(), brain=self.brain, q=q)
                for i, sid in enumerate(self.st)]
        stop = threading.Event()

        def drain():
            while not stop.is_set() or not q.empty():
                try:
                    e = q.get(timeout=0.3)
                except Exception:                     # noqa: BLE001 - queue.Empty
                    continue
                s = self.st.get(e["sid"])
                if s is None:
                    continue
                if e["type"] == "start":
                    s["status"] = "进行中"
                elif e["type"] == "step":
                    s["i"], s["step"] = e["i"] + 1, e["msg"]
                elif e["type"] == "end":
                    s["status"] = "完成" if e["ok"] else "失败"
                    self.say(f"{e['sid']}：{e['msg']}")
                if e.get("img"):
                    s["img"] = e["img"]
                if e.get("msg"):
                    s["msg"] = e["msg"]
        th = threading.Thread(target=drain, daemon=True)
        th.start()
        results = []
        try:
            with Pool(workers or os.cpu_count() or 2, maxtasksperchild=1) as pool:
                for r in pool.imap_unordered(run_station, jobs):
                    results.append(r)
        finally:
            stop.set()
            th.join(5)
            ok = sum(r["ok"] for r in results)
            self.summary = {"workflow": wf.name, "stations": n, "ok": ok, "failed": n - ok,
                            "minutes": round((time.time() - t0) / 60, 1), "brain": self.brain_name,
                            "report": os.path.relpath(os.path.join(run_dir, "report.json"), os.path.dirname(OUT))}
            with open(os.path.join(run_dir, "report.json"), "w", encoding="utf-8") as f:
                json.dump({"summary": self.summary, "workflow": wf.to_dict(),
                           "stations": sorted(results, key=lambda r: r["station"])}, f, ensure_ascii=False, indent=1)
            self.say(f"本轮结束：{ok}/{n} 个工位完成，用时 {self.summary['minutes']} 分钟；报告 {self.summary['report']}")
            self.running = False


F = Fleet()

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>PhoneHand 多工位总控台</title>
<style>body{font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#eef0f3;color:#111}
header{background:#111827;color:#fff;padding:12px 20px;font-size:19px}main{display:flex;gap:14px;padding:14px}
.side{width:330px;flex:none}.card{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 3px #0002;margin-bottom:12px}
label{display:block;font-size:13px;color:#555;margin:7px 0 3px}input,select,textarea{width:100%;box-sizing:border-box;padding:7px;border:1px solid #ccc;border-radius:7px;font-size:14px}
button{margin-top:9px;padding:8px 14px;border:0;border-radius:7px;background:#2563eb;color:#fff;font-size:14px;cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}
.st{background:#fff;border-radius:9px;padding:8px;font-size:12px;box-shadow:0 1px 2px #0002}.st img{width:100%;border-radius:6px;background:#ddd;min-height:60px}
.b{display:inline-block;padding:1px 7px;border-radius:9px;color:#fff;font-size:11px}.排队{background:#9ca3af}.进行中{background:#2563eb}.完成{background:#16a34a}.失败{background:#dc2626}
.bar{height:5px;background:#e5e7eb;border-radius:3px;margin:4px 0}.bar i{display:block;height:5px;background:#2563eb;border-radius:3px}
#log{font:12px monospace;white-space:pre-wrap;max-height:180px;overflow:auto;background:#111827;color:#d1fae5;padding:8px;border-radius:7px}
#exp{font-size:12px;max-height:260px;overflow:auto}.sum{font-size:15px}</style>
<header>🤖 PhoneHand 多工位总控台 —— 同一个岗位流程，下发到所有工位</header><main>
<div class="side"><div class="card"><b>① 大脑</b><label>大模型</label><select id="p"></select>
<label>接口地址</label><input id="base"><label>模型名（要能看图）</label><input id="model">
<label>API Key（只存在内存）</label><input id="key" type="password"><button onclick="conn()">设为大脑</button><div id="cs" style="font-size:12px"></div></div>
<div class="card"><b>② 岗位流程</b><label>选择已有流程</label><select id="wf"></select>
<label>或者自己写（每行一步）</label><textarea id="wft" rows="4" placeholder="打开计算器&#10;按 C 清零&#10;依次按 1、2、+、7、="></textarea>
<label>工位数量</label><input id="n" type="number" value="8" min="1" max="500">
<button onclick="go()">下发到所有工位</button></div>
<div class="card"><b>经验库</b>（所有工位共享，越用越熟）<div id="exp"></div></div></div>
<div style="flex:1"><div class="card sum" id="sum">还没有开始</div><div id="grid"></div><div class="card" style="margin-top:12px"><div id="log"></div></div></div></main>
<script>const P=__PRESETS__;const W=__WORKFLOWS__;
for(const k in P)p.add(new Option(k,k));p.onchange=()=>{const v=P[p.value];base.value=v[1];model.value=v[2]};p.onchange();
W.forEach((w,i)=>wf.add(new Option(w.name+'（'+w.steps.length+' 步）',i)));
async function post(u,d){return (await fetch(u,{method:'POST',body:JSON.stringify(d)})).json()}
async function conn(){const r=await post('/brain',{name:p.value,kind:P[p.value][0],base:base.value,model:model.value,key:key.value});cs.textContent=r.ok?'✅ '+r.msg:'❌ '+r.error}
async function go(){const r=await post('/run',{wf:+wf.value,text:wft.value,n:+n.value});if(!r.ok)alert(r.error)}
async function tick(){const r=await (await fetch('/state')).json();
 const s=r.st, ks=Object.keys(s);let c={排队:0,进行中:0,完成:0,失败:0};ks.forEach(k=>c[s[k].status]++);
 sum.innerHTML=`大脑：${r.brain}　工位 ${ks.length}　<span class="b 进行中">进行中 ${c.进行中}</span> <span class="b 完成">完成 ${c.完成}</span> <span class="b 失败">失败 ${c.失败}</span> <span class="b 排队">排队 ${c.排队}</span>`+(r.summary.report?`　报告：${r.summary.report}`:'');
 grid.innerHTML=ks.map(k=>{const x=s[k];return `<div class="st"><b>${k}</b> <span class="b ${x.status}">${x.status}</span><div class="bar"><i style="width:${100*x.i/x.n}%"></i></div>${x.img?'<img src="data:image/png;base64,'+x.img+'">':''}<div>第 ${x.i}/${x.n} 步：${x.step}</div><div style="color:#555">${x.msg}</div></div>`}).join('');
 log.textContent=r.log.join('\\n');log.scrollTop=1e9;
 exp.innerHTML=Object.entries(r.exp).map(([k,e])=>`<p><b>${k}</b><br>成功 ${e.ok}/${e.runs}　${e.good.length?'做法：'+e.good.join(' → '):''}${e.tips.length?'<br>注意：'+e.tips.join('；'):''}</p>`).join('')||'（还没有经验）'}
setInterval(tick,1500);tick()</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, d):
        self._send(200, json.dumps(d, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/":
            page = PAGE.replace("__PRESETS__", json.dumps(PRESETS, ensure_ascii=False)) \
                       .replace("__WORKFLOWS__", json.dumps([w.to_dict() for w in library()], ensure_ascii=False))
            self._send(200, page.encode(), "text/html; charset=utf-8")
        elif self.path == "/state":
            self._json({"st": F.st, "log": F.log, "brain": F.brain_name, "summary": F.summary, "exp": Experience().all()})
        else:
            self._send(404, b"")

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if self.path == "/brain":
                if d["kind"] == "demo":
                    F.brain, F.brain_name = None, d["name"]
                    return self._json({"ok": True, "msg": "用仿真演示大脑（按流程里的 sim_plan 点界面，不调用大模型）"})
                if not (d["base"] and d["model"] and d["key"]):
                    raise ValueError("请填写接口地址、模型名和 API Key")
                from .station import make_brain                    # noqa: F401 - same config path the stations use
                from ..brain.agent import AnthropicMessages, LLMConfig, OpenAICompatible
                import numpy as np
                c = LLMConfig(d["kind"], d["model"], d["key"], d["base"].rstrip("/"))
                prov = AnthropicMessages(c) if c.provider == "anthropic" else OpenAICompatible(c)
                reply = prov.complete("Reply with the single word OK.", [], "Say OK.", np.full((64, 32, 3), 255, np.uint8))
                F.brain = {k: d[k] for k in ("kind", "model", "key", "base")}
                F.brain_name = f"{d['name']} / {d['model']}"
                self._json({"ok": True, "msg": f"已连接（回复：{reply.strip()[:30]}）"})
            elif self.path == "/run":
                if d.get("text", "").strip():
                    wf = Workflow.from_text("自定义流程", d["text"])
                    if F.brain is None:
                        raise ValueError("自定义流程需要大模型大脑（演示大脑只会按内置流程的 sim_plan 点）")
                else:
                    wf = library()[int(d.get("wf", 0))]
                self._json({"ok": True, "msg": F.start(wf, d.get("n", 8))})
            else:
                self._send(404, b"")
        except Exception as e:                                # noqa: BLE001 - shown on the page
            self._json({"ok": False, "error": str(e)})


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--run", help="不开网页：跑 fleet/workflows/<名字>.json 一轮")
    ap.add_argument("--stations", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    if a.run:
        wf = Workflow.load(os.path.join(HERE, a.run if a.run.endswith(".json") else a.run + ".json"))
        F.start(wf, a.stations, a.workers)
        while F.running:
            time.sleep(2)
        print("\n".join(F.log))
        return
    print(f"打开 http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
