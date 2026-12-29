"""总控台网页：管理多台工位，下发同一个岗位流程，实时看每台的进度、屏幕和结果，查看共享经验库。

    python -m phonehand.fleet                 # 打开 http://127.0.0.1:8766
    python -m phonehand.fleet --run 01_calculator --stations 8     # 不开网页，直接跑一轮并写报告

台数可以填几十上百，按并行数排队执行。仿真工位很吃 CPU：在一台 4 核电脑上，一个工位跑一个 3 步流程约要
6–14 分钟（每核），所以仿真里“上百台”要几个小时；真机工位各自有自己的机器人，并行数受电脑和网络限制。
报告写到 out/fleet/run_<时间>/report.json。API Key 只在内存里。网页只接受本机这个页面自己的请求
（见 phonehand/localweb.py），页面上显示的所有文字都按纯文本显示。
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from multiprocessing import Manager, Pool
from typing import Dict, List, Optional

from ..localweb import LocalHandler
from ..localweb import with_deadline
from .memory import OUT, Experience, library_path
from .station import run_station
from .workflow import HERE, Workflow, library

PRESETS = {
    "仿真演示大脑（不用大模型）": ("demo", "", ""),
    "Claude": ("anthropic", "https://api.anthropic.com", "claude-sonnet-5-5"),
    "GPT (OpenAI)": ("openai", "https://api.openai.com/v1", "gpt-4o"),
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
        self.brain_preset = "仿真演示大脑（不用大模型）"
        self.run_brain = ""
        self.summary: dict = {}
        self.lock = threading.Lock()
        self.echo = False                       # headless: print progress as it happens

    def say(self, s):
        line = time.strftime("%H:%M:%S ") + s
        self.log.append(line)
        del self.log[:-200]
        if self.echo:
            print(line, flush=True)

    def start(self, wf: Workflow, n: int, workers: int = 0, background: bool = True) -> str:
        n = max(1, min(int(n), 500))
        with self.lock:                          # check-and-set in one step: two clicks cannot start two runs
            if self.running:
                raise RuntimeError("上一轮还没结束")
            self.running = True
        self.st = {f"工位{i + 1:03d}": {"status": "排队", "step": "", "msg": "", "img": "", "i": 0, "n": len(wf.steps)}
                   for i in range(n)}
        if background:
            threading.Thread(target=self._run, args=(wf, n, workers), daemon=True).start()
        else:
            self._run(wf, n, workers)
        return f"已下发「{wf.name}」到 {n} 个工位"

    def _run(self, wf: Workflow, n: int, workers: int):
        t0 = time.time()
        run_dir = os.path.join(OUT, time.strftime("run_%Y%m%d_%H%M%S"))
        os.makedirs(run_dir, exist_ok=True)
        brain, self.run_brain = self.brain, self.brain_name          # the run keeps the brain it started with
        self.say(f"开始：「{wf.name}」× {n} 个工位，大脑：{self.run_brain}")
        mgr = Manager()
        q = mgr.Queue()
        skills = os.path.join(OUT, "skills" if brain is not None else "skills_demo")   # learned skills, per brain kind
        jobs = [dict(station=sid, seed=i, workflow=wf.to_dict(), brain=brain, q=q, skills=skills)
                for i, sid in enumerate(self.st)]
        stop = threading.Event()
        st = self.st                              # this run's board: a late event never lands on the next run's

        def drain():
            while not stop.is_set() or not q.empty():
                try:
                    e = q.get(timeout=0.3)
                except Exception:                     # noqa: BLE001 - queue.Empty
                    continue
                s = st.get(e["sid"])
                if s is None:
                    continue
                if e["type"] == "start":
                    s["status"] = "进行中"
                elif e["type"] == "step":
                    s["i"], s["step"] = e["i"] + 1, e["msg"]
                    if self.echo:
                        print(time.strftime("%H:%M:%S ") + f"{e['sid']}：第 {e['i'] + 1}/{e['n']} 步 {e['msg']}", flush=True)
                elif e["type"] == "end":
                    s["status"] = {"verified": "完成", "reported": "完成", "error": "出错"}.get(
                        e.get("status"), "完成" if e["ok"] else "失败")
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
                    self._write(run_dir, wf, n, t0, results, final=False)    # a partial report survives a stop
        finally:
            stop.set()
            th.join()                             # ends once the queue is drained
            self._write(run_dir, wf, n, t0, results, final=True)
            c = self.summary["count"]
            self.say(f"本轮结束：{n} 个工位，结果已核对 {c['verified']}、大脑报告完成未核对 {c['reported']}、"
                     f"失败 {c['failed']}、出错 {c['error']}、没跑完 {c['not_run']}；用时 {self.summary['minutes']} 分钟；"
                     f"报告 {self.summary['report']}")
            try:
                mgr.shutdown()
            except Exception:                     # noqa: BLE001
                pass
            self.running = False

    def _write(self, run_dir: str, wf: Workflow, n: int, t0: float, results: List[dict], final: bool) -> None:
        count = {k: sum(1 for r in results if r.get("status") == k) for k in ("verified", "reported", "failed", "error")}
        count["not_run"] = n - len(results)
        self.summary = {"workflow": wf.name, "stations": n, "count": count,
                        "ok": count["verified"] + count["reported"], "finished": final,
                        "minutes": round((time.time() - t0) / 60, 1), "brain": self.run_brain,
                        "report": os.path.relpath(os.path.join(run_dir, "report.json"), os.path.dirname(OUT)),
                        "note": "verified = 核对了手机真实状态；reported = 只有大脑自己说完成；error = 大模型或程序问题"}
        tmp = os.path.join(run_dir, "report.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"summary": self.summary, "workflow": wf.to_dict(),
                       "stations": sorted(results, key=lambda r: r["station"])}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(run_dir, "report.json"))


F = Fleet()

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>PhoneHand 多工位总控台</title>
<style>body{font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#eef0f3;color:#111}
header{background:#111827;color:#fff;padding:12px 20px;font-size:19px}main{display:flex;gap:14px;padding:14px}
.side{width:330px;flex:none}.card{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 3px #0002;margin-bottom:12px}
label{display:block;font-size:13px;color:#555;margin:7px 0 3px}input,select,textarea{width:100%;box-sizing:border-box;padding:7px;border:1px solid #ccc;border-radius:7px;font-size:14px}
button{margin-top:9px;padding:8px 14px;border:0;border-radius:7px;background:#2563eb;color:#fff;font-size:14px;cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}
.st{background:#fff;border-radius:9px;padding:8px;font-size:12px;box-shadow:0 1px 2px #0002}.st img{width:100%;border-radius:6px;background:#ddd;min-height:60px}
.b{display:inline-block;padding:1px 7px;border-radius:9px;color:#fff;font-size:11px}.排队{background:#9ca3af}.进行中{background:#2563eb}.完成{background:#16a34a}.失败{background:#dc2626}.出错{background:#a16207}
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
<div class="card"><b>经验库</b>（所有工位共享，越用越熟；演示大脑和大模型大脑各用一份）<div id="exp"></div></div></div>
<div style="flex:1"><div class="card sum" id="sum">还没有开始</div><div id="grid"></div><div class="card" style="margin-top:12px"><div id="log"></div></div></div></main>
<script>const P=__PRESETS__;const W=__WORKFLOWS__;
const esc=v=>String(v??'').replace(/[&<>"'`]/g,c=>'&#'+c.charCodeAt(0)+';');
const B64=/^[A-Za-z0-9+\\/=]*$/;const ST=['排队','进行中','完成','失败','出错'];
for(const k in P)p.add(new Option(k,k));p.onchange=()=>{const v=P[p.value];base.value=v[1];model.value=v[2]};p.onchange();
W.forEach((w,i)=>wf.add(new Option(w.name+'（'+w.steps.length+' 步）',i)));let first=true;
async function post(u,d){return (await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)})).json()}
async function conn(){const r=await post('/brain',{name:p.value,kind:P[p.value][0],base:base.value,model:model.value,key:key.value});if(r.ok)key.value='';cs.textContent=r.ok?'✅ '+r.msg:'❌ '+r.error}
async function go(){const r=await post('/run',{wf:+wf.value,text:wft.value,n:+n.value});if(!r.ok)alert(r.error)}
async function tick(){const r=await (await fetch('/state')).json();
 if(first){first=false;if(r.preset in P){p.value=r.preset;p.onchange()}if(r.problems.length)alert('有流程文件读不了：\\n'+r.problems.join('\\n'))}
 const s=r.st, ks=Object.keys(s);let c={排队:0,进行中:0,完成:0,失败:0,出错:0};ks.forEach(k=>{if(s[k].status in c)c[s[k].status]++});
 sum.innerHTML=`大脑：${esc(r.brain)}　工位 ${ks.length}　<span class="b 进行中">进行中 ${c.进行中}</span> <span class="b 完成">完成 ${c.完成}</span> <span class="b 失败">失败 ${c.失败}</span> <span class="b 出错">出错 ${c.出错}</span> <span class="b 排队">排队 ${c.排队}</span>`+(r.summary.report?`　报告：${esc(r.summary.report)}`:'');
 grid.innerHTML=ks.map(k=>{const x=s[k];const stc=ST.includes(x.status)?x.status:'';const w=x.n?Math.round(100*(+x.i||0)/(+x.n)):0;
  return `<div class="st"><b>${esc(k)}</b> <span class="b ${stc}">${esc(x.status)}</span><div class="bar"><i style="width:${w}%"></i></div>${x.img&&B64.test(x.img)?'<img src="data:image/png;base64,'+x.img+'">':''}<div>第 ${+x.i||0}/${+x.n||0} 步：${esc(x.step)}</div><div style="color:#555">${esc(x.msg)}</div></div>`}).join('');
 log.textContent=r.log.join('\\n');log.scrollTop=1e9;
 exp.innerHTML=Object.entries(r.exp).filter(([k,e])=>e&&typeof e==='object').map(([k,e])=>{const g=Array.isArray(e.good)?e.good:[],t=Array.isArray(e.tips)?e.tips:[];
  return `<p><b>${esc(k)}</b><br>成功 ${+e.ok||0}/${+e.runs||0}　${g.length?'做法：'+g.map(esc).join(' → '):''}${t.length?'<br>注意：'+t.map(esc).join('；'):''}</p>`}).join('')||'（还没有经验）'}
setInterval(tick,1500);tick()</script></html>"""


class H(LocalHandler):
    def get(self, path):
        if path == "/":
            page = PAGE.replace("__PRESETS__", json.dumps(PRESETS, ensure_ascii=False)) \
                       .replace("__WORKFLOWS__", json.dumps([w.to_dict() for w in library()], ensure_ascii=False)
                                .replace("<", "\\u003c"))
            self.send(200, page.encode(), "text/html; charset=utf-8")
        elif path == "/state":
            problems: List[str] = []
            library(problems)
            self.json({"st": F.st, "log": F.log, "brain": F.brain_name, "preset": F.brain_preset,
                       "summary": F.summary, "exp": Experience(library_path(F.brain is not None)).all(),
                       "problems": problems})
        else:
            self.send(404, b"")

    def post(self, path, d):
        if path == "/brain":
            if F.running:
                raise ValueError("这一轮还在跑，结束后再换大脑")
            name = str(d.get("name") or "")[:60]
            kind, base, model, key = (str(d.get(k) or "").strip() for k in ("kind", "base", "model", "key"))
            if kind == "demo":
                F.brain, F.brain_name, F.brain_preset = None, name or "仿真演示大脑", name
                return self.json({"ok": True, "msg": "用仿真演示大脑（按流程里的 sim_plan 点界面，不调用大模型）"})
            if kind not in ("openai", "anthropic"):
                raise ValueError("请选择一个大模型")
            if not (base and model and key):
                raise ValueError("请填写接口地址、模型名和 API Key")
            if not base.startswith(("https://", "http://")):
                raise ValueError("接口地址要以 https:// 开头")
            from ..brain.agent import AnthropicMessages, LLMConfig, OpenAICompatible
            import numpy as np
            c = LLMConfig(kind, model, key, base.rstrip("/"), timeout_s=20.0)   # a dead host fails in ~1 min
            prov = AnthropicMessages(c) if c.provider == "anthropic" else OpenAICompatible(c)
            reply = with_deadline(lambda: prov.complete("Reply with the single word OK.", [], "Say OK.",
                                                        np.full((64, 32, 3), 255, np.uint8)), 75.0, "连接测试")
            F.brain = {"kind": kind, "model": model, "key": key, "base": base}
            F.brain_name, F.brain_preset = f"{name} / {model}", name
            self.json({"ok": True, "msg": f"已连接（回复：{' '.join(reply.split())[:30]}）"})
        elif path == "/run":
            if str(d.get("text") or "").strip():
                wf = Workflow.from_text("自定义流程", str(d["text"]))
                if F.brain is None:
                    raise ValueError("自定义流程需要大模型大脑（演示大脑只会按内置流程的 sim_plan 点）")
            else:
                lib = library()
                try:
                    k = int(d.get("wf", 0))
                except (TypeError, ValueError):
                    raise ValueError("请选择一个流程") from None
                if not 0 <= k < len(lib):
                    raise ValueError("请选择一个流程")
                wf = lib[k]
            try:
                n = int(d.get("n", 8))
            except (TypeError, ValueError):
                raise ValueError("工位数量要是 1–500 的整数") from None
            self.json({"ok": True, "msg": F.start(wf, n)})
        else:
            self.send(404, b"")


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
        F.echo = True                             # progress lines as they happen; a partial report is kept
        F.start(wf, a.stations, a.workers, background=False)
        return
    print(f"打开 http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
