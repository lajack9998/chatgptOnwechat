# PhoneHand：像人一样拿手机、玩手机的 AI 机械手

两只可 3D 打印的仿人手臂：

* **左手**一直把手机悬空拿在手里，像人一样有晃动、手抖和阅读时的转动；
* **右手**用食指点、滑、长按，必要时用拇指和食指捏住磁吸充电线插上或拔掉；
* **双目相机**像人眼一样看屏幕；
* **视觉大模型**看截图、思考，再决定下一步做什么。

所有零件都是参数化 CAD（CadQuery），可以导出 STL / STEP 直接打印。所有运动、视觉和大脑逻辑都可以在仿真里端到端跑通。

> 诚实声明：以下结论都来自**仿真、几何和力学计算**，**没有实物样机验证**。“近乎 100% 还原人手”是设计目标，不是已证明的结果；与人手的差距见 [docs/DESIGN.md](docs/DESIGN.md) 的 §6。

> **现在先不要打印人手版和桌面双臂版。** 核对飞特官方图纸后发现，这两版用的 STS3215 舵机尺寸有错：输出轴偏心应为 12.5 mm（图里是 10.5），舵盘是 4 个 M3 螺纹孔、直径 19.95 mm（图里按 M2 画），舵盘只高出外壳 1.7 mm。连着这款舵机的零件都要重画，改好后会去掉这条提示。低成本版（docs/LITE.md）已按正确尺寸设计。

## 快速开始

```bash
cd <仓库根目录>                           # 下面所有命令都在仓库根目录运行
pip install -r phonehand/requirements.txt      # Python 3.11+；测试环境 Python 3.13，版本见文件内

# 按这个顺序：检查脚本会读取前面几步的输出
python -m phonehand.cad.build            # 生成全部零件：out/stl/{right,left}, out/step, out/BOM.csv, out/drawings.pdf, out/img
python -m phonehand.cad.drawings_1to1    # 1:1 工程图（A3，第三角投影，每个打印件一张）→ out/drawings_1to1.pdf；读 out/step，必须先跑 cad.build；需要中文字体（文泉驿正黑：apt install fonts-wqy-zenhei）
python -m phonehand.analysis.forearm_fit # 前臂装配检查：舵机、绞盘、推杆、楔块与外壳/压板逐件求交 → out/forearm_fit.json
python -m phonehand.analysis.shoulder_fit # 肩部装配检查：偏航/俯仰全范围逐件求交 + 齿轮啮合 → out/shoulder_fit.json
python -m phonehand.analysis.checks      # 工程检查（打印性、关节活动度、腱、力、精度、抓握、干涉、悬空持机、充电）→ out/ANALYSIS.md
python -m phonehand.sim.e2e              # 端到端仿真（seed 0）：大脑（oracle）+ 视觉 + 双手 + 手机 UI → out/e2e.json
python -m phonehand.sim.e2e --seeds 0 1 2 3 4 5 6 7   # 8 个随机世界（舵机零位、手机在手里的位姿误差各不相同）→ out/e2e_seeds.json
python -m phonehand.sim.e2e --charging   # 两天的使用：电池、作息、随机充电习惯 → out/e2e_charging.json
python -m phonehand.sim.e2e --llm        # 用真实视觉大模型做大脑（需要 API Key，见下）→ out/e2e_llm.json

# 真机：标定两只眼睛（步骤见 docs/ASSEMBLY.md §8）
python -m phonehand.vision.calibrate --board board.png                  # 生成 ChArUco 标定板，100 % 打印
python -m phonehand.vision.calibrate --left 0 --right 2 --square 0.030 --out eyes_calib.json   # 边长填实测值（米）
pytest phonehand/tests -m "not slow"     # 快速测试（上面列出的命令都支持 --help）
```

**大模型配置**：

* 模型名不写死在代码里，用环境变量 `PHONEHAND_MODEL` 或 `config.json` 的 `model` 指定（必须支持图像输入）。
* API Key 来自环境变量 `PHONEHAND_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`，或仓库根目录 `config.json` 的 `open_ai_api_key`。
* 默认用 OpenAI 兼容接口（`open_ai_api_base` 或 `PHONEHAND_API_BASE`）；设 `PHONEHAND_PROVIDER=anthropic` 可改用 Anthropic 接口，此时 Key 只从 `PHONEHAND_API_KEY` / `ANTHROPIC_API_KEY` 读取（不读 `config.json`）。
* 注意：仓库根目录的 `config.json` 是微信机器人的配置；没设 `PHONEHAND_MODEL` 时会沿用其中的 `model`，所以请用 `PHONEHAND_MODEL` 明确指定一个支持图像的模型。模板里的占位 Key 会被拒绝。

## 目录

| 目录 | 内容 |
|---|---|
| `model/` | 参数（人手 50 百分位尺寸、关节限位、舵机、手机）、运动学、工作台布局、充电线几何 |
| `cad/` | 参数化零件、整机装配、BOM、尺寸图、渲染 |
| `motion/` | 腱传动映射、飞特舵机协议、IK 和轨迹规划、动作地图（motor map）、手的技能（点、滑、插拔线）、悬空持机运动模型 |
| `vision/` | 相机模型、ArUco 跟踪（手机位姿、指尖）、屏幕矫正截图、状态栏电量读取 |
| `brain/` | 大模型大脑（看截图 → JSON 动作）、oracle 大脑（仿真用）、充电习惯 |
| `sim/` | 机械臂和手机的物理仿真、手机 UI、充电线磁吸仿真、端到端运行 |
| `analysis/` | 全部工程检查、站位优化、可达性、干涉 |
| `fleet/` | 多台手机的岗位测试台：同一套岗位流程（`fleet/workflows/*.json`）、经验库、网页控制台 |
| `panel.py` | 单台机器人的控制面板：接大模型、下中文任务 |
| `localweb.py` | 两个本机网页共用的请求检查（只接受自己页面的请求） |
| `tools/` | 写实渲染图和中文标注（可选，需要另装 `pyvista`，输入是 `cad.build` 生成的网格） |
| `desk/` | 桌面双臂版：参数、运动学、零件、装配、检查、渲染（`out/desk/`） |
| `lite/` | 低成本版：ESP32 固件、平面机械臂零件、相机校准、仿真、命令行（`out/lite/`） |
| `docs/` | 设计说明、继承的成熟方案、持机与充电、装配、打印、接线 |
| `out/` | 生成结果（STL / BOM / 图纸 / 检查报告 / 装配预览 GLB；STEP 由 `cad.build` 生成，不进仓库） |

## 文档

* [docs/DESIGN.md](docs/DESIGN.md)：整体设计，每个决定的理由，与人手的差距
* [docs/LINEAGE.md](docs/LINEAGE.md)：基于哪些成熟开源方案（ORCA Hand、LEAP Hand、LeRobot SO-101、InMoov），改了什么
* [docs/LIFE.md](docs/LIFE.md)：手机悬空拿在手里（陀螺仪、加速度计能感到的真实运动），以及像人一样随时插拔充电
* [docs/ASSEMBLY.md](docs/ASSEMBLY.md)：装配和工作台布局
* [docs/PRINTING.md](docs/PRINTING.md)：材料和打印参数
* [docs/WIRING.md](docs/WIRING.md)：电源、舵机总线、指尖传感器、相机
* [docs/LITE.md](docs/LITE.md)：**低成本版**（ESP32 摄像头 + 两个舵机 + 导电笔 + 无线充电，材料约 463 元），适配不同型号的手机
* [docs/DESK.md](docs/DESK.md)：桌面双臂版（白色桌面臂 + 弹簧手机夹 + 人手大小的拇指和食指），尺寸、检查结果、怎么生成

## 原则

本项目让机械手**真的像人手一样动**。手机里的陀螺仪、加速度计等传感器测到的，是机械手真实的物理运动。项目不伪造任何传感器数据，不修改手机系统或 App，也不包含任何用来绕过 App 风控或检测的功能。充电是真实的物理插拔。

用途：在真实手持条件下测试 App、无障碍辅助、人手操作研究。不要用它规避 App 的风控或人机检测、批量操作账号，或做任何违反 App 使用条款的事；使用者自己负责遵守所操作 App 的条款（见 `docs/LIFE.md` §1）。

## 控制面板：给机器人接上大模型大脑

```bash
python -m phonehand.panel        # 浏览器打开 http://127.0.0.1:8765
```

1. 选择大模型：Claude、GPT、通义千问（VL）、Kimi（vision），或任意 OpenAI 兼容接口。模型必须能看图（纯文字模型，如 deepseek-chat，用不了：连接测试会发一张图）。
2. 填入 API Key，点“连接并测试”。Key 只保存在内存里，不写入文件，面板只监听本机。
3. 用一句中文下任务，例如“打开计算器，算 12+7”。右边实时显示机器人眼睛看到的屏幕和每一步动作。

默认驱动仿真里的机器人，用的是同一套眼睛、手和运动代码；低成本版真机用 `python -m phonehand.panel --lite 地址`。

`out/img_cn/设计图4_人形机器人.png` 里的躯干、头和上臂外壳是外观概念，还没有做成可打印的 CAD。`out/img_cn/` 的几张中文示意图是 12 月 19 日渲染的，画面里还是**旧的握法**（手机悬在指尖、离掌心约 12 mm）；现在的握法是钩握：三根手指的指尖钩住远侧边往回拉，近侧边顶在拇指根部的硬叉座上，保护套边框搭在掌壳上（玻璃背面不碰掌壳），小指悬在手机背后（见 `docs/DESIGN.md` §4），指尖也换成了磁触觉。设计图 2、3 里关于左手的标签已改成“旧握法”，其余标签没动；画面细节以 `out/img/` 的最新渲染和图纸为准。`out/desk/photo/` 里的“照片”同样是 CAD 模型的渲染图（Blender 光线追踪），不是实物照片。

## 多台手机：岗位测试台

```bash
python -m phonehand.fleet                       # 浏览器打开 http://127.0.0.1:8766
python -m phonehand.fleet --run 01_calculator --stations 4 --workers 4   # 不开网页，直接跑完 → out/fleet/run_*/report.json
```

一个控制台同时管理多个测试工位（每个工位 = 一台机器人 + 一台测试手机）。所有工位执行同一个岗位流程，比如“打开计算器 → 输入 12+7 → 读结果”。流程写在 `fleet/workflows/*.json` 里，也可以在网页上用中文一行一步地写。

* 每个工位的手机摆放、舵机零位各不相同（随机世界），所以每台的具体动作不一样，流程一样。
* 经验库 `out/fleet/experience.json`：每一步哪些动作成功、哪些失败都记下来，下次执行同一步时作为提示交给大脑。这是“越做越熟练”，不是训练模型权重。记的是手实际做的动作（如“tap open Calculator”）和手报告的问题，不存大模型的原话，防止屏幕上的文字诱导大模型写进奇怪的内容、再传给所有工位。
* 报告如实记录每个工位每一步的结果，分四种：**已核对**（流程里的 `expect` 和手机真实状态一致，比如计算器显示 19）、**大脑报告完成**（没有可核对的 `expect`，或真机读不到手机内部状态）、**失败**、**出错**（大模型连不上或程序出错，不算岗位失败，也不计入经验库）。
* 大脑说“做完了”但核对不通过的，算失败，最后一步在经验库里记为失败，不会当成“成功做法”传给其他工位。仿真演示大脑和大模型大脑各用一份经验库（`experience_demo.json` / `experience.json`）。仿真演示大脑判断“点没点上”是直接问仿真手机的触摸记录（仿真里才有的真值；没有记录时才退回比较屏幕画面）。真机上大脑只能看截图，可能被手指挡住屏幕骗到、误以为做完了，这正是要用 `expect` 核对的原因。
* 速度：仿真工位很吃 CPU，4 核电脑上一个工位跑一个 3 步流程约 6–14 分钟（每核），仿真里跑上百台要几个小时。
* 安全：两个网页只监听本机，并且只接受它自己页面发来的请求（检查 Host / Origin，只收 JSON，见 `localweb.py`），所以浏览器里打开的其他网站不能遥控机器人、也拿不到屏幕画面；页面上的文字一律按纯文本显示。
* 用途是 App 测试、无障碍测试、研究，请用测试账号。本项目不做模拟走路、不伪造传感器、不让每台手机“装成不同的人”去绕过平台风控，也不做批量账号运营。

## 后台编程：用 Python 控制机器人，充电插拔随你

```python
from phonehand.api import PhoneRobot
r = PhoneRobot.sim(seed=0, battery_level=0.35)      # 仿真机器人；真机：PhoneRobot(hands, see)
r.connect_llm("anthropic", "<模型名>", key)          # 或 "openai" + 接口地址（GPT、通义千问 VL、Kimi……）
r.do("打开计算器，算 12+7")                           # 大模型一步步看屏幕、下指令；成功后记成“技能”
r.do("打开计算器，算 12+7")                           # 第二次直接回放技能，基本不用再问大模型
r.charging_habit(False)                             # 关掉自动充电习惯：只听你的命令
r.charge()                                          # 现在插上充电线（手去捏线头、吸到充电口上）
r.wait(30)                                          # 等 30 分钟（仿真里手机时间和电量直接往前走）
r.stop_charging()                                   # 现在拔掉，放回线座
print(r.battery())                                  # 眼睛从状态栏图标读到的 (电量, 是否在充电)：电量是看电池图标填了多少估的，误差可到 5–10%
r.tap(590, 1700); r.swipe(590, 2000, 590, 900); r.home()
out = r.run_workflow("fleet/workflows/04_charge_cycle.json")
print(out.status)                                   # verified 已核对 / reported 大脑报告 / failed 失败 / error 出错
r.do("打开计算器，算 12+7", check=lambda: ...)          # 可选：自己写一个核对函数，核对不过就算失败、不学
```

* **充电和拔线都是手的真实动作**：插上是机械手捏起磁吸线头吸到手机口上；拔掉是捏住线头拉开、放回线座。电量由手机自己算（仿真里是电池模型），程序不改手机的电量数据。
* `charging_habit(True)`（默认）时，机器人按人的充电习惯（`brain/habits.py`：多在 30–50% 时去插，常有中途拔掉的短充，睡前插、早上拔）随机决定什么时候插、什么时候拔；`False` 时只按你的命令来。
* 岗位流程里也能写命令步骤，网页控制台和多工位一样用：`{"do": "charge"}`、`{"do": "stop_charging"}`、`{"do": "wait", "minutes": 30}`、`{"do": "home"}`，以及 `{"do": "check_charging", "charging": true}`：眼睛看状态栏的充电闪电标志，和要求不符这一步就失败（真机也能用）。流程的 `expect` 里可以写 `{"charging": false}`，仿真工位直接读手机的真实电池状态核对。例子：`fleet/workflows/04_charge_cycle.json`（插上 → 等 20 分钟 → 眼睛确认有闪电 → 拔掉 → 等 10 分钟 → 眼睛确认闪电消失 → 核对手机确实没在充电）。

### 用大模型“训练”：把成功的做法变成技能（`skills.py`）

这里说的训练是**示范学习**，不改大模型的权重：

1. 第一次做某一步时，大模型（老师）看截图决定每个动作，`Recorder` 把“当时的屏幕 + 动作”记下来。
2. 这一步做成了，就存成一个技能。`run_workflow` 和多工位控制台都是等整个流程做完、`expect` 核对通过（或者没有可核对的）才存；核对不通过一个都不存。`do()` 可以传 `check=` 核对函数，效果一样。每个动作存一张屏幕缩略图（“是不是同一个界面”），点击动作再存点击处的一块图（“那个按钮现在在哪”）：先取 9 mm 见方，图块太单调（纯色图标）或者屏幕上别处也有一模一样的，就逐步放大到 14、20、28 mm，把图标边框和下面的文字也包进来。`Result.learned` 告诉你这次存没存。
   手指传感器说“没按上”、但屏幕确实变了的那一下（手机其实收到了），也算做成的动作记进技能，免得回放时漏掉一步；屏幕没变的才当真没按上，不记。
3. 下次同一步直接回放：在当前截图里找到那个按钮的位置去点（按钮挪了位置也能找到），不调用大模型。界面和记录的不一样（弹窗、App 改版）时，只在那一下问老师，做完后按实际成功的做法重新记一遍，技能跟着手机更新。
4. 回放完要核对最后的画面：除了整屏缩略图，还把屏幕分成小块逐块比较，所以计算器显示 9 而不是 19 这种小差别也会被发现，交给老师或者判失败，不会冒充成功。
5. 同一个技能连续失败 3 次就删掉，下次重新由大模型来做。流程失败时只记在出错的那一步上；大模型连不上算“出错”，不记任何技能的账。技能只在它学会的那一步（同一个流程名 + 同一句步骤）回放；技能里只有动作和图块，不存大模型的原话。技能库文件坏了（比如被手工改坏），会改名留底（`skills.json.corrupt-时间`）并提示，再从空库开始；单条记录不完整的不回放。
6. `r.dataset = True` 时，每次成功的（截图, 动作）还会导出成 PNG + JSONL（`out/skills/dataset/`），以后想微调一个自己的小视觉模型，可以直接用。

多工位控制台也一样：每个工位成功的做法存进共享技能库（`out/fleet/skills/`，仿真演示大脑用 `skills_demo/`），报告里写明每一步是“大模型做的”（`llm`；不用大模型的仿真演示大脑记为 `demo`）、“技能回放的”（`skill`）还是“技能 + 大模型补了几下”（`skill+llm`），以及这次新学会了哪些步骤（`skills_learned`）。
