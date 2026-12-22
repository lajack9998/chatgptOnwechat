# 3D 打印指南 / Printing

所有零件都由 `python -m phonehand.cad.build` 从参数化 CadQuery 模型生成：

* `out/stl/right/`、`out/stl/left/`：左右手镜像零件（左手是右手的镜像，不是简单翻转文件，孔位和腱槽方向都已镜像）。
* `out/stl/common/`：两侧通用零件。
* `out/step/`：STEP 文件，可导入任何 CAD 软件修改。命名规则：`<零件>.step` 是右手件或通用件，`<零件>_left.step` 是对应的左手镜像件（STL 用 `right/`、`left/` 两个文件夹区分，STEP 放在同一个文件夹里，所以用 `_left` 后缀区分）。STEP 文件较大，不放进仓库，运行一次 `python -m phonehand.cad.build` 就会生成。
* `out/BOM.csv`：每个零件的材料、数量、层高、壁数、填充、摆放方向和支撑建议。**以 BOM.csv 为准**，下文只是概括。
* `out/drawings_1to1.pdf`：**每个打印件一张 A3 工程图**（1:1，第三角投影，孔表，标题栏），打印选“实际大小 / 100%”，用每页的 100 mm 比例尺核对。由 `python -m phonehand.cad.drawings_1to1` 从 STEP 生成。
* `out/drawings.pdf`：旧版外形尺寸图（概要）。
* **桌面版**的零件在 `out/desk/stl/`（`python -m phonehand.desk.build` 生成），每个零件的材料、层高、填充和摆放方向见 `out/desk/BOM.csv`，1:1 图纸是 `out/desk/drawings_1to1.pdf`；装配顺序见 [DESK.md](DESK.md)。

打印机按 256 × 256 × 256 mm 成型空间设计（Bambu Lab P1S / X1C 一类），所有零件都能放下。0.4 mm 喷嘴。

## 材料

| 材料 | 用在哪里 | 原因 |
|---|---|---|
| PETG | 指节、掌壳、前臂托盘和盖板、支架 | 韧性好，不易脆断，层间结合强 |
| PA12-CF（碳纤尼龙） | 关节叉（yoke）、手腕万向节、绞盘、肩部转台和鞍座、小齿轮 | 受力最大、需要刚度和耐磨的零件；用硬化钢喷嘴 |
| TPU-85A | 拇指鱼际垫 | 软，像皮肤一样贴合（指腹不打印：磁粉硅胶浇注，见 `docs/TOUCH.md`） |
| TPU-95A | 手机保护套（bumper）、充电线头夹套 | 夹持手机但不刮伤；夹套要有弹性才能卡住磁吸线头 |
| PLA | 指甲（贴 ArUco 码）、指腹浇注模具 | 平整、尺寸稳定，便于视觉定位 |

PA12-CF 打印前要 80 °C 烘干 8 h，PETG 65 °C 烘干 4 h，TPU 50 °C 烘干 6 h。尼龙吸湿后尺寸和强度都会变差。

## 打印参数（概括）

| 类别 | 层高 | 壁 | 填充 | 摆放 |
|---|---|---|---|---|
| 指节（proximal / middle / distal） | 0.16 mm | 4 | 30 % gyroid | 侧放（侧面朝下），树状支撑只在叉盘下面 |
| 关节叉 yoke | 0.16 mm | 4 | 30 % gyroid | 平面朝下，无支撑 |
| 指腹模具 pad_mold（PLA） | 0.12 mm | 3 | 30 % | 型腔朝上，型腔用 600 目砂纸打磨（指腹本身是浇注的硅胶） |
| 指甲 nail（PLA） | 0.08 mm | — | 100 % | 平面朝下 |
| 掌壳 | 0.16 mm | 4 | 30 % gyroid | 分型面朝下 |
| 前臂托盘 / 盖板 | 0.24 mm | 3 | 20 % gyroid | 托盘开口朝上，盖板外表面朝下 |
| 绞盘 capstan（PA12-CF） | 0.16 mm | 4 | 30 % gyroid | 舵盘凹槽朝上（平的顶面朝下） |
| 肩部鞍座 shoulder_saddle（PA12-CF） | 0.16 mm | 4 | 30 % gyroid | 相对模型翻过来：大平面朝下（按模型方向只有一个齿尖着床） |
| 肩部偏航壳体 shoulder_yaw_housing（PETG） | 0.16 mm | 4 | 30 % gyroid | 相对模型翻过来：大平面朝下 |
| 肩部转塔 / 小齿轮 / 垫圈 / 挡圈（PA12-CF） | 0.16 mm | 4 | 30 % gyroid | 齿轮端面朝下；其余见 BOM.csv |
| 眼睛外壳 eye_housing（PETG） | 0.16 mm | 4 | 30 % gyroid | 相对模型翻过来：大平面朝下 |
| 推杆舵盘 pushrod_horn（PA12-CF） | 0.16 mm | 4 | 100 % | 相对模型翻过来（这样没有悬空） |
| 充电线夹套 charger_sleeve（TPU-95A） | 0.12 mm | — | 100 % | 旗片平放 |
| 线座 charger_dock（PETG） | 0.16 mm | 4 | 30 % gyroid | 底面朝下 |

## 打印后处理

1. **关节销孔**：每个销关节有两种孔（`model/params.py` 的 `PIN_HOLE_PRESS` / `PIN_HOLE_RUN`）：
   * **叉板上的孔**（外侧两片）打印成 2.90 mm，用 2.95 mm 钻头或铰刀铰一遍，3m6 销钉压入后不转——销钉固定在叉板上；
   * **舌片上的孔**（中间转动的那一片）打印成 3.25 mm，PETG/PA12-CF 打印收缩后约 3.05–3.15 mm，正好是销钉上的转动配合；只去毛刺，不要铰大。
   装好后关节应该转动顺滑、没有轴向和径向旷量。
2. **腱槽和腱孔**：用 0.6 mm 钻头通一遍，再用 0.5 mm UHMWPE 线来回拉几次，去掉毛刺（毛刺会磨断腱）。
3. **热熔螺母**：烙铁 220 °C（PETG）/ 260 °C（PA12-CF）压入 M2 / M2.5 / M3 / M4 / M5 铜螺母。
4. **指腹**：不打印，用打印的模具 `*_pad_mold` 把磁粉硅胶浇在远节指骨上，外面再刷一层导电硅胶外皮，做法和标定见 `docs/TOUCH.md`。
5. **指甲和保护套标记**：右手食指指甲贴 ArUco 码 id 10，左手拇指指甲贴 id 11（DICT_4X4_50，7 mm 白底上 6 mm 黑码）；手机保护套四个耳朵上贴 id 0–3（10 mm）。双目相机靠这些标记测出手机位姿和指尖高度（`vision/tracking.py`）。

## 打印质量检查

`python -m phonehand.analysis.checks` 中的 `print/*` 项用切片的方式检查每个零件：

* 必须是单个、封闭（watertight）、有效的实体，能放进成型空间；
* 按最差的切片方向，窄于一根挤出线（0.4 mm）的体积占比 < 1 %（切片软件会丢掉这些部分）；
* 窄于两根线（0.8 mm）的体积占比 < 4 %（只能打成单壁，只允许出现在指腹、指甲外壳和倒角收尾处）。

结果写在 `out/ANALYSIS.md`。
