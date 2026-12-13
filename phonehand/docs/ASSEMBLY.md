# 装配 / Assembly

零件名与 `out/stl/`、`out/step/`、`out/BOM.csv` 中的名称一致。整体装配可以打开 `out/phonehand_workcell.glb` 查看；`out/img/` 里有渲染图，`out/drawings.pdf` 里有尺寸图。

左右两只手臂的结构相同。右臂负责点击和插拔充电线；左臂一直拿着手机。

## 0. 工作台布局

* 底板为 600 × 450 × 18 mm 胶合板。
* 世界坐标原点在手机正下方的台面上：+z 向上，+y 指向眼睛（相机）一侧。
* 坐标值来自 `model/scene.py`，在仿真里已经做过可达性和干涉检查（`analysis/placement.py`、`analysis/interference.py`）。

| 部件 | 位置（mm） | 姿态 |
|---|---|---|
| 手机屏幕中心 | 高 208.4 | 屏幕朝上倾斜 35°，像拿在胸前看 |
| 左臂肩部枢轴 | (337.9, 46.6, 167.8) | 偏航 −163.4°，俯仰 −22.2°，滚转楔块 38.3° |
| 右臂肩部枢轴 | (−328.0, 193.4, 170.3) | 偏航 −10.8°，俯仰 −6.9°，滚转楔块 −28.5°（`roll_wedge`） |
| 双目相机 | 手机上方，桅杆 `mast_base` 加 20 mm 铝管 | 基线 63 mm |
| 充电线座 `charger_dock` | 右手可达区内，位置见 `model/charger.py` 中的 `DOCK_HEAD` | 用 4 颗木螺丝固定 |

支架底座 `stand_base` / `stand_base_r` 用 M5 螺栓固定在底板上。立柱的滚转方向用 M6 星形旋钮锁紧。

## 1. 手指（每根手指重复）

1. 在 `*_proximal`、`*_middle`、`*_distal` 的销孔里铰孔（3.0 mm）。
2. 先穿腱再装销：每个关节有一对屈肌腱和伸肌腱（0.5 mm UHMWPE），从指尖往掌部穿。末端在指节的沉孔里用双孔铜压管压死。
3. 用 3m6 销钉连接指节。销钉长度等于指宽减 0.2 mm，两端不能突出。
4. 用 3 mm 销钉把手指装到 `*_yoke`（MCP 关节叉）上，再把关节叉装进掌壳：
   * 食指和小指的关节叉由掌内的 SCS0009 舵机推动外展；
   * 中指和无名指的关节叉用 2 mm 销钉锁死（被动）。
5. 装指腹：先把 FSR 400 放进指腹下的凹槽，导线从侧面线槽走；再粘 TPU 指腹 `*_pad`，外面包导电布；最后粘指甲 `*_nail`。

DIP 关节通过腱与 PIP 耦合（和 ORCA Hand 一样），每根手指由 2 个舵机驱动屈伸。

## 2. 拇指

拇指有 4 个自由度：CMC 外展、CMC 屈曲、MCP、IP。`thumb_cmc_yoke` 用销钉装在掌壳的鱼际位置；`thumb_metacarpal` → `thumb_proximal` → `thumb_distal` 用销钉依次连接。外面粘软 TPU 鱼际垫 `thenar_cover`。

CMC 的回旋锥（屈曲上限随外展变化）由腱的走向和机械限位共同保证，软件里也有同样的限制（`ThumbSpec.cmc_flex_max`）。

## 3. 掌部

`palm_palmar` 和 `palm_dorsal` 两半用 M2 螺丝（热熔螺母）合起来，里面放：

* 两个 SCS0009 外展舵机（用 `abd_servo_strap` 固定）；
* 腱的 PTFE 波顿管终点（`sheath_stop_bar`，用 M2 × 16 螺丝固定）。

掌部和手腕叉之间用 4 颗 M2.5 螺丝连接。

## 4. 手腕（万向节）

`forearm_wrist_fork` → `wrist_ring` → `wrist_lug_radial` / `wrist_lug_ulnar` → 掌部，共 4 根 4 mm 销钉：

* **屈伸**：腱环绕在 `wrist_lug_ulnar` 的滑轮上，由前臂 1 号舵机（wrist_a）的绞盘驱动；
* **偏斜**：M3 球头推杆 + `pushrod_horn`，由 3 号舵机（wrist_b）驱动。

左手腕的屈伸腱 sheath stop 处和偏斜推杆上各串联一个压电叠堆，用于产生震颤层（见 `docs/LIFE.md`）。

## 5. 前臂

`forearm_tray_front` + `forearm_tray_rear` 用 `tray_joint_plate` 连起来，里面按 5 行 × 3 列排 14 个 STS3215（`servo_strap` 固定），舵机 ID 和槽位见 `WIRING.md`。

每个舵机输出轴上装一个 PA12-CF 绞盘 `capstan`，屈肌腱和伸肌腱以相反方向各绕 1.5 圈，用 M3 顶丝压住。

每根腱的波顿管在 `tensioner_block` 处有：

* 一个 M5 空心调节螺丝（像自行车刹车线那样）用来调预紧；
* 一个 0.4 × 3.2 × 10 mm 小弹簧，吸收 UHMWPE 的蠕变。

**调预紧**：舵机在零位时，拧调节螺丝，直到用手拨关节刚好没有空程为止（约 5–10 N 预紧）。然后把每个关节摆到零位（手指伸直、手腕居中），读出各舵机的当前步数，把它与 2048 的差写进 `ArmMap.offsets`（`motion/tendon.py`）。本仓库没有自动标定脚本；剩下的几个编码器步数误差由视觉闭环消除（点击前先用指甲上的 ArUco 码测量指尖，再修正，见 `motion/hands.py` 的 `hover_corrected`；仿真里加了 ±5 步零位误差，验证过这一点）。

最后盖上 `forearm_cover_front` / `forearm_cover_rear`。

## 6. 肩部（两臂相同）

* **偏航**：`shoulder_yaw_housing` 里装一个 6807-2RS 轴承，`shoulder_turret` 在轴承上转动。驱动是 12 V STS3215 → `pinion_12t`（12 齿，模数 1.5）→ 36 齿，减速比 3:1。
* **俯仰**：`shoulder_saddle` 用两个 608ZZ 轴承（`bearing_insert_608`）和 8 mm 钢轴装在转台上，同样经 3:1 齿轮驱动。
* **重力补偿**：一根拉簧（钢丝 1.2 mm，外径 10 mm，约 1.1 N/mm，初拉力约 10 N）挂在转台与鞍座之间（锚点见 `ShoulderSpec`），抵消大部分前臂重量，舵机只需要提供运动力矩。
* **滚转楔块**：前臂通过滚转楔块 `roll_wedge` 用 M4 螺丝装在鞍座上，楔块角度按第 0 节表格。

## 7. 手机、保护套和充电线

1. 手机装进 TPU-95A 保护套 `phone_bumper`。保护套底部有 13 × 7.4 mm 的充电口窗口，四个耳朵上贴 ArUco 码。
2. 把圆头磁吸线的磁吸头插进手机的 USB-C 口，以后一直留在里面。
3. 把线端塞进 `charger_sleeve`，用 M2 螺丝夹紧，旗片朝外。
4. `charger_dock` 背面粘 10 × 1 mm 钢片，线头不用时吸在上面。
5. 左手抓握：四指扣住手机长边，掌心托住背面，拇指在屏幕一侧。抓握姿态由 `model/scene.py` 中的 `solve_grip` 计算，开机后由软件自动摆好。

## 8. 相机

两个 IMX415 模块装在 `eye_housing_front` / `eye_housing_back` 里，用 `neck_yoke` 和 `neck_base`（两个 SCS0009，做偏航和俯仰）装在桅杆顶端，基线 63 mm。

装好后，用 OpenCV 的标准流程（`cv2.calibrateCamera` + `cv2.stereoCalibrate`，打印棋盘格）求出内参和外参，填进 `vision/camera.py` 的 `Camera`（本仓库没有自带标定脚本）。运行时，手机位姿由保护套上的 ArUco 码实时求出（`vision/tracking.py`）。

## 9. 上电检查

1. 先不装腱，逐个上电舵机，确认 ID 和转动方向。
2. 装腱，调预紧，做零位标定。
3. 运行仿真测试 `pytest phonehand/tests -m "not slow"`，确认软件环境正常。
4. 左手抓起手机，检查悬空姿态和震颤（`analysis/life_checks.py` 的指标可以用手机自身的传感器记录来对照）。
5. 右手做一次点击标定：让它点屏幕四角和中心，视觉测量误差应 < 1 mm。
