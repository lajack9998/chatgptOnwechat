# 继承的成熟方案 / Lineage

PhoneHand 不是从零发明的。下表列出它借用的成熟开源方案，以及在此基础上为“拿手机、玩手机”做的改动。

| 来源 | 借用了什么 | 在 PhoneHand 里改了什么 |
|---|---|---|
| **ORCA Hand**（ETH Zürich, arXiv 2504.04259, https://www.orcahand.com ；许可证以其仓库为准）| 腱驱动、拮抗腱对、伺服电机放在前臂、绞盘收放；PIP/DIP 耦合；可 3D 打印的指节 | 指节尺寸按成年人手（第 50 百分位）重新参数化；腱用 UHMWPE 0.5 mm + PTFE 波顿管；加入人手的耦合关节限位（拇指 CMC 回旋锥、食指外展随 MCP 屈曲收窄） |
| **LEAP Hand**（CMU, https://leaphand.com ；许可证以其仓库为准）| 低成本舵机手的整体思路、MCP 外展+屈曲的分轴结构 | 外展改为掌内 SCS0009 小舵机，屈伸用腱，减轻手指质量 |
| **LeRobot SO-101**（Hugging Face / TheRobotStudio, Apache-2.0）| 全部使用飞特 STS3215 总线舵机；12 V 版 STS3215 用在高负载关节；USB-TTL 总线；标定流程 | 肩部（偏航+俯仰）两臂都用 12 V STS3215 + 3:1 齿轮 + 重力弹簧；前臂 14 个 7.4 V STS3215 驱动腱 |
| **InMoov**（Gaël Langevin, https://inmoov.fr ；CC BY-NC，仅限非商业）| 仿人前臂/手腕的外形与腱管走线思路 | 手腕改为万向节：屈伸用腱环，偏斜用推杆 |
| 生理学文献 | 生理性震颤主峰 8–12 Hz；手持手机会改变震颤频谱（Santos et al., Sci Rep 2022, PMC9547012） | 用于 `motion/hold.py` 的人体参考区间（见 `docs/LIFE.md`） |
| 充电行为研究 | Ferreira et al., Pervasive 2011；Banerjee et al., UbiComp 2007：充电起点分散在 30–50% 附近、很多短时补电、相当比例充到满 | `brain/habits.py` 的随机充电习惯 |
| 现成配件 | 圆头磁吸 USB-C 充电线（磁吸头留在手机里，线头吸附 / 拉脱） | 打印 `charger_sleeve`（夹持旗片）和 `charger_dock`（线座），让手指可以像人一样捏住线头插拔 |

**本仓库不包含上述项目的任何 CAD 文件或代码**：所有零件都在 `cad/` 里用 CadQuery 从参数重新建模，借用的只是设计思路。若你改用这些项目的原始文件，须遵守它们各自的许可证（例如 InMoov 的非商业条款）。

## 与成熟方案相比，本设计“没做到”的地方（诚实声明）

* 手指 4 个、拇指 1 个，但每指只有 2–3 个独立驱动自由度（DIP 与 PIP 耦合，和 ORCA 一样）；人手的独立肌腱更多。
* 指尖触觉用 ReSkin / AnySkin（Meta AI 与 NYU 开源的磁性弹性体触觉皮肤）的做法：磁粉硅胶指腹 + 磁力计（[TOUCH.md](TOUCH.md)）；指节和手掌没有触觉；指甲上有 ArUco 视觉定位。
* 右臂没有“肘”：肩部 2 自由度 + 腕 2 + 指 3。屏幕最远的左上角有一小块（检查标准：只允许在左上 8 × 8 mm 范围内；当前 7 × 14 网格里只有离边约 3–5 mm 的一个点）在当前站位下够不到；持机手把手机稍微转向手指（人也会这样做，见 `motion/motor_map.py`）能补上其他边角，但这个点 (−29, 66.5) 加上转动也够不到（见 `docs/DESIGN.md` §5、`reach/right_index_coverage`）。
* 全部结论来自仿真和几何/力学计算，**没有实物验证**。打印、装配和标定后需要按 `docs/` 中的步骤实测。
