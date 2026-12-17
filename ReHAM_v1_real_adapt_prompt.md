# ReHAM_v1_static_real · 真机直接适配执行 Prompt

请基于本机已拉取的 `ReHAM_v1_static`，新建同级独立文件夹 `ReHAM_v1_static_real`，将仓库完整复制进去，并在 `ReHAM_v1_static_real` 内完成左臂松灵 PiPER-X（6 轴 + 官方平行夹爪，`can_left`）+ 3 台 RealSense D455 的真机直接适配。

---

## 零、目录自包含与架构铁律（最高优先级）

1. **所有代码、配置与标定 100% 放进我们自己的 `ReHAM_v1_static_real` 文件夹**：
   - 将 `ReHAM_v1_static` 完整复制到同级新目录 `ReHAM_v1_static_real` 并 `cd ReHAM_v1_static_real` 开发；
   - 从旧仓提取的所有真机模块（包括 `BranchIK` / `kinematics.py`、`model.py`、`geometry.py`、D455 采集、标定 JSON 与配置文件）以及后续修改，**必须实体拷贝并保存在 `ReHAM_v1_static_real/` 目录树内**；
   - **严禁修改**原 `ReHAM_v1_static` 目录、旧仓 `/home/hhj/workspace/hsy/depoly_old/ReHAM_v1_real` 或其他外部工程目录（全程只读），**严禁**靠软链接源码或跨目录 `PYTHONPATH` 引用外部旧仓代码。
2. **直接面向目标硬件适配，严禁不明所以的继承**：
   - 严格遵循 `ReHAM_v1_static_real/ReHAM_v1_real_lab_protocol.md`；
   - **严禁让 PiPER-X 继承 `ServoPolicy`（`execution/servo.py`）或 7 轴随机撒点的 `ArmIK`（`execution/trace_ik.py`），也不要照抄 `robots/panda`、`robots/droid` 的 7 轴仿真控制器**（严禁引入 MuJoCo OSC 阻抗、IsaacLab 力矩观测器、Robotiq 四连杆指尖前伸补偿、7 轴零空间脱困 `self_escape.py / limit_pin.py / recovery.py / contact_leash.py / close_gate.py`）；
   - 直接针对 PiPER-X 非球腕三平行轴（`J2∥J3∥J4` + `74.66 mm` 腕偏置）6 轴固件位置控制 + 平行夹爪，使用修正后的本地 `BranchIK` + 独立的 ~200 行 `PiperXMotion`，只对接上层 `ExecutionEngine`（`execution/control.py`）的最小契约。
3. **旧仓只读素材白名单与黑名单**（旧仓路径：`/home/hhj/workspace/hsy/depoly_old/ReHAM_v1_real`）：
   - **只允许拷贝进 `ReHAM_v1_static_real` 的素材**：已标定好的 `rig.json`、相机序列号配置、桌面平面方程、参考 `home` 位姿、D455 三机读取代码、PiPER-X 6 轴 `kinematics.py` (`BranchIK`)、`model.py` 与 `geometry.py`（12 刚体碰撞几何，无虚拟线缆）、6 轴 TRACE 桥接改法，以及 `can_left` SocketCAN 帧收发细节；
   - **严禁搬入**：`MaterialRuntime`、`tracker.py`、`tracked_motion.py`、`release.py`、旧 `close @held` Prompt、`pending_field_validation` 门禁、`motion_review` 15 字段审批锁、`parked_arm_box_m` / `RIGHT_BOUND_M` / `table_xy_m` 等一切手工空间保护盒、`0.015°` 起点锁、以及等待/超差时自动发 `0x150` 电子急停掉臂的逻辑。

---

## 一、分步实施要求（全部落入 `ReHAM_v1_static_real/` 内）

### Step 1：拷入现成标定与极简现场配置（砍掉一切手工保护盒与审批字段）
注意 `src/reham/runtime/config.py` 会将顶层 `configs/*.json` 扫描为运行 profile，因此**硬件本地配置统一放在 `ReHAM_v1_static_real/configs/real/` 与 `ReHAM_v1_static_real/calibration/` 子目录下**：
1. 拷贝 `/home/hhj/workspace/hsy/depoly_old/ReHAM_v1_real/calibration/left_arm_20261213/rig.json` → `ReHAM_v1_static_real/calibration/left_arm_20261213/rig.json`（直接使用标定参数，不拦 `pending_field_validation`）；
2. 拷贝 `cameras.local.json`、`home_taught.local.json`、`home.local.json` → `ReHAM_v1_static_real/configs/real/`；
3. 生成极简 `ReHAM_v1_static_real/configs/real/site.local.json`：**只保留**桌面平面 `bare_table_z_ax_by_c`、体素地图范围 `bounds_m` 和 **`"clear_above_table_m": 0.008`**（从旧版 `0.02` 改为 `8 mm`）——**彻底删除 `parked_arm_box_m`、`RIGHT_BOUND_M`、`table_xy_m` 等所有手工盒子和 `motion_review` 字段**；
4. 在 `ReHAM_v1_static_real` 内配置本机 Python 环境、`third_party/sam3`、`artifacts/models/sam3.1_multiplex.pt`（或 `REHAM_SAM3_CHECKPOINT`）与大模型凭据。

### Step 2：迁入 D455 采图、修正版 `BranchIK` 6 轴本体与 10 行硬保护驱动
1. **传感器层（`ReHAM_v1_static_real/src/reham/sensors/realsense.py`）**：
   - 按序列号绑定 `external_left`、`external_right`、`wrist` 三台 D455（15 fps，出厂内参配准，无效/零深度转 `NaN`）；
   - **Stop-and-Shoot 采图**：`capture()` 用于 `observe()` 建图/决策时，先确认关节已停稳（`max(|dq|) < 0.03 rad/s` 并静置 `150 ms` 消抖），刷掉 RealSense 缓冲区 1–2 帧旧缓存帧，返回最新三路 RGB-D 与此刻静止关节角 `q_now`；
   - **后台连续录制**：运动途中绝不调 `scene.integrate()` 写碰撞地图，但后台保持 15 fps 连续保存三路 RGB 视频帧，并逐拍记录 `q(t)`、夹爪开度与 `on_map` 快照，兼容离线渲染 `combined.mp4`。
2. **6 轴本体与本地修正版 `BranchIK`（`ReHAM_v1_static_real/src/reham/robots/piper_x/{kinematics.py,model.py,geometry.py}`）**：
   - 将 `BranchIK`、`PiperXModel` 与 12 刚体碰撞几何（无虚拟 `cable`、关节零偏 `joint_offsets_deg`、真机已调好的关节限位、TCP `0.1287 m` / 指尖 `0.1380 m` / 指垫 `0.1205 m`、全开 `0.080 m`、空闭止点 `EMPTY_GAP_M = 0.002 m`、`arm_dof = 6`）实体拷入 `ReHAM_v1_static_real/src/reham/robots/piper_x/`；
   - **必须在 `ReHAM_v1_static_real/src/reham/robots/piper_x/kinematics.py` 中对 `BranchIK` 打齐以下 3 处补丁**：
     1. **签名与开度单位对齐（防 `TypeError` 与 2 倍碰撞宽度缩水）**：`ik(..., tol_p=1e-4, tol_r=1e-4, **_)` 与 `solve_ik(self, R_target, p_target, q_ref, gap_m=None, *, finger=None, **_)` 兼容上层 `n_random / finger / deadline` 参数；上层共享规划器传入的 `finger` 为单指半开度（`0..0.04 m`），`gap_m is None` 时按 `gap_m = 0.080 if finger is None else 2.0 * float(finger)` 换算为双指总开度，**并核对 `PiperXModel.full_q` 与 `execution/motion.py` `Checker` 的开度约定完全一致（80 mm 全开绝不能被当成 40 mm 检查碰撞）**；
     2. **先做精确 URDF 数值精修、再严卡关节限位**：`_branches()` 在 `lo - 0.12` ~ `hi + 0.12` 宽窗口内预留零偏与 URDF 截断角余量，先送入 `self.ik()` 精修，**精修完之后**再严卡 `((q >= lo - 1e-6) & (q <= hi + 1e-6)).all(1)`；
     3. **硬剔除自碰解**：`d, _ = self.self_clearance(self.full_q(q, gap_m))` 后直接过滤 `safe = d >= self.self_margin_m`（剔除自碰分支，绝不在仅有自碰分支时靠 `+20` 惩罚把自碰解当成 `q[0]` 返回）。
3. **底层 10 行物理硬保护驱动（`ReHAM_v1_static_real/src/reham/robots/piper_x/driver.py`）**：
   - **零审批锁、零 XY 盒、零驱动层 `Δq` 跳变锁**：不设 `x, y` 边界，不拦回 `q_home` 或 `180°` 对称换抓姿；
   - **只卡 3 件事**：
     1. **桌面高度 `z_table(x, y)` 单平面底线 + 自座小圆柱**：每次下发前 FK 检查指尖与腕部 D455 支架最低点——常规段 `p_tip.z >= z_table + 0.008`、`C` 接触段 `p_tip.z >= z_table + 0.002`、腕相机支架 `p_cam.z >= z_table + 0.030`，且指尖不进入基座中心圆柱（`hypot(x, y) < 0.10` 且 `z < 0.15`）；越界发 `q_now` 原地停住并返回 `workspace_bound`；
     2. **`--speed-pct` 参数控制固件平滑速度档（默认 `30`，即 30%）**：使能或启动时按 `--speed-pct` 设置松灵位置速度平滑模式；
     3. **任何中断/超差/长等待一律 `hold()` 原地驻留**：按 `s/S`、`Ctrl+C`、报错退出、路径受阻或大模型长时间推理等待期间，只要 CAN 通信正常，一律发当前实测关节角 `q_now` 原地定住，**严禁自动发 `0x150` 电子急停或 `DisableArm` 卸力掉臂**（单独提供显式 `park` / `disable` 子命令供实验结束后手动卸力）。

### Step 3：三层直接接线（`BranchIK` 求终点 + 局部 DLS 跟轨迹 + ~200 行独立 `PiperXMotion`）
1. **层 1 · 原封不动复用的上层静态核心**：
   - 直接复用 `agent/*`、`perception/*`、`world/*`、`src/traceplan/*` 以及 `execution/{engine,control,targets,handoff,held,ownership}.py`。
2. **层 2 · TRACE 规划桥接支持 6 轴 `arm_dof`**：
   - 在 `execution/{observation,trace,trace_arm,trace_rollout,trace_seeds,transit}.py` 中，把写死的 `[:7]` / `[7:9]` / `range(7)` 改为读取 `rm.arm_dof`（6 轴关节 + 实测开度，可对照旧仓现成 6 轴规划桥接；完全不碰 `servo.py / self_escape.py / limit_pin.py / recovery.py / contact_leash.py`）；
   - **终点/种子求逆**走 `PiperXModel.solve_ik`（`BranchIK` 解析 8 分支 + 数值精修，配合 `transit.py` 已有的平行夹爪 `180°` 翻转候选自动覆盖 `J6 ∈ [-150°, +150°]` 区间）；**沿轨迹展开（`trace_rollout`）**走以实测 `q` 为初值的 `6×6` 局部 DLS 逐点跟踪（`null_gain = 0`）。
3. **层 3 · 独立编写 `ReHAM_v1_static_real/src/reham/robots/piper_x/{motion.py,harness.py,protocol.py,binding.py}`（~200 行，不继承 `ServoPolicy`）**：
   - 只实现 `ExecutionEngine` / `control.py` 真正调用的最小契约（`observe(*frames)`、`_transit(goals, obj, next_segment=...)`、`_contact(candidate, R, p, obj)` 及 `holds_object()`、`_at_stop(gap)`、`set_obstacles()`、`gripper_command`）：
     - **`observe`**：双外置 `external_left + external_right` 主力建图，`wrist` 近场大片 `NaN` 正常容忍绝不阻断；开启 `include_unknown=False`（未观测阴影不当障碍），单格体素至少 `2–3` 个有效深度点才标 `OCC`（剔除 `z == 0`、`> 0.75 m` 背景点与空气飞点）；起抓 `clear_box` 采用 `12–15 mm` 轮廓容差 + `ConvexHull` 清为 `FREE`（保住 `z_table + 8 mm` 以下桌面），持物 `held_box ±18 mm` + 实时点过滤 + 载荷雕刻；
     - **`_transit`**：调用 6 轴 `TraceMotion` 获得无碰撞关节轨迹，按控制节拍经 `driver.send_q(..., contact=False)` 下发，途中检查自碰与静态障碍，终点静稳到达容差 `10–15 mm`；受阻立即 `driver.hold()` 并返回 `interrupted` 交回 Agent；
     - **`_contact`**：
       - `C` 移动：以当前实测 `q_now` 为初值的 `6×6` 局部 DLS + **`6–8 mm` 短位置牵引绳（每拍 `p_cmd` 最多领先实测 `p_now` `6–8 mm`）** + 连续 `0.3–0.4 s` 实测推进 `< 1 mm` 判 `segment_stall` 缩回 `q_now` 停稳（支持横向顺轨浮动 `e_lat <= 20 mm` 拉抽屉）+ 沿途查自碰 / 非目标静态障碍 / `z_table + 2 mm`；
       - `close`：下发闭爪，稳态后 `gap > EMPTY_GAP_M + 0.003` 判抓稳并挂载持物，否则判空抓（`_at_stop` 返回 `True` 触发 `empty_grasp` 中止后续搬运交回 Agent 重抓）；
       - `open`：下发开爪，实测张开到位立即调 `_detach()` 逻辑解绑；
       - `wait`：`driver.hold()` 保持原位等待。

### Step 4：统一 CLI 入口与轻量自检
1. 在 `ReHAM_v1_static_real` 中新增 `configs/piper_x.json`、`scripts/run_piper_x.py` 并在 `src/reham/runtime/config.py` 注册 `piper_x` profile（`python run.py piper_x ...`），默认配置：`--speed-pct 30`、`--sam-device cuda:0`、`--trace-device cuda:0`、`trace-budget-ms = 10000`、`max-calls = 40`、`max-wall = 600`；提供：
   - `--doctor`：只读检查 3 台 D455 开流 + `can_left` 实时关节/夹爪读数与 `z_table`（零 CAN 写入）；
   - `--hover-check`：测桌面目标点并将 TCP 移至目标上方 `+5 cm`（一步核验外参 + FK + `BranchIK` + TCP + `z_table` 误差 `<= 8–10 mm`）；
   - `--preview`（只读建图与 6 轴 TRACE 规划预演，零 CAN 写入）与 `--execute`（真机闭环执行，前台按 `s/S` 或 `Ctrl+C` 原地 `hold()`）。
2. **完成标准**：
   - 跑通 `piper_x` 核心单测（修正后 `BranchIK` FK→IK→FK 闭合、半开度 `finger=0.04` 与总开度 `gap_m=0.08` 一致性、自碰硬剔除、`z_table` 底线拦截、`empty_grasp`、6 轴 TRACE 规划、`PiperXMotion` + `ReHAMSession` 全链路离线闭环），并校验所有导入路径 100% 位于 `ReHAM_v1_static_real/src`；
   - 若本机已连接相机与 `can_left`，仅运行一次零 CAN 写入的 `--doctor`（及 `--preview`）确认感知与规划正常，随后停止并汇报现场三步开测命令（`--hover-check` → 单物/纸盒绕障 → 在线闭环），等待我在现场扶好急停后启动 `--execute`。
