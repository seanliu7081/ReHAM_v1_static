# ReHAM Static v1 的执行路径

[离线记录](../runs/static_v1/OFFLINE_CHECK.md)列出本次的验证输入和边界。历史版本的实验文档保留在本目录，旧命令和结果仅适用于各自的版本。

## 环境与设备

[环境配置](../configs)指定解释器、步进方、频率、预算和终止观察窗口。MuJoCo 负责 [LIBERO 初态和终态](../src/reham/benchmarks/mujoco/episodes.py)。[RoboLab 宿主](../src/reham/benchmarks/robolab/eval_client.py)负责步数与判分，在策略结束后执行受检保位，并处理相机空帧。计分数据只供评测使用。

[Panda](../src/reham/robots/panda/binding.py) 和 [DROID](../src/reham/robots/droid/binding.py) 分别把设备标定和原生控制器交给 [create_session](../src/reham/agent/session.py)。桌面上方清空旧持物的下界由机器人工作区定义，Panda 为 5 mm，DROID 为 8 mm。两者使用同一套感知、动作语义、规划和反馈代码。

RoboLab 每次交给策略控制前，[相机检查](../src/reham/benchmarks/robolab/camera.py)会核对三路帧号和外部视角的有效深度。若两个外部视角都只剩远景，宿主释放空闲的 CUDA 缓存。遇到远景或旧帧时，宿主在同一物理步重新渲染，最多尝试四次，过程记入 `camera_refresh`。初始画面无法恢复时不下发动作。执行中无法恢复时记录 `infrastructure_error`，结束主动控制并转入宿主保位。

## 从观察到交接

1. [FrameSet](../src/reham/perception/frames.py) 核对相机名、曝光与关节读数。[协议](../src/reham/agent/protocol.py)在当前 RGB-D 上解析测点。`inspect point` 只读，普通测点生成世界坐标锚点。[StaticScene](../src/reham/execution/ownership.py) 在批次入口绑定目标，抓取锚点延迟到交接时过期。
2. [ExecutionEngine](../src/reham/execution/engine.py) 保持候选顺序和原始下标。只有物理入口仍相同，拒绝后才可尝试下个候选。[转运](../src/reham/execution/transit.py) 先尝试原姿态，符合条件时再提供翻转姿态。TRACE 可沿接近轴预留最多 30 mm。[F3](../src/reham/execution/handoff.py) 复核实测起点、轴向、横向偏差和总行程后允许后继接触段接力。
3. [TRACE](../src/reham/execution/trace.py) 先试直线，再按需生成 CP-5 种子并执行搜索。每次请求单独计时，同时受宿主期限约束。转运前验证实测手指、载荷和出发状态，空手转运保留持续开爪的预测。终点按实测静稳判定。
4. [逐拍提交](../src/reham/execution/steps.py) 核对原生命令与回执。轨迹执行检查障碍物、自碰、关节限位和手指扫掠。局部拒绝、抓空或滑落时，[停稳逻辑](../src/reham/execution/trajectory.py) 使用实测关节位置作为保位目标。静稳时无需多走一步。若保位也被拒绝，锁步仿真停在最后确认的读数并报告拒绝原因。实测硬限位越界、非有限读数和未对账命令会终止执行。
5. [决策循环](../src/reham/agent/loop.py) 在交接后重新取图。Agent 收到实测位姿、指间距、失败原因和未执行的意图，可据此重新规划。[完成复核](../src/reham/agent/finish.py) 在预算允许时检查视野，执行受检撤手和最多 2 秒保位，再由 Agent 根据新图确认或纠正。

## DROID 的执行容差

- 连续三拍回执确认全开或稳定持物时，[手指扫掠](../src/reham/execution/guard.py)按驱动和两侧实测值估计下一拍可能覆盖的范围。持物时保留向内闭合的全行程。指令反转、制动或证据不足时使用原范围。
- 闭爪转运到终点后，若瞬时关节速度仍有波动，可用连续四次实测的关节和末端位姿确认到位。日志中记为 `settle_basis=encoder_window`。制动仍须单独确认静止。
- 闭爪局部动作保留常规到位判断。若已走完大部分行程且末端稳定，允许小幅负载下垂，记为 `arrival_basis=compliant_rest`。局部持物与观测障碍之间的标称间隙为 1 mm，持物与桌面的标称间隙仍为 3 mm。显式等待中若末端持续偏离初始位姿，返回 `wait_drift` 和实测偏移供重新决策。

## 持物与场景

[持物策略](../src/reham/execution/held.py) 根据夹爪编码器、薄物窗口和 RGB-D 表面构建持物几何。入图时过滤持物框外扩 15 mm 和实时采样点半径 12 mm 的区域。载荷雕刻使用 12 mm 采样点邻域，至少有 12 点且三轴跨度均达到 20 mm 时再雕刻凸包内部。

[SceneMap.clear_box](../src/reham/world/scene.py) 使用 11.5 mm 轮廓容差，把凸包内匹配的占用体素清成自由空间。多相机同帧观测保留实测占用。开爪首拍收到有效回执后立即逻辑解绑，零拍拒绝保留原持物。实际释放可由新图和后续动作复核。

## 来源与资产

静态参考为 Fast 的 `v3_p22_gpu` 与 Controller C 的 `robolab120_C_698630da_seed0`。本分支从 `03d86f3` 继续开发。模型权重、模拟器、第三方源码和虚拟环境由外部提供。

- 源自 ReHAM_Robolab 的 MIT 许可代码随附 [ROBOLAB_LICENSE](ROBOLAB_LICENSE)。来自 LIBERO 的样例随附 [LIBERO_LICENSE](LIBERO_LICENSE)。
- `assets/droid_robot_geometry.npz` 派生自 NVIDIA 的 Franka Panda 与 Robotiq 2F-85 USD 资产（© 2026 NVIDIA Corporation），保留 [CC BY-NC-SA 4.0 声明](../assets/LICENSE)。
