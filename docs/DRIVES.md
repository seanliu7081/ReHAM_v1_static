# 两种驱动的接触控制、恢复与验证

> 本文保留历史实现与实验记录。Static v1 请参阅[当前架构](ARCHITECTURE.md)和[离线验证](../runs/static_v1/OFFLINE_CHECK.md)。

## 同一条意图怎样到达驱动

[PandaServo](../src/reham/robots/panda/servo.py) 和 [ReHAMMotion](../src/reham/robots/droid/reham.py) 直接继承 [ServoPolicy](../src/reham/execution/servo.py)。两者都用同一个接触循环做相对位移、绝对位姿、开合和等待。跟随移动物体时先推进材料坐标系，再复核合成后的指令和实测状态。换一个 benchmark 不会切换这段算法。

1. 每拍从实测关节、手指和腕力构造意图。用进度误差判断受阻，计算当前机器人能施加的位移。
2. 以不加恢复动作时的预测为对照，检查关节、载荷、自碰和场景。进入限位带时先制动，复核可用的卸载动作。缩短、限幅或改变冗余姿态后，按最终目标重算预测。
3. [StepCommitGate](../src/reham/execution/steps.py) 对一次准入只接受一条匹配的原生命令。提交前拒绝的动作没有回执。已下发而被宿主中断的动作保留未决记录，由末步计数对账。开爪意图、开爪回执和物体分离是三件事。
4. 步后复核实测值，更新受阻、限位恢复和持物状态。若本拍已推进或入口已失效，[候选选择](../src/reham/execution/control.py) 不允许从旧状态试下一个候选。

## 标定与来源

长度、角度和时间在代码中均用 m、rad、s。下表为便于核对换算成 mm、mrad 或控制拍。力用 N，力矩用 N·m。标定来自仿真模型、归档 C 的冻结参数和当前控制器的工程约束。没有在实体机械臂上标定或验证。

| 通道 | DROID | Panda |
| --- | --- | --- |
| 命令 | [JointGate](../src/reham/robots/droid/droid_sim.py) 每秒 15 拍。7 个关节位置加夹爪开 0、闭 1。补偿、限幅后转 float32 | [StepCommitGate](../src/reham/robots/panda/step_gate.py) 每秒 20 拍。世界坐标位置、旋转向量、夹爪开 −1、闭 +1。另存 7 维冗余姿态 |
| 预测 | [DroidControllerModel](../src/reham/robots/droid/droid_model.py) 的 DLS 阻尼 0.025、零空间增益 0.25。关节 PD 刚度 400 N·m/rad，阻尼 80 N·m·s/rad。每拍 8 个物理子步，负载补偿上限前四轴 12 N·m、后三轴 6 N·m | [ControllerModel](../src/reham/robots/panda/body.py) 的绝对 OSC。任务和冗余姿态增益 150 和 10 s⁻²，阻尼比 1。按当前质量矩阵和雅可比计算任务耦合和零空间响应，制动预测每子步至多 2 ms |
| 夹爪 | [Robotiq 几何曲线](../src/reham/robots/droid/close_gate.py) 取自 DROID 自身 USD 的网格表。内距约 84.69 → 1.55 mm。闭合净前伸 13.50 mm，中途峰值 13.68 mm。32.68 mm 是指尖相对 grip site 的最远位置 | [Panda 几何](../src/reham/robots/panda/robot_model.py) 来自 MuJoCo 碰撞体。两侧平行滑轨各 40 mm，轴向前伸为零。保留符号相反的两个独立编码器，按内侧指垫偏移换算净开口 |
| 自碰 | [DroidSelfCollisionCheck](../src/reham/robots/droid/droid_model.py) 在非相邻连杆上取 12 mm 表面样本，临界区细化至 3 mm | [ArmStrokeCheck](../src/reham/robots/panda/arm_stroke.py) 用独立 MjData 计算非相邻几何对的 MuJoCo 有符号距离和最近点 |
| [轨迹接触检测](../src/reham/execution/contact_detector.py) | [关节驱动](../src/reham/robots/droid/guard.py) 的预测残差下限 2.2 mm，强触发倍数 2.2，连续 3 拍。腕力阈值 8 N 且落后超过 0.8 mm | [OSC](../src/reham/robots/panda/guard.py) 的预测残差下限 0.5 mm，强触发倍数 2，连续 2 拍。腕力阈值 6 N 且落后超过 0.1 mm |

[历史 C 参数](../tests/fixtures/one_system/robolab_c.json) 的参数 SHA-256 为 `698630dabbebf939c6da0b70392cef246be7bfd6f66188efd931940a5e62e917`。[逐字段对照](../tests/droid/test_profile.py) 核查 [DROID 标定](../src/reham/robots/droid/config.py)，单列已删除的旧开关和未使用项。Panda 的专用量来自 [ServoPolicy 的 Panda 标定](../src/reham/robots/panda/servo.py)、模型几何和 OSC 响应。

### 接触与释放

| 通路 | 共同规则 | 驱动证据 |
| --- | --- | --- |
| [F0 闭合](../src/reham/execution/close_gate.py) | 常规稳定窗 5 拍，闭合至少 12 拍，打开至少 8 拍。开爪未动时，动态快速收敛也不能判定成功。开度必须达到 min(全开 − 2 mm, max(68 mm, 入口 + 12 mm))，取较窄一侧 | DROID 稳定容差 0.8 mm。第 6 拍检查开口是否已减小 1.5 mm、指尖是否滞留。退让超时 10 拍，净空 2 mm，前导 5 mm，探测滞后 3 拍，抬升 2 mm 检查开口变化 1.5 mm，最多抬升 20 mm。Panda 稳定容差 0.6 mm。从张开状态闭合时，两侧各须移动至少 0.3 mm，单侧受阻重试仍沿用首次读数 |
| [F2 接触](../src/reham/execution/contact_leash.py) | 空手自由运动速度 0.08 m/s，减速度 0.25 m/s²，侧向位移限 4 mm。行程至少 10 mm，满幅指令的预测进度累计至少 0.5 mm，实测不超过预测的 50% 才判断触碰，连续 2 拍确认为受阻。自由运动时 1.5–18 N 的力带只作诊断。持物下垂会干扰进度，持物时改用力变化证据 | DROID [腕力观测器](../src/reham/robots/droid/contact_leash.py) 补偿自由运动偏差，前导时间 80/400 = 0.20 s，自由前导 5–6 mm，接触限 5 mm，冲击和稳态设定 40、22 N。Panda 按当前方向的 OSC 等效质量估计刚度，前导时间 2/√150 ≈ 0.163 s，自由前导 5 mm，接触上限 9 mm、稳态设定 18 N。力设定参与位移限幅，瞬时实测可超过该值 |
| [F4 薄物与持物](../src/reham/execution/held.py) | 2 mm 只划分薄物范围。还要检查距机械止点的余量、持续抬升和载荷证据。连续 5 次回到止点才采用薄物滑脱判据 | [DROID](../src/reham/robots/droid/thin_attach.py) 距闭合止点至少 10⁻⁵ rad，抬升 10 mm。Panda 依照滑轨零点和指垫偏移，剩余开口超过 0.6 mm，抬升 12 mm |
| [释放确认](../src/reham/execution/payload.py) | 开爪被拒绝或尚未证明分离时，原载荷及附加保守点继续参与碰撞检测 | 静态双侧确认要求稳定开度增加 ≥20 mm。原位 3 mm 内要重新观测至少 16 点及原样本的 35%，横向覆盖原开度的 65%。两侧各有 ≥10 mm 间距，7×7 检测面各 ≥40% 射线穿过并延伸 8 mm，至少跨 4 行 4 列，±4 mm 内无占据。过滤开爪前的帧、机器人和不可靠像素。另有移动后分离及动态物体独立跟踪判据 |

### 轨迹意外受阻的定位与写图

[TraceSession](../src/reham/execution/trace.py) 在接触触发时调用同一份[定位规则](../src/reham/execution/tactile.py)。跟踪出管时还须有超过检测阈值的残差。位置来自受阻前后的编码器和已认证路径。沿每个连杆自己的运动方向取前缘，按落后量、速度和前伸量排序。先检查 3 mm 前方，距已知表面超过 25 mm 且仍在未观测区域或先验自由区才考虑写入。沿用 DROID 的几何参数，候选平面宽 30 mm，按 7×7 采样。已标注、已测占据或已推断为实体的格不生成新样本。

[关节驱动](../src/reham/robots/droid/tactile.py) 提供本体 CAD 内部查询。非封闭网格若不能验证，剔除其包围盒内的候选。[OSC 驱动](../src/reham/robots/panda/tactile.py) 逐个使用本体 MuJoCo 碰撞网格的凸包和原生长方体，保留两侧滑轨的实测值。所有候选都要剔除与已测机器人姿态重叠的点，包括触发后的制动回执。缺失扫掠能力、测量不全、制动未确认时只报告位置不确定。写入点按触发拍记时，清除相应的旧自由记忆。该位置是受阻推断，无法证明物体身份，也不代表连续时间的整条扫掠已经验证。

### 限位与自碰

- [统一单步准入](../src/reham/execution/steps.py) 对两种驱动的每种动作都检查预测和实测，包括轨迹、接触、开闭、制动、等待和评测末尾保位。每个关节的常规止挡裕量为 1 mrad。步后编码器异常的动作计为已执行，不能算作复核通过。被动自碰检查采用下方 F7 标定的粗距带。成功通过主动 F7 的接触动作仍须守住其下限，Panda 的有符号距离下限保持 −0.5 mm。
- 仅允许本拍 F9 判据逐关节明确放行。复核记录须匹配驱动实例、拍号、阶段、预测或实测类别及关节向量，当前的实测驱动证据也须有效。预检不替代步后检查，等待和制动不继承豁免。[轨迹执行器](../src/reham/execution/trajectory.py) 对进入 1 mrad 范围的每个预测子步单独检查起始卡限、其他关节、区域、自碰和场景，末端还检查制动余量。子步检查不消耗实际宽限拍数。
- [F5](../src/reham/execution/limit_escape.py) 在离限位 2 mrad 内把制动目标提高至少 2 mrad，实测裕量增加必须严格超过 0.1 mrad 才能解除该关节的停止。其他关节在 10 mrad 软限位内仍受检查。[TRACE 撤离](../src/reham/execution/trace_arm.py) 起始区允许 0.5 mrad 余量，终点仍须安全。DROID 在预计改善不足 0.5 mrad 时可尝试 8 mrad 向内偏置。Panda 无关节偏置输入。
- [F7](../src/reham/execution/self_escape.py) 比较当前值、自然漂移和指令后自碰距离，先减小制动姿态修正，再尝试缩短手部位移。位移最多二分 5 次，小于原值 25% 时停止。判别容差 0.1 mm，噪声容差 0.3 mm。DROID 的粗距带、保护区、下限为 4、5.5、1 mm，Panda 有符号距离分别为 −0.5、1.5、0 mm。两端额外零空间转角的标定均为 0 rad，主动缩放仍工作。
- [F8 轨迹端点](../src/reham/execution/guard.py) 由 [TraceSession.drive_guard](../src/reham/execution/trace.py) 给两类驱动创建同一个 StepGuard。按[共同净空定义](../src/traceplan/clearance.py)，从实测端点扣除 1 mm 得到端点下限。跟踪窗为前后各一拍，容差 2 mm，相对该区域的物理要求最多放宽 4 mm。起终区域重叠时，越出地图比起点多 5 mm 以上的臂部样本保持严格下限。求解器允许的数值残差不重复扣减。
- [F9 实测卡限](../src/reham/execution/limit_pin.py) 需要可观测的关节目标。DROID J5–J7 在 10 mrad 内、实际向内需求至少 2 mrad 却没有足够进展时，才评估 30、60、90 mrad 向内偏置。向外意图超过 5 mrad/拍时拒绝。释放后按实测残差更新保持量，增益 1，低于 1 mrad 时结束，每段最多两次卡限恢复。**这些大偏置仅适用对应仿真模型**。腕关节 12 N·m 除以 400 N·m/rad 仅对应 30 mrad。Panda 只提出保持笛卡尔目标不变的 OSC 冗余姿态候选，预测须证明裕量改善，提交后要复核实测。
- [起始卡限](../src/reham/execution/limit_pin.py) 由同一个 [StepGuard](../src/reham/execution/guard.py) 判断。接触与轨迹共同读取[原生命令和实测关节](../src/reham/execution/servo.py)。只有正且有限的比例刚度、七维有限的实际下发关节目标和有效编码器读数，才允许使用带载关节偏差。限位裕量不足 10 mrad 的关节须有不加深卡限的计划。起始区最多 4 次检查，最低裕量为 min(初始裕量, 0) − 0.6 mrad。任何独立关节受阻或自碰继续恶化都可否决。标定来自 C 的启动数据。Panda 的 OSC 冗余姿态参考不能作为关节目标，仍使用完整的关节下限。
- [联合复核](../src/reham/execution/recovery.py) 比较相同手部目标的原命令与候选。每次都复核下一拍以及 1 s 内的两个保位时刻，DROID 取第 5、15 拍，Panda 取第 7、20 拍。环境基准为臂 5、掌 3、指 5、载荷 5 mm，支撑面基准为臂 8、其余 5 mm，退化容差 0.5 mm。载荷与非末端连杆基准 5 mm。自碰预警带和容差分别为 DROID 14、0.3 mm，Panda 1.5、0.1 mm。另将未知区域当作占据复核掌、指和载荷。缺失预测、状态奇异、其他关节或净空恶化会阻止恢复。

## 同一意图的两端实测

[同一抓放队列](../tests/core/test_shared_grasp_intent.py) 只解析一次动作，分别经 OSC 和关节位置门提交。在脚本化执行器与标定腕图上，两端都经历闭合确认、携带、开爪候选零步拒绝、重试、遮挡时保留载荷和首个清晰反馈确认分离。开度卡在 26 mm 的对照以 `segment_stall` 停止，载荷保留。该测试验证命令与状态转移，实际仿真另见[六组回放](VALIDATION.md)。

紧凑指令为闭合和开爪候选分别记录历史字段 `max_steps=20` 和 `max_steps=16`。只有 `wait` 按此字段直接计步，夹爪控制根据实测收敛、保护和剩余预算结束。需要视觉确认释放时，快速到达开度阈值仍要等编码器进入稳定窗。若两个独立视角已在不同物理时刻确认分离，则无需继续等候静态指垫间隙证据。稳定开度本身不能清除载荷。

为避免夹爪振荡时长期等待，感知仍未确认收敛时，单次夹爪伺服最多持续 6 秒。该时限选在[历史 141 局](BASELINE.md)最长成功夹爪段 106 拍（20 Hz，5.3 秒）之上。按 `v3_segment_start/end` 中同一队列、同一段、首候选为 `set_gripper` 的成功记录统计，三个来源共 581 段。时间耗尽返回 `segment_stall` 和 `convergence_timeout`，不会仅凭超时解除载荷。[同一抓放队列](../tests/core/test_shared_grasp_intent.py) 在两个驱动上分别注入开度振荡，验证 15 Hz 下第 90 拍和 20 Hz 下第 120 拍后不再发令，持物状态均保留为待确认。

[同意图测试](../tests/panda/test_shared_drive.py) 在两端保持当前朝向和开爪，目标为世界坐标 z 增加 20 mm。先注入单步拒绝和奇异预测，两种情况均为零提交。清除故障后调用生产接触循环、命令编译、原生传输、实测反馈和回执。测试用空场景排除感知和规划差异。

| 驱动与运行环境 | 确认拍数 | 实测位移 Δx，Δy，Δz，mm | 进度最小比值 | 力带内拍数 |
| --- | ---: | --- | ---: | ---: |
| Panda `SimRobot`，Robosuite Lift 与 MuJoCo 实际 OSC | 17 | −0.1890，0.0000，18.9506 | 1.000 | 15 |
| DROID `DroidSimRobot`，[CPU 关节积分器](../tests/droid/contact_plant.py) 代替 Isaac 物理环境 | 13 | 0.1277，0.0000，18.9201 | 1.000 | 0 |

两端段末位置误差均小于 2 mm。各拍有 7 维关节预测和 9 维实测。Panda 处于力带内的 15 拍没有发生进度损失，未误报受阻。这组试验覆盖实际驱动代码，未使用相机、外部模型或任务分数。DROID 的 CPU 积分器不模拟手指联动。

[轨迹接触检测](../src/reham/execution/contact_detector.py) 和 F2 服务于不同阶段。前者处理沿已认证轨迹行进时的意外受阻。它按预测方向测量误差，保留最近 8 个无接触样本，第 4 个控制间隔重置腕力参考。DROID 的最小预期运动为 0.3 mm、噪声倍数为 4.5，Panda 分别为 0.1 mm、4。后者控制主动接近接触面的动作。CPU 墙面实验中，A 位滑动、A 位粘滞和 B 位粘滞的峰值与稳态力分别为 17.6/5.5、42.5/22.3、28.1/19.4 N，均以 `segment_stall` 结束。这些数值来自测试积分器。

### 拒绝和恢复测试

- [两端门禁](../tests/core/test_drive_admission.py) 对关节位置和 OSC 两种原生命令分别注入单轴越限、被动自碰、失效的 F9 复核记录及无效读数。预测拒绝零提交，步后拒绝保留一条已应答回执，末尾保位计数仅接受通过复核的动作。
- [DROID 近限位起步](../tests/droid/test_shared_drive.py) 在 CPU 积分器使用模型初始姿态，单独将 J5 置于上限以内 0.1 mrad 或超出 0.3 mrad。两条轨迹均运行 5 拍。第一拍预测和实测的裕量分别约为 0.788 与 0.789 mrad、0.388 与 0.389 mrad，第二拍均超过 1 mrad。另四例分别注入单个中间子步 J7 越限、J5 低于宽限下界、制动余量不足和目标证据丢失，均为零提交。这里的起始卡限是受控注入。
- [实测扫掠](../tests/trace/test_kinematic_backend.py) 用两套原生本体模型和合成关节轨迹核对碰撞体内外点，并将相同的受阻证据分别交给两种驱动。两个模型都可产生不与本体相交的前缘样本。[写图反例](../tests/trace/test_tactile.py) 把第 8 拍受阻和第 9 拍制动分开检查。制动期间本体经过触点、制动缺回执或缺少完整观测时均不能写图。重复接触已记录表面不增加新点。

- [DROID 执行器](../tests/droid/test_shared_drive.py) 用原生 DLS、限幅、补偿、PD 预测和执行器回执。把 J5 置于上限内 0.1 mrad，强制首拍不动，第二拍通过复核后解卡。持续卡住时依次用尽 30、60、90 mrad 并停止。在首拍后分别注入自碰、单拍手臂干涉和未知指尖障碍，三例都拒绝追加命令。J6 反向意图也在首拍后停止。静态闭合触发退让时，若手掌被挡，计数保持在第 6 拍。
- [Panda 执行器](../tests/panda/test_shared_drive.py) 使用实际机器人模型预测 J7 恢复，测试传输按预测应答。无干涉时仅提交一拍。单拍手臂或掌部障碍、保位时掌部障碍、未知指尖、折叠自碰、其他关节越界、保位预测不全均拒绝且零提交。还检查了冗余姿态零收益、单侧滑轨不动、开爪电机滞后、保守载荷附加点碰臂。
- [双驱动共用检查](../tests/droid/test_limit_pin_escape.py) 为两种 TRACE 会话各注入五组驱动证据，起始卡限只在观测完整时允许脱困。缺失目标、目标含 NaN、缺失刚度、刚度为零均拒绝，五组均保留 F8 端点检查。起步期间或第一档 30 mrad 卸载后若目标丢失、含 NaN 或维度错误，下一次宽限和升级都被拒绝。同一组[反馈测试](../tests/panda/test_shared_drive.py) 要求两端都能给出限位原因、手部自碰和薄物证据，并保留原始失败详情。
- [刚性墙与粘滞接触](../tests/droid/test_contact_leash.py)、[指尖前伸和抬升探测](../tests/droid/test_close_gate.py)、[自碰距离与缩放](../tests/droid/test_self_collision_escape.py)、[起始卡限与自碰并发](../tests/droid/test_limit_pin_escape.py)、[双侧释放证据](../tests/core/test_control.py) 分别验证阻力、错误确认、缩放边界、保护优先级和图像证据不足的行为。

在仓库根目录使用已配置的两个虚拟环境即可复跑。双驱动用例在 Panda 环境中同时加载两套机器人模块。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD/third_party/RoboLab"
.venv-panda/bin/python -m pytest -q -s tests/panda/test_shared_drive.py tests/core/test_control.py tests/core/test_drive_admission.py tests/trace/test_tactile.py tests/trace/test_kinematic_backend.py
.venv-droid/bin/python -m pytest -q tests/droid tests/core/test_control.py tests/core/test_drive_admission.py tests/world tests/trace/test_tactile.py tests/trace/test_kinematic_backend.py
```

## RoboLab 源环境回放

[固定回复](../tests/fixtures/manipulation/robolab.jsonl) 的 SHA-256 为 `0bf58b679c4bd19a39df3193e16c5569a72a4c3380a607ccd0b994f091fb12d5`。前三条和 `robolab120_C_698630da_seed0` 中 `BlockStackingOrderAgnosticTask` 的原始回复相同，第四条显式 `block`，仅停止并保存撤离后观察。控制器仍自行做 RGB-D 测量、SAM 分割、TRACE 规划与物理步进。仅操作第一块红积木，不能据此推算整塔任务成功率。Panda 两个环境的独立实验见 [MANIPULATION.md](MANIPULATION.md)。

已有 `official6` 是提取本轮 F0、F2、F5、F7、F9 公共模块前的中间结果，`core_sha256` 前 12 位为 `72dedd0ca62b`。本机原始证据在 `runs/one_system/manipulation/droid/official6.evidence.json`，原生事件和逐步回执在同名目录内的 `BlockStackingOrderAgnosticTask/reham_ep0/`。这些本机产物无需作为复跑输入。

| 核对项 | 观测 |
| --- | --- |
| 物理推进 | 策略执行 247 拍，其中轨迹 61、接触 166、夹爪 20。步号连续，全数有实测及正常步后回执。宿主共推进 1350 拍，包含策略停止后的保位 |
| 夹持与携带 | 第 74 拍首次闭合确认，第 85 拍稳定，第 128 拍抬升后绑定 212 个 SAM 与指垫 RGB-D 合并点，开度 47.49 mm |
| 释放与撤离 | 198 拍开爪命令确认，仍保留载荷。205 拍稳定至 84.69 mm，先记录释放待确认。随后同拍新观察匹配原位样本 93.40%，两侧间距各 18.60 mm，自由射线分别 42/49、34/49，无占据。确认分离后解除绑定，247 拍撤离到达 |
| 对照差异 | 与 C 归档前四段同在第 24、73、85、128 拍结束。首个不同段为携带转运，归档 28 拍，本次 37 拍。后四段结束步从 156、186、194、236 变成 165、197、205、247。固定回复并不保证逐拍相同 |

中间复测 `official7b` 的 `core_sha256` 前 12 位为 `caa3558911a7`。使用相同的四条固定回复和默认 DROID 环境。CUDA 近场距离模块因 `coverage.types.Tracer` 不可用，改用 CPU 参考实现。八段结束步、247 条正常回执、开度和两侧自由射线数与 `official6` 相同，绑定点数为 211，第 205 拍原位样本匹配率为 93.36%。单项官方判定未完成，任务分数 0.330。此时仍未合入最后的 float32 执行器预测、起始卡限证据检查、F1 和后续地图更新。`official7` 在构造环境时缺少本地模型目录链接，未产生动作。

以下两条命令共用本机 GPU 6。第一条检查生产策略的双回复等待流程，第二条复跑积木操作。其他机器需按实际 GPU 选择计算和渲染设备。需要 RoboLab、Isaac 模型资产及本地 SAM 权重。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)"
mkdir -p runs/one_system
OUT=$(mktemp -d "$PWD/runs/one_system/robolab-drive.XXXXXXXX")
python3 run.py robolab --task-dirs benchmark --task JugsOnShelfTask \
  --device cuda:0 --kit_args=--/renderer/activeGpu=6 --video-mode none \
  --replay-responses "$PWD/tests/fixtures/one_system/wait.jsonl" \
  --output-folder-name "$OUT/wait"
python3 run.py robolab --task-dirs benchmark --task BlockStackingOrderAgnosticTask \
  --device cuda:0 --kit_args=--/renderer/activeGpu=6 --video-mode none \
  --replay-responses "$PWD/tests/fixtures/manipulation/robolab.jsonl" \
  --output-folder-name "$OUT/replay"
```
