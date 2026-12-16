# ReHAM 统一策略验收

> 本文保留历史实现与实验记录。Static v1 请参阅[当前架构](ARCHITECTURE.md)和[离线验证](../runs/static_v1/OFFLINE_CHECK.md)。

本页对应 [One System 计划](ONE_SYSTEM_PLAN.md) 的四项实验和仿真矩阵。[系统边界](ARCHITECTURE.md) 描述运行路径，[基线和模型配对](BASELINE.md) 记录迁移前的对照。验收分为三层，分别回答决策是否共享、仿真里能否完成指定动作、完整任务能否成功。

**结论**　四项架构实验和六组固定回复仿真通过。三个环境均完成一次局部转移。动态主样例的新旧首轮均为 0/7 严格成功，压力测试均为 3/3。同一移动投放初态重复配对中，旧实现为 0/5，统一策略为 2/5。另一份复核脚本在同一初态为 3/5。不同组有重复初态，不能相加。尚无真实模型驱动的全套任务成绩。

## 2026-12-13 验收范围

三个入口使用同一策略，`policy_sha256` 为 `24bcf74eeaae3964e1ca581655124b66e309966a12819e09ae674f31a102c237`。测试和仿真从独立导出的源码运行，外部依赖通过 [link_runtime.py](../scripts/link_runtime.py) 连接。对照为迁移前的 `e8c27b9`，RoboLab 的历史参考只取 C。校验值涵盖的内容见[系统边界](ARCHITECTURE.md)。

| 回归 | 核心、场景、TRACE 和 Panda | DROID 和官方宿主接口 | 合计 |
| --- | ---: | ---: | ---: |
| CPU 与 OSMesa | 2,093 通过，13 项 CUDA 跳过 | 279 通过，另有 5 个子测试 | 2,372 通过 |
| CUDA 与 OSMesa | 2,106 通过，无跳过 | 279 通过，另有 5 个子测试 | 2,385 通过 |

两轮大部分用例重叠。CUDA 轮覆盖 CPU 轮跳过的 13 项，包括有限桌面、近场距离、搜索、证书和带载重试。两轮都有 robosuite 日志弃用警告，CUDA 轮还有 Numba 对小网格占用率的提示。

**模型接口**　对 1,471 条 LIBERO、25 条 Dynamic 和 846 条 RoboLab C 历史回复复核。2,323 条规范化语义一致，19 条双方都拒绝，差异为零。三组锁定的图像与请求校验通过。已展开并核对 230 组新旧任务配对的 460 条启动命令，包含 100 组 LIBERO、7 组 Dynamic 主样例、3 组压力测试和 120 组 RoboLab。项目订阅与 API 密钥均不可用，在线调用数为零。真实模型的时延、费用与完整基准成功率尚未测量。

## 四项架构实验

| 控制变量 | 实验和判据 | 复现入口 |
| --- | --- | --- |
| 只换环境标签 | 走真实启动入口，在解释器交接处提供相同的传感器和动作端口。比较模型所见内容、候选次序、锚点、证书、拒绝原因、执行意图与回执。测试还注册了一个第四环境 | [入口交叉回放](../tests/core/test_one_system.py) 和 [依赖边界](../tests/core/test_profiles_and_boundaries.py) |
| 只换运动或材料证据 | 静止、漂移、遮挡、重现、急停与恢复。追踪丢失时旧速度失效，停止后只有观测覆盖充分才能回到静态地图。两次看见同一帧不能算时间上的第二个样本 | [运动辨识](../tests/world/test_motion_evidence.py)、[相机运动](../tests/world/test_camera_motion.py)、[载荷归属](../tests/trace/test_load_evidence.py) |
| 只换执行设备 | 在原生 OSC 和关节位置指令上核对提交门、实测双指、受阻与释放。命令值、驱动延迟、可达性和控制步数由设备决定 | [逐拍准入](../tests/core/test_drive_admission.py)、[Panda](../tests/panda/test_shared_drive.py)、[DROID](../tests/droid/test_shared_drive.py)、[双指证书](../tests/trace/test_native_finger_guard.py) |
| 交叉改变等待和运动 | 同一模拟设备交叉测试暂停与受检保位、静止与可达运动。15 Hz 和 20 Hz 重采样，再加入无新信息的相机。检查是否需要拦截、预测到期、时序认证、同 ID 障碍变速和证书重验 | [交叉实验](../tests/core/test_one_system.py)、[发车前重验](../tests/trace/test_launch_update.py)、[逐拍扫描](../tests/trace/test_tick_motion.py) |

固定输入试验使用可控的传感器、时钟或执行器响应。[共享抓放测试](../tests/core/test_shared_grasp_intent.py) 将同一条队列送入两种实际驱动，检查零步拒绝、重试、开度受阻和遮挡后的释放。两套真实仿真器的场景、光照和硬件不同，真实回放用于检查端到端行为。架构试验中的标签不变性只要求在其他输入相同时成立。

### 分辨率与首次发现时间

在 [栅格化观测测试](../tests/core/test_one_system.py) 中，先以同一组 RGB-D 图绑定目标，0.2 秒开始匀速平移。相机处每个像素约 4 mm。分别在 15 和 20 Hz 下连续提交 2 秒受检动作。下表的时间以运动开始为零点，记录首次进入 `moving` 的时刻。关键帧统计只计这 2 秒内追踪器新增的外部相机采样。

| 速度 | 15 Hz 首次确认 | 20 Hz 首次确认 | 15 / 20 Hz 关键帧 |
| --- | ---: | ---: | ---: |
| 静止 | 无 | 无 | 10 / 10 |
| 5 mm/s | 1.267 s | 1.200 s | 17 / 15 |
| 20 mm/s | 0.400 s | 0.300 s | 11 / 10 |
| 60 mm/s | 0.200 s | 0.200 s | 10 / 10 |

两段静止序列均未误报，六段运动序列均在观测窗口内确认过运动。样本是确定性合成图，无法据此估算真实任务的误报率。5 mm/s 匀速移动时，第一次像素变化之前状态曾显示静止。观察到微小位移后，若连续帧投影不变，会根据刚才量化停留的时间延长观察，最多 1.2 秒。此时可以回到 `suspect` 短时预测，但在后续匀速运动中不把目标移回静态地图。实测代价是比静止样例多渲染 7 和 5 个外部视图。急停、遮挡和恢复另测，地图转换仍需有对应的当前占据证据。

### 表面历史开销

用 [SceneMap.add_surface](../src/reham/world/scene.py) 连续融合 24 次。第一组取 LIBERO 第 0、199、200 拍各两个相机的实测点云，按原顺序循环四遍。另两组为固定种子的合成点，分别测量每个坐标都变化和完全重复的情况。仅测融合调用，内存按表面历史数组的 `nbytes` 求和。以下是单次 CPU 诊断，耗时会受并行负载影响。

| 输入 | 最终采样格 | 第 6 → 24 次保留的实测点 | 最终历史数组 | 单次融合均值 |
| --- | ---: | ---: | ---: | ---: |
| 六份点云循环 | 36,524 | 40,091 → 40,091 | 1.7 MB | 23.7 ms |
| 固定格内各轴均匀扰动 ±0.2 mm | 4,991 | 29,946 → 119,784 | 4.4 MB | 31.1 ms |
| 完全重复坐标 | 4,995 | 4,995 → 4,995 | 0.2 MB | 6.9 ms |

反复采集的同一坐标只更新观测时间。新坐标可能是同格内的另一件物体，在取得反证前会保留。持续抖动组的第 24 次融合耗时 59.2 ms。长局的峰值内存和控制时延还需单独测量。

## 独立检出和回归

从源码目录执行。新检出时根据 [README](../README.md) 绑定两个 Python 环境、模拟器和分割权重。脚本不下载模型。完整回归包含 CPU 对照和 OSMesa。提供 GPU 后额外运行 CUDA 测试。

```bash
for profile in libero dynamic robolab; do
  python3 run.py "$profile" --check || exit 1
done
python3 scripts/test.py --mesa
python3 scripts/test.py --mesa --gpu 0
```

每局的 `policy_sha256` 由共享源码、协议和策略参数计算。环境适配代码、设备驱动与实际标定另存摘要。环境参数、图像和机械臂测量会改变决策，策略哈希相同只用于固定实现。回放对照和单步测试另行验证决策过程。测试细节见 [驱动和接触](DRIVES.md) 与 [TRACE](TRACE.md)。

### 如何读时延

两种驱动在同一个 [StepCommitGate](../src/reham/execution/steps.py) 计时。在 `events.jsonl` 中查找 `policy_end.gate_timing_ms`。各项为主动阶段内已收到回执且完成后检的逐拍墙钟时间，含受检等待，单位为毫秒。每拍先求和，再计算 P50 和 P95。拒绝且没有发出的命令、无人确认的末步和策略退出后的宿主动作不计入。时延只用于诊断。

| 字段 | 测量区间 |
| --- | --- |
| `admission` | 进入单步准入，直至准备提交实际原生命令 |
| `transport` | 调用设备提交接口，直至返回。包含模拟器推进，在官方宿主上还包含等待下一次调用的时间 |
| `postcheck` | 读取回执、更新实测载荷和运动证据、执行后检。需要关键帧时包含采样和处理 |
| `checks` | 同一拍的 `admission` 加 `postcheck` |
| `total` | 上述三个阶段之和。进入准入前的模型、搜索与命令生成另计 |

TRACE 的求解时间按规划请求统计。首次编译、模拟器冷启动、模型等待与宿主保位单独核对。固定回复下的 `model` 墙钟时间可能包含推进仿真的开销，不能用于估算 Astra 推理时延。旧对照没有相同的逐拍计时，不能从整局耗时反推其控制分位数。

## 六组固定回复仿真

六组都通过了[逐拍审计](VALIDATION.json)。共执行 4,155 步，含 1,213 步策略控制、40 步受检终止观察和 2,902 步官方宿主保位。4,153 步有完整后检，RoboLab 两局的最后一步均已执行，宿主没有再次调用策略，保留 `interrupted`。三个等待脚本按预期退出，三个抓放脚本按预期报告局部操作后阻塞。六局的官方任务成功字段均为假。

| 仿真 | 策略主动步 | 终止观察或宿主保位 | 固定回复数 | 脚本结果 |
| --- | ---: | ---: | ---: | --- |
| LIBERO 等待 | 1 | 10 | 2 | `finished` |
| Dynamic 等待 | 18 | 10 | 2 | `finished` |
| RoboLab 等待 | 1 | 1,799 | 2 | `finished` |
| LIBERO 抓放 | 478 | 10 | 3 | `blocked`，9/9 段 |
| Dynamic 抓放 | 468 | 10 | 3 | `blocked`，10/10 段 |
| RoboLab 抓放 | 247 | 1,103 | 4 | `blocked`，8/8 段 |

| 抓放 | 闭合首拍 | 确认持有 | 开爪首拍 | 确认分离 | 主动撤手结束 | SAM 调用 | TRACE 执行 / 请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO | 190 | 198 | 402 | 419 | 478 | 4 | 2 / 4 |
| Dynamic | 142 | 152 | 391 | 408 | 464 | 4 | 1 / 1 |
| RoboLab | 74 | 128 | 198 | 205 | 247 | 6 | 2 / 2 |

Dynamic 等待脚本的 18 步中有 8 步模型补偿、9 步感知补偿和 1 步主动等待。抓放脚本的 468 步中有 76 步补偿，分为模型 12 步、感知 24 步、规划 39 步、认证 1 步。两组 Panda 抓放的场景碰撞记录都为空。RoboLab 的碰撞字段和 Panda 评分口径不同，此处未计入无碰撞成功率。

### 抓放时延

按每个环境各一局统计。时延列单位为毫秒，成对数值是 P50 / P95。这里的关键帧为主动阶段追踪器采样，初始观测、模型调用和整局耗时不能由逐拍耗时相加得到。

| 环境 | 预热 | TRACE 求解 | 逐拍检查 | 逐拍含传输 | 关键帧 / 最大间隔 | 策略耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO | 920 | 408.7 / 781.9 | 9.2 / 350.4 | 53.8 / 396.2 | 93 / 0.4 s | 74.0 s |
| Dynamic | 882 | 295.1 / 295.1 | 38.3 / 660.3 | 56.5 / 678.3 | 122 / 0.2 s | 106.5 s |
| RoboLab | 8,306 | 557.6 / 558.8 | 10.5 / 197.7 | 260.1 / 445.6 | 44 / 0.4 s | 116.0 s |

实际控制与采样可能超过 15 或 20 Hz 的单拍时间，尤其在需要渲染和处理关键帧时。仿真时钟和墙钟分开记录。Dynamic 仅有一个求解请求，两个分位数来自同一次调用。RoboLab 的预热任务在预算内未找到路径，随后两次实际转运均已获证。冷启动、参考后端和实测 CUDA 范围详见 [TRACE](TRACE.md)。

### 复现仿真

从仓库根目录选择一个新输出目录和空闲的 GPU。调度器只用本地固定回复，关闭模型下载。每个作业独占自己的日志，已有结果不会被覆盖。

```bash
OUT="$PWD/runs/one_system/check"
python3 scripts/validate_one_system.py "$OUT" --dry-run --gpu 0
python3 scripts/validate_one_system.py "$OUT" --run --gpu 0
python3 scripts/validate_one_system.py "$OUT"
```

需要分卡时给 `--run` 增加 `--profile libero|dynamic|robolab` 或 `--case wait|manipulation`，每次选择互不重叠的作业。子集输出带 `partial` 标记。最后一条命令检查全部六局，需在生成这些日志的同一份源码上执行。实际命令、输入文件和初始化参数由 [矩阵](../scripts/validate_one_system.py) 定义。

| 环境 | [等待一拍并请求完成](../tests/fixtures/one_system/wait.jsonl) | 局部抓放脚本 | 计时 |
| --- | --- | --- | --- |
| LIBERO | t00，episode 0 | [t01，episode 1](../tests/fixtures/manipulation/libero_cheese.jsonl)，把盒子移到旁边的空桌面 | 模型等待暂停物理时间 |
| Dynamic | belt_pick，初态 0 | [belt_place，初态 0](../tests/fixtures/manipulation/dynamic_seated.jsonl)，抓住木块，移到绿色支承面另一处并释放 | 每次模型回复模拟 0.2 秒，感知、规划等按实测时间补偿 |
| RoboLab | JugsOnShelfTask | [BlockStackingOrderAgnosticTask](../tests/fixtures/manipulation/robolab.jsonl)，抓取红块放到蓝块上 | 官方宿主逐拍调用，seed 0，默认指令 |

等待脚本的 `finished` 表示策略按要求退出。抓放脚本明确在一次转移后返回 `blocked`。三条抓放都应有实际 SAM 调用和 TRACE 轨迹，每个脚本动作逐段成功。审计检查闭合回执、实测持物、夹持期间的关节运动、开爪回执、后续曝光证明分离和主动撤手。自动退避、只变开度或末条脚本自行声明完成均不计入。Dynamic 还单独核对仿真侧双指接触、物理抬升和释放。仿真器的真值只供评测。

Panda 终止时另有 10 步受检观测。RoboLab 区分策略动作与宿主继续执行的保位。最后一次动作已执行但没有下一次观测时，保留 `interrupted` 和空实测值，单独统计。所有模型窗口、原生动作、补偿时间、策略终点与日志的步数应对齐。两次动态运行的步数可以因实测计算时间而不同。

如果完成复核的保位已触发停止，Panda 在接管时写入 `terminal_settle_stop`，附上原始策略状态、实际拒绝原因和 `attempted=false`。此时终止阶段没有发出命令。已有完整保护停机记录且原因一致时不重复报告。若拒绝发生在终止窗口内，准入失败不计步，执行后检查失败只计物理步。见[终止时序回归](../tests/panda/test_terminal_latch.py)。

在额外的移动投放试验中，首次完成请求有时会触发一次为相机让出视野的竖直退让。审核要求它发生在第 2 轮完成答复之后及复核保位之前，始终开爪，步数、结果、高度变化和反馈与实发命令一致。退让不能替代脚本内主动撤手。若在未找到制动动作时停止，须核对评测器终点、末次命令、制动状态和经手部标定转换的实测位姿。因等待不安全停止、更早的动作段停止、终止保位被拒绝，分别按实际发生的阶段保留为失败。

### 与迁移前的局部抓放对照

两组对照都使用 `e8c27b9` 和同一初态、相同含义的固定动作。按测量、动作和检查点归一化后，LIBERO 的 3 轮、RoboLab 的 4 轮输入都一致。两组新旧运行都只完成一次局部转移。初帧的渲染有微小差异，不能把这些对照当作逐像素相同的回放。

| 对照 | 旧策略主动步 | 统一策略主动步 | 变化位置 |
| --- | ---: | ---: | --- |
| LIBERO 盒子 | 337 | 478 | 两段 TRACE 分别从 35、34 步增至 121、92 步，闭爪从 12 步缩至 9 步，其余动作步数一致 |
| RoboLab 叠块 | 236 | 247 | 前 128 步命令完全一致，第 130 步首次出现超过 1e−10 的差异。第 5、6 段分别从 28、30 步增至 37、32 步 |

LIBERO 外部首帧的通道平均绝对差为 0.869，取值范围为 0 到 255。第一段路径长从 290.88 变为 292.47 mm，第二段从 165.72 变为 214.94 mm。规划轨迹的最高平移速度从 0.364、0.199 m/s 降至两段均为 0.050 m/s。两侧采用同一手臂慢速参考距离 20.1 mm，包括 10 mm 余量、5 mm 感知裕度和 5.1 mm 低速跟踪裕度。将保存的轨迹投回各自的栅格快照，计入未知区后低于该值的采样点由 0/69 变为 213/213。仅按实测占据计算，新两段的手臂最小净空分别为 58.5 和 50.4 mm。这项诊断只复原了栅格，未复原完整近场点云。结果与[手臂在未知区减速的规则](../src/reham/execution/trace_arm.py)相符，不能据此将未知区改判为空闲。

RoboLab 记录的初始关节和所有刚体初始位置姿态数组一致，左、右、腕部首帧的通道平均绝对差分别为 0.177、0.172、0.443。事后读取官方 HDF5，红块最高抬升 111.58 mm，撤手时红块中心比蓝块高 46.80 mm，水平相差 5.82 mm。后续保位时红块中心最大漂移 0.019 mm。两次的单局原始进度均为 0.33，官方均未成功。这些坐标只用于评测。

### DROID 实测关节核对

RoboLab 的默认本体观测提供七个臂关节和一个夹爪驱动角。策略根据驱动角和标定曲线得到两个等效滑块位置，共 9 维。仿真器另将五个从动关节保存在官方日志。用 [独立审计脚本](../scripts/audit_droid_encoders.py) 读取完整 13 维状态，按宿主日志和几何资产中的关节名重排，检查原生命令、回执、FK 和指垫间距。此脚本在策略运行结束后使用。不能用事后记录补齐策略缺失的回执。

```bash
.venv-droid/bin/python scripts/audit_droid_encoders.py "$OUT"
```

两局共核对 3,150 个官方动作和 3,148 个在线反馈，逐元素一致。第 87 拍的间距差最大，驱动角推算为 47.431 mm，按实际连杆和 CAD 指垫顶点计算为 47.725 mm。持有期间第 128 至 197 拍的间距绝对误差 P50 为 0.266 mm，P95 为 0.271 mm。最大从动角误差为 7.719 mrad。这里比较的是两种几何描述，单次试验不能为其他物体提供通用误差上界。

### DROID 可选编译后端

本机 DROID 环境的 Numba 0.64.0 在导入时找不到 coverage 7.4.4 的 `coverage.types.Tracer`。默认运行用参考近场和参考运动学，同时仍使用 GPU 分割和 Torch 搜索。独立覆盖目录中安装 coverage 7.11.3 后，重新对两局的 13 维序列计算编译版与参考版 FK，旋转和位置分量的最大绝对差为 5.56e−16 以内。该环境另跑 DROID 和运动学测试，285 项和 5 个子测试通过。因没有 robosuite 跳过的 6 个 Panda 用例在 Panda 环境中已覆盖。

[DROID 对照记录](DROID_AUDIT.json) 同时保存默认后端与启用编译后端后的叠块复跑结果。两轮均在同一张 GPU 上完成，`gpu_near` 分别为假和真。1,350 条原生命令、1,350 组关节预测、1,349 条实测反馈逐元素一致，所有动作阶段、候选、回执和评分一致。内部参考姿态最大差 1.89e−15 rad。腕相机初始旋转矩阵有两个分量不同，最大差 5.56e−17，因此完整标定摘要不同。各组件标定摘要及其他几何字段一致。

| 叠块运行 | 预热时间 | TRACE 求解 P50 / P95 | 策略墙钟 | 整局墙钟 |
| --- | ---: | ---: | ---: | ---: |
| 默认环境 | 8.31 s | 557.6 / 558.8 ms | 116.01 s | 415.72 s |
| 编译运动学和 CUDA 近场 | 29.44 s | 224.1 / 238.3 ms | 139.96 s | 440.61 s |

两轮的预热求解都遇到预算上限，实际转运都为 2 次请求、2 次获证。此处每种环境只有一局，且有其他作业并行。不能据此推断完整基准的速度变化。

如果遇到同一依赖冲突，可在 Bash 中用独立目录复核。验证脚本会清理继承的 `PYTHONPATH`，因此把覆盖路径只加到 DROID 解释器启动时。此命令不会写入原 Python 环境。

```bash
export REHAM_TEST_LIB=$(mktemp -d)
export REHAM_DROID_BASE="$PWD/.venv-droid/bin/python"
uv pip install --no-deps --python "$REHAM_DROID_BASE" --target "$REHAM_TEST_LIB/lib" coverage==7.11.3
cat > "$REHAM_TEST_LIB/python" <<'SH'
#!/bin/sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$REHAM_TEST_LIB/lib"
exec "$REHAM_DROID_BASE" "$@"
SH
chmod +x "$REHAM_TEST_LIB/python"
export REHAM_DROID_PYTHON="$REHAM_TEST_LIB/python"
python3 run.py robolab --check
"$REHAM_DROID_PYTHON" scripts/audit_droid_encoders.py "$OUT"
python3 scripts/validate_one_system.py "${OUT}_compiled" --run --gpu 0 --case manipulation --profile robolab
unset REHAM_DROID_PYTHON REHAM_DROID_BASE REHAM_TEST_LIB
```

## Dynamic 固定回复配对

在保留迁移前提交的 Git 仓库中执行以下命令。若使用源码归档，`OLD` 可直接指向另行准备的旧检出目录。两个目录都需绑定运行依赖。脚本核对旧目录的源码摘要、各自实际运行构建、动作语义、逐拍原生命令和模拟器记录，拒绝新旧结果互换。旧版缺少部分新协议的证据项，结果中单独标出。

```bash
OLD=$(mktemp -d)
git archive e8c27b9 | tar -x -C "$OLD"
python3 "$OLD/scripts/link_runtime.py" --from-checkout "$PWD"
PAIRS="$PWD/runs/one_system/comparison"
python3 scripts/compare_dynamic.py "$PAIRS" --previous "$OLD" --current "$PWD" \
  --trace-budget-ms 10000 --gpu 0 --run
python3 scripts/compare_dynamic.py "$PAIRS" --previous "$OLD" --current "$PWD" \
  --trace-budget-ms 10000
```

[配对脚本](../scripts/compare_dynamic.py) 对同一个初态依次启动两套程序，相邻配对轮换先后。可用 `--case` 选择互不重叠的样例并行运行。以 [Dynamic 队列](../suites/reham_dyna/) 为基础，只规范视图名称，两侧各追加一次可选完成复核。每局最多 3 次回复，实测感知与规划时间进入仿真补偿。CE3 的障碍从重置时起就运动，模型等待设为 0 秒，其他样例为 4 秒。两个版本的名义求解上限同为 10 秒，旧实现按请求计时，新实现将初次搜索、种子和重试计入同一转运。即使使用同卡同回复，不同耗时也会带来不同的物理状态。

### 单次配对结果

[10 组完整记录](DYNAMIC_PAIRS.json)中，7 个主样例两侧均为 0/7 严格成功，3 个压力测试两侧均为 3/3。两组都没有配对得失。两侧各 10 局均无评测器记录的场景碰撞。固定回复会在执行失败后继续声明完成，`finished` 只代表策略终点。严格结果使用独立评测器和终止观察核对。

下表括号为首个失败动作段结束时的物理步。若失败前没有动作段返回，列出策略停止状态。调用数和物理步按旧 / 新列出。最后两列仅为统一策略的 P50 / P95，单位为毫秒。逐拍时间含传输。

| 样例 | 旧结果或首个失败原因 | 统一结果或首个失败原因 | 调用 | 物理步 | 求解 | 逐拍 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| belt_pick_init0 | interaction_window (1146) | certificate_deadline (532) | 2 / 3 | 1236 / 824 | 162.82 / 265.73 | 51.6 / 522.6 |
| belt_pick_init1 | interaction_window (1094) | expired_prediction (148) | 2 / 2 | 1184 / 238 | 239.77 / 239.77 | 49.9 / 406.6 |
| belt_pick_init2 | unsafe_to_wait | unsafe_to_wait | 1 / 1 | 95 / 95 | — | 53.4 / 585.0 |
| belt_place_init0 | unsafe_to_wait | certificate_deadline (1387) | 1 / 3 | 608 / 1597 | 254.47 / 1549.83 | 49.9 / 617.6 |
| belt_place_init1 | unsafe_to_wait | certificate_deadline (801) | 1 / 3 | 848 / 1011 | 340.60 / 1549.52 | 48.8 / 555.4 |
| belt_place_init2 | unsafe_to_wait | dynamic_obstacle_clearance (115) | 1 / 1 | 120 / 115 | — | 154.8 / 765.2 |
| turntable_slot_init0 | dynamic_obstacle_clearance (216) | obstacle_clearance (262) | 2 / 2 | 306 / 262 | 243.27 / 243.27 | 44.2 / 350.5 |
| ce1_move_stop_reach_init0 | 严格成功 | 严格成功 | 2 / 2 | 257 / 270 | 208.17 / 208.17 | 48.2 / 128.7 |
| ce2_midflight | 严格成功 | 严格成功 | 2 / 2 | 301 / 501 | 198.46 / 277.41 | 31.9 / 93.8 |
| ce3_elbow_crossing | 严格成功 | 严格成功 | 2 / 2 | 71 / 152 | 259.15 / 1284.48 | 22.2 / 68.3 |

七个主样例共 4,397 / 4,142 步，10 / 15 次回复。旧侧 96 次求解的 P50 / P95 为 151.47 / 941.15 ms，新侧 17 次为 243.27 / 1,728.48 ms。两侧对 `belt_place` 初态 0、1 均有双指接触和真实抬升，未能在这两局中完成移动投放。转台上统一策略达到双指接触，随后因净空不足停止，未抬升。丢失预测或保位不安全时，不为重试放宽净空。

压力测试的物理步数为 629 / 923。CE3 两侧实际发车在 1.35 和 4.10 秒，均已错过最早的交叉。单独用[固定真实轨迹](../tests/trace/test_ce3_replay.py)重放新版 60 个采样点。把发车时间改为零，第 15 个索引处的手臂净空为 21.70 mm，低于要求的 23.43 mm。发车延迟 0.7 秒仍拒绝，延迟 0.8 秒通过。障碍真值只进入这项离线反例。实际跑通 CE3 本身不能证明系统主动避开了交叉。

### 相同初态的重复配对

用上述配对命令加 `--case belt_place_init0`，换独立输出目录补跑四组。加上主表中的第 1 卡，共 5 对、10 局，均无场景碰撞。每一对采用同一张 RTX 4090，先运行统一策略。补跑作业分卡并发，实测求解和观测耗时继续进入物理时钟。[完整重复记录](DYNAMIC_REPEATS.json)包含逐局补偿、实测持物、终止和失败原因。

| GPU | 旧结果或首次失败 | 统一结果或首次失败 | 物理步，旧 / 新 | 策略耗时秒，旧 / 新 |
| --- | --- | --- | ---: | ---: |
| 1，主表 | unsafe_to_wait | certificate_deadline | 608 / 1597 | 130.6 / 315.7 |
| 0 | tube_exit | 严格成功，交接误差 2.99 mm | 1639 / 991 | 387.7 / 206.7 |
| 2 | tube_exit | certificate_deadline | 791 / 1296 | 163.6 / 267.8 |
| 4 | unsafe_to_wait | 严格成功，交接误差 2.52 mm | 1602 / 1499 | 371.0 / 297.9 |
| 5 | unsafe_to_wait | interaction_window | 1012 / 1638 | 240.0 / 323.1 |

旧实现严格成功 0/5，统一策略 2/5，两次得分增加、三次共同失败。在两个成功样例中逐段核对了 9 段动作、移动交接、观测分离、撤手、40 步复核保位和 10 步合格终止观察。五局中策略墙钟的中位数从 240.0 秒增加到 297.9 秒，回复数从 7 增至 15。所有对照都在同一初态，样本量小，无法据此推断其他初态或真实模型下的总体收益。

### 移动投放复核

另用 [移动投放队列](../tests/fixtures/manipulation/dynamic_review.jsonl) 检查完整的移动交接、开爪、撤手和复核。这组额外试验只跑初态 0，与上述配对分开报告。

```bash
EXTRA="$PWD/runs/one_system/moving"
python3 run.py dynamic --task belt_place --init 0 --gpu 0 \
  --sim-model-latency 4 --trace-dump-snapshots \
  --replay-responses tests/fixtures/manipulation/dynamic_review.jsonl --out "$EXTRA"
python3 scripts/validate_one_system.py --moving-review "$EXTRA"
```

### 移动投放复核的五次重复

使用相同的初态、3 条回复、4 秒模拟模型时延和 10 秒 TRACE 上限，分别在 5 张 RTX 4090 上运行一次。[五份逐局记录](MOVING_REVIEW.json)共包含 5,231 步。3 次达到严格成功，2 次在抬升后交接未获证，均保留为失败。5 次均无场景碰撞，逐拍回执和 10 步终止观察完整。该组只覆盖一个固定初态。

| GPU | 交接拍及位置误差 | 规划补偿步数 | 总步数 | 终点 |
| --- | --- | ---: | ---: | --- |
| 0 | 第 581 拍，3.49 mm | 117 | 1,004 | 严格成功 |
| 2 | 第 570 拍预演拒绝 | 247 | 902 | 第 692 拍证书到期，未确认完成 |
| 4 | 第 911、1,072 拍预演拒绝 | 166 | 1,327 | 第 1,117 拍证书到期，未确认完成 |
| 5 | 第 583 拍，8.08 mm | 119 | 1,001 | 严格成功 |
| 6 | 第 579 拍，3.02 mm | 122 | 997 | 严格成功 |

第 2 卡的预演中手指对实测静态表面的净空为 3.958 mm，要求 5 mm。第 4 卡两次预演的载荷和手指对移动障碍的净空分别为 6.990 和 4.699 mm，要求 7 mm。保留原净空限制，未把预演失败记为实际碰撞。三个成功样例均有实际移动交接、开爪、观测分离、主动撤手、40 步复核保位和后续有效曝光。末 10 步相对支撑的位置变化范围均小于 0.007 mm。

这组输入与动态配对中 `belt_place_init0` 的前两轮一致，仅第三轮完成回复的说明文字有差异。不同作业的计算和等待改变了采样时刻，无法从这些重复中分离出某一项延迟的因果效应。

## 完整任务清单

[在线配对清单生成器](../scripts/evaluation_plan.py) 使用相同的 Dynamic 任务表、[LIBERO 初态](M0_INPUTS.json) 和 [RoboLab 名单](ROBO_TASKS.json)。执行下列命令只生成计划。每个作业的 `dry_run_argv` 只展开启动参数，`live_argv` 会启动仿真和真实模型。清单同时记录两侧源码摘要、模型、服务档位、评测限制和输出目录。

```bash
python3 scripts/evaluation_plan.py --dry-run --gpu 0 --previous "$OLD" --current "$PWD" \
  --out-root "$PWD/runs/one_system/live" --output "$PWD/runs/one_system/plan.json"
```

## 任务效果的范围

局部抓放与移动箱拦截分开记录，更多正反例见 [Panda 抓放实验](MANIPULATION.md)。三组固定回复不具备根据新反馈改写动作的能力。完整任务评估应使用相同模型、推理档位、初始化和预算，在 LIBERO10-Collision 上报告无碰撞成功率，在 Dynamic 上报告严格成功率，在 RoboLab 上分别报告官方成功率和 Score(total)。局部动作的物理确认、策略退出状态与单任务分数均不能替代这些指标。
