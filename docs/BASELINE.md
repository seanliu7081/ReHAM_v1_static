# ReHAM v1 的 M0 对照记录和 M2 协议报告

**离线结论**　旧版 v1 解析器与统一解析器对 2,342 份历史回复的接受或拒绝判定相同。2,323 份执行字段一致，另 19 份两边都拒绝。锁定的三组观测已通过两种解析器和 RGB 校验。检查时项目订阅与 API 凭据均不可用，真实请求为 0 次。模型延迟和在线任务效果仍待测量。

## M0 固定对照

[完整任务、初始化、源码和证据文件索引](M0_INPUTS.json) 记录本次对照范围。下表区分历史数据生产版本和迁移前用来运行对照的 v1。

| 来源 | 源码标识 | 选取范围 |
|---|---|---|
| Fast | 冻结评测的 `cohort.json` 指定 `40121bdeb37e38ff9d094c42c2fecf109b18741e`，Libero10-Collision 为 `9225d77bb53d17751581d8196d4b8db939b3ac35`。记录结果后的工作区 HEAD 为 `1eee05ba85fbe8f54c4836dbfbe95ab007e3341c` | `v3_p22_gpu`，t00–t09 各 episode 0–9，100 个既定初态。MuJoCo 构造 seed 7，实际初态由指定 episode 决定 |
| Dyna | `c0c49296691f9eecb41484a0290c65890c853a3f`。依据 Stage C 的 `manifest.json`，P0+P1+P2 构建为 `386efef6aa673df7`，本次移动样例关闭可选局部重认证 | `belt_pick`，init 0，构造 seed 7，倍率 1。历史协议对照含该任务 baseline、P0、P0+P1、P0+P1+P2、增加局部重认证的五组记录，分别保留提交和构建号 |
| RoboLab C | `5f476d5b87aaf194e529b805cfc941add8d0cec1` 上有工作区修改，三个 C 目录的 `src_manifest.md5` 一致，126 个文件全部匹配本地源文件 | `reg-C` 的 24 个任务用 seed 0，`val13-C` 和 `val29-C` 各 6 个任务分别用 seed 13、29，后两组初始化噪声为 `[0.02, 0.0]`，均为 default 指令。仅取 C |
| 迁移前 v1 | `e8c27b933e8427cbc830c73b18b79ab6c376bf02`。`.cache/one/baseline` 的 246 个 Git 文件已逐个匹配该提交 | 用于固定回复仿真、旧格式解析器、启动参数和测试参考。实现仍属同一个 v1 仓库 |

C 的特性为 F0–F5、P1、P2、T1、F7、F8、F9。36 局历史记录和 1 局 v1 固定回复的事件头全部匹配参数 SHA-256 `698630dabbebf939c6da0b70392cef246be7bfd6f66188efd931940a5e62e917`。`src_manifest.md5` 的 SHA-256 为 `c9dfc26a695294b5bed1ad92065f782f69ec84bfcbe1dfe9feefe51ec144bf54`。这两个摘要分别锁定参数与文件清单，单独的 Git 提交号无法还原 C 的工作区改动。

### 原始资料与校验

本地 `runs/one_system/m0/` 中有 C 的 126 个源文件快照 `robolab-C-source.tar.gz`、`manifest.json` 及三份逐文件 SHA-256 清单。清单共 10,673 项，覆盖 Fast 6,210 项、Dyna 136 项、RoboLab 4,327 项，已逐项复验。历史原始请求、PNG、回复、事件、步骤等仍保留在源目录。清单从三个历史目录中收录已有字段，同时记录三个迁移前 v1 仿真目录及回放回复。仓库保留[摘要和任务索引](M0_INPUTS.json)，未把这些本地数据、虚拟环境或凭据写入源码。

在 `ReHAM_v1` 根目录运行下列命令。`.cache/one/baseline` 需要上述 v1 提交的检出，仿真还需要对应依赖和资产。生成新快照时选空目录，已有快照会被保留。

```bash
export PYTHONPATH=src
PY=.venv-panda/bin/python
"$PY" -B -m reham.offline.freeze --out runs/one_system/m0_repeat
cmp docs/M0_INPUTS.json runs/one_system/m0_repeat/manifest.json
(cd .. && for p in libero dynamic robolab; do
  sha256sum --check --strict --quiet "ReHAM_v1/runs/one_system/m0/$p.sha256" || exit 1
done)
```

### 迁移前 v1 的仿真参考

三局均用 `wait 1` 后提交完成请求。RoboLab C 多一条完成回复供静置复核。三局都由既有回放文件提供全部回复，没有在线调用，没有目标操作成功。以下数值记录既有仿真的控制流程。

| 任务与时钟 | 迁移前 v1 观测 | 解释 |
|---|---|---|
| LIBERO t00，episode 0，20 Hz，模型等待时暂停 | 2 条回复，11 拍回执，0 未决，10 拍标为未守卫 | 第 1 拍完成 wait，结束后重复最后控制 10 拍。未守卫是应修复的历史缺陷 |
| Dyna belt_pick，init 0，20 Hz，倍率 1 | 2 条回复，33 拍回执，0 未决，0 未守卫 | 固定模型时延每次 0.2 秒，共推进 8 拍，实测感知补偿 14 拍，wait 1 拍，末尾检查 10 拍。硬件或调度变化可改变感知补偿数 |
| RoboLab JugsOnShelfTask，seed 0，15 Hz，宿主锁步 | 3 条回复，策略 31 拍均已确认，环境总计 1,800 拍 | 第 1 拍后要求完成，静置 30 拍，复核后策略退出。其余 1,769 拍归宿主生命周期。官方任务结果为 false |

原输出在 `runs/one_system/baseline/{libero,dynamic,robolab}`。Panda 的 `summary.json`、`steps.jsonl`、`step_audit.jsonl` 与事件可互相核对。RoboLab 的 `episode_results.jsonl`、`run_0.hdf5` 和 `reham_ep0/events.jsonl` 记录宿主与策略。回放只触发等待与完成，无法覆盖规划请求、移动接触、抓持或释放。旧版 Panda 仅留起始外部 RGB，无法从这两局还原完整双目深度。另附独立历史样例供提示词比较。

以下是等价复跑入口。参数已走过 `--dry-run` 校验。选择可用设备后执行，输出单独存放。`--gpu` 采用物理 PCI 顺序，Isaac Lab 的 `cuda:0` 是当前进程可见的逻辑设备。

```bash
OLD="$PWD/.cache/one/baseline"
OUT="$PWD/runs/one_system/repeat"
FIX="$PWD/tests/fixtures/one_system"
python3 "$OLD/run.py" libero --task t00 --episode 0 --gpu 6 \
  --replay-responses "$FIX/wait.jsonl" --out "$OUT/libero"
python3 "$OLD/run.py" dynamic --task belt_pick --init 0 --gpu 6 --sim-model-latency 0.2 \
  --replay-responses "$FIX/wait.jsonl" --out "$OUT/dynamic"
python3 "$OLD/run.py" robolab --task JugsOnShelfTask --device cuda:0 --seed 0 --video-mode none \
  --replay-responses "$FIX/wait_legacy.jsonl" --output-folder-name "$OUT/robolab"
```

旧版 v1 的 `scripts/test.py` 记录在 `.cache/one/baseline_panda.log` 和 `.cache/one/baseline_droid.log`。Panda 401 通过、4 个 CUDA 用例跳过、3 条警告，DROID 232 通过，另 5 个子测试通过。Panda 组含共享 core、world、trace 和 Mesa 仿真。

### 如何定位第一处分歧

| 归类 | 按顺序核对的字段 | 保留或修复 |
|---|---|---|
| 输入 | 任务、种子、初态、图像摘要、裁剪、K、T_wc、手部标定、q、曝光和预算 | 保留合法传感差异。初态或图像不一致时先排查配对 |
| 协议 | 指令及 schema 摘要、原始回复、测量请求、帧号、候选原序、检查点和历史 | 保留双视图和三视图原有能力。旧回复只离线转换，按规范化语义比对 |
| 估计 | 实测深度、材料归属、运动证据、锚点有效期、持物和释放状态 | 保留遮挡时的未知占据。修复固定 20 Hz 换算、重复视图或不同步曝光互证 |
| 规划 | 起止状态、目标、候选、种子、证书及生效时刻、时空碰撞见证 | 保留准入和拒绝原因。缺少请求或快照时单列未覆盖项 |
| 控制 | 原候选号、执行相位、命令、物理拍、步后回执与补偿拆账 | 拒绝应为零提交。修复尾部无守卫重复和重复计时，保留 Dyna 末步检查 |
| 评分 | 策略终止、宿主完成、稳定窗口、官方原始结果和违规字段 | 分别报告任务成绩、碰撞和时间。避免用策略完成或等待回放替代官方成绩 |

## M2 历史协议与观测配对

`reham.offline.audit` 在独立 Python 解释器载入迁移前 v1 的解析器，再将同一回复离线转换给当前唯一解析器和 `ActionBatch`。比对状态、原因、测量、地图、段和候选，归一化历史缺省字段及新增只读标志。枚举及索引要求一致，浮点绝对误差上限 1e-12。图像完备列检查所引用文件是否存在，逐像素检查只针对下节的三个锁定样例。

| 资料 | 局数 | 回复 | 字段相同 | 共同拒绝 | 分歧 | 图像完备 |
|---|---:|---:|---:|---:|---:|---:|
| Fast P2.2 | 100 | 1,471 | 1,452 | 19 | 0 | 1,471 |
| Dyna 五组 | 5 | 25 | 25 | 0 | 0 | 25 |
| RoboLab C | 36 | 846 | 846 | 0 | 0 | 846 |
| 合计 | 141 | 2,342 | 2,323 | 19 | 0 | 2,342 |

三组共用[动作解析器](../src/reham/agent/actions.py)，C 的 33 处检查点对象与动作对象各自保留了原名。这里只能证明历史回复的可表达性，无法推断模型在新提示下的输出概率、修复率或执行成功率。

中途将开爪候选的 `max_steps` 由 16 改为 24，引入了 527 条字段差异。对照发现[控制循环](../src/reham/execution/servo.py) 只对 `wait` 直接按该字段计步。LIBERO t01 第 1 号初态的固定回复中，旧版和改为 24 后的第二轮第 3 段都执行了 18 个开爪步。RoboLab 叠块则都用了 8 拍。现已恢复历史字段 16，开爪和闭合按实测收敛、保护和独立的物理时限退出。具体依据见[驱动说明](DRIVES.md)。

严格复核的原始输出在 `runs/one_system/m2/final/`。三组输入摘要与首次比对一致，任一字段分歧均使审计返回非零退出码。

```bash
export PYTHONPATH=src
PY=.venv-panda/bin/python
F=../agentic_trace_fast/runs/v3_p22_gpu_libero10_full_20261206T153211Z
D=../ReHAM_dyna_exec_fix/runs/p1_p2/stage_c/belt_pick
R=../ReHAM_Robolab/runs/wrist_paired_v1
"$PY" -B -m reham.offline.audit --format p22 "$F"
"$PY" -B -m reham.offline.audit --format p22 "$D"
"$PY" -B -m reham.offline.audit --format three-view "$R"/*-C
```

### 配对设计和未完成项

[锁定输入](M2_INPUTS.json) 记录三个历史样例的观测、相机像素、新旧完整请求和当前协议摘要。按场景选取样例，没有按耗时排序。前两组取第 1 次请求，第三组取第 6 次请求以覆盖已有操作历史和停滞纠错。

| 样例 | 帧 | 图像 | 旧回复转入新解析器 | 历史输入 / 输出 / 推理 token | 历史首段文字 / 完整耗时 |
|---|---:|---:|---|---|---|
| t00 ep000 首次观察 | 0 | 2 | 2 个测量、4 段动作 | 3852 / 168 / 32 | 4.28 / 7.13 秒 |
| belt_pick P0+P1+P2 首次观察 | 0 | 2 | 2 个测量、1 段动作 | 3913 / 133 / 35 | 3.52 / 6.20 秒 |
| SauceBottlesCrateTask，seed 29，segment_stall | 332 | 3 | 0 个测量、2 段动作 | 8897 / 186 / 0 | 2.10 / 6.75 秒 |

从原 `.request.json` 读取任务、反馈、手部关系、相机、关节与历史，读取同目录 PNG，并从 `events.jsonl` 取手到站点的旋转。新侧通过生产 `AgentProtocol` 重新编码，再解码比对全部 7 张 RGB 的像素摘要。原记录未保留深度数组，仅用归档的栅格、内参和坐标变换生成模型输入。这里的有效动作数指解析后通过语法和引用校验的动作段，未做实物可达性、几何测量或抓放验证。

```bash
C="$R/val29-C/slots/SauceBottlesCrateTask/SauceBottlesCrateTask/reham_ep0"
samples=(--static "$F"/test/t00/ep000/model/01*.response.json
         --moving "$D"/p0_p1_p2/model/01*.response.json
         --correction "$C"/model/06*.response.json)
"$PY" -B -m reham.offline.paired "${samples[@]}"
"$PY" -B -m reham.offline.trial "${samples[@]}"
```

`runs/one_system/m2/check.json` 的结果为 `locked_inputs_match=true`、`subscription_ready=false`、`live_calls=0`。默认使用已有的项目订阅。用 `--auth api_key` 可显式改用 `OPENAI_API_KEY`，同一组配对始终使用选定的凭据来源。检查时没有这项环境变量，也没有有效的项目授权。固定回复入口不会回退到在线请求。

具备项目授权时，下面的第一条命令会发出最多六次真实推理请求。限定同一 `gpt-6.2-astra`、`high`、`default`，每对各一次，顺序为静态旧→新、移动新→旧、纠错旧→新。禁用重试，校验输入与归档队列后才发送。每个样例返回测量、完成或无效回复时，记录首个可执行队列成本为缺失。此设计无法测出多轮返修成本。导入多次调用的计时记录时按到首个有效队列为止累加。

```bash
"$PY" -B -m reham.offline.trial "${samples[@]}" --send-six
"$PY" -B -m reham.offline.paired "${samples[@]}" --timings runs/one_system/m2/live/timings.json
```

时钟回放以 `floor(累计请求秒数 × 物理倍率 / 控制周期)` 计算，暂停期间为零。20 Hz、倍率 1 时，每多等 1 秒约多推进 20 拍。只有提供独立观测的 `window_s` 才能检验错过窗口。当前无配对耗时、有效队列成本差、实测额外拍数或可验证的拦截窗口，无法判定新协议速度。若出现任何语义分歧或测得累计等待开销增加超过 20%，优先逐条解释。这个比例仅用于排查回归，三对样例无法支持任务成绩或统计优劣的结论。
