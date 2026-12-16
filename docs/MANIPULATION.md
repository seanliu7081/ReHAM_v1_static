# Panda 固定回复抓放复验

> 本文保留历史实现与实验记录。Static v1 请参阅[当前架构](ARCHITECTURE.md)和[离线验证](../runs/static_v1/OFFLINE_CHECK.md)。

当前验收用例、统一入口与结果汇总见 [验收矩阵](VALIDATION.md)。本文保留排查过程中其他输入和中间实现的结果，便于定位拒绝的第一拍。

## 当前局部抓放的选择依据

| 固定输入 | 观测与人工动作 | 验证内容 |
| --- | --- | --- |
| [LIBERO 盒子](../tests/fixtures/manipulation/libero_cheese.jsonl) | t01 第 1 集。沿用历史首轮中腕图测量、夹取盒子和抬升 70 mm 的意图。第二轮人工指定空桌面上方的转运目标 (25, −245, 516) mm，下降 70 mm、开爪、撤离 75 mm | 盒子较窄，可以在稳定开度时同时观测两侧指垫与物体之间的空气间隙。未将两个物体放入篮中 |
| [Dynamic 木块](../tests/fixtures/manipulation/dynamic_seated.jsonl) | belt_place 初态 0。相机测得绿色支承面约为 z=912 mm，x 从 −277 至 −163 mm，y 从 −91 至 41 mm。首轮与旧局部输入相同。第二轮横移 (36, −39) mm，下降 50 和 60 mm、开爪、撤离 70 mm | 用分离的起点和落点检查抓起、带载移动、双目分离证据和撤手。运动箱仍是受检障碍。木块没有放进移动箱 |

**开爪收敛对照**　同一盒子样例的 `cheese_clear` 在第 399 拍收到开爪回执。第 409 拍仍在增大开度，随后尝试撤离时因载荷与观测冲突停止。保留原来的最低开度、持物和净空要求，待确认时禁止仅因超过快速开度阈值就结束动作。复测 `cheese_stable` 第 416 拍较窄侧折算开度 77.01 mm，原始载荷表面匹配 90.91%，两侧可见空隙各有 49 条自由射线，确认释放后第 475 拍完成主动撤离。

**保留的拒绝**　圆罐放入篮中、靠近原始抓取点放回、下降过低或向另一侧转移，均曾出现手掌与篮沿冲突、表面遮挡、把已下落的载荷再次观察为运动体或支撑面制动间距不足。保留原样例和拒绝记录。局部抓放没有为这些情况增加放行例外。

**移动箱额外试验**　[移动放置和完成复核](../tests/fixtures/manipulation/dynamic_review.jsonl) 另行评估。诊断用的固定历史等待步数可以定位同一姿态下的事件差异。它排除了实测计算时间的波动，不能提供真实计时下的任务成功率。真实计时回放只固定模型回复及模拟模型等待秒数，求解和感知按实际耗时计入物理时钟。

## 早期抓放与诊断记录

从仓库根目录启动。两组输入都只固定模型回复。实际执行同一个解析器、RGB-D 和 SAM 感知、TRACE 规划、接触控制和 MuJoCo 仿真。未发送在线模型请求，未给策略输入物体真值或评分。固定回复不会根据上个动作失败重新规划，因此要分别核对真实动作和任务判据。

## 输入来源

| 环境 | 初始状态和计时 | 固定动作来源 |
| --- | --- | --- |
| [LIBERO](../tests/fixtures/manipulation/libero.jsonl) | t00，episode 2，构造 seed 7，20 Hz，模型和规划等待时仿真暂停 | 从 [M0 的 Fast](BASELINE.md) `test/t00/ep002/model` 转换。首批和第二批前两段转运保留原回复。人工将最后下降改为两段相对接触下降 65、60 mm，保留开爪与 75 mm 撤离。最后主动报告未处理第二个罐子 |
| [Dynamic](../tests/fixtures/manipulation/dynamic.jsonl) | belt_place，init 0，构造 seed 7，20 Hz，物理倍率 1，分别模拟每次 0.2 和 9.41 秒模型等待 | 使用 `suites/reham_dyna/belt_place_init0.json` 的动作和测量，改成逐行 JSON 存储。未人工修改动作。目标为将木块放入移动的蓝箱 |

首帧同步外部与腕部相机各 512×512，像素原点在左上角。LIBERO 选取外部图像的汤罐盖 `(75,341)`、篮边 `(347,168)`。Dynamic 选取木块 `(242,236)`、蓝箱 `(34,312)`。回放会重新测量，并随物理时间变化重验锚点。两档等待是手工给定的时钟输入，不代表当前模型延时。Dynamic 的规划和感知补偿使用实测墙时，同一机器的重复执行也可能错开拦截窗口。

## 复跑

需要已配置的 Panda 环境、SAM 权重、MuJoCo 资产和可用 GPU。以下命令复现本机 GPU 7 及串行运行方式。使用新目录以免混入旧证据。

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NUMBA_CACHE_DIR="$PWD/.cache/one/panda-numba" TRITON_CACHE_DIR="$PWD/.cache/one/panda-triton"
mkdir -p runs/one_system
OUT=$(mktemp -d "$PWD/runs/one_system/manipulation.XXXXXXXX")
REPLIES=$PWD/tests/fixtures/manipulation
python3 run.py libero --task t00 --episode 2 --gpu 7 --trace-dump-snapshots \
  --replay-responses "$REPLIES/libero.jsonl" --out "$OUT/libero"
for t in .2 9.41; do
  python3 run.py dynamic --task belt_place --init 0 --sim-model-latency "$t" \
    --gpu 7 --trace-dump-snapshots --replay-responses "$REPLIES/dynamic.jsonl" \
    --out "$OUT/dynamic_$t"
done
```

## 核验方法

- `model/` 保留每次真实观察图像、请求和回放回复。先确认 `summary.json` 里 `model.live_model_calls=0`，`replay_sha256` 与输入文件匹配。
- `events.jsonl` 中按 `v3_segment_end` 检查实际段终点、夹爪宽度以及拒绝原因。对照 `payload_evidence` 的绑定、开爪回执和分离状态。只有开爪命令时仍不能确认释放。核对腕部与外部图像以及撤离后的新观测。
- `steps.jsonl` 与 `step_audit.jsonl` 核对每拍的命令和步后回执。确认 `step_audit.unguarded_steps`、`step_audit.pending_postchecks` 和 `step_ledger.unresolved` 均为 0。
- 另查 `summary.json` 的场景碰撞、`success` 和 `collision_free_success`。Dynamic 同时检查 `carrier_score` 的双指接触、真正抬起、物理释放和最后十拍稳定性，以及 `strict_dynamic_success`。末条固定回复写着已完成并不能代替这些检查。LIBERO 的单物品样例没有尝试整项任务。

## 本机观察

每次启用 Python 和 GPU 前复制当时的源码，防止并行修改在仿真中途生效。下表中的标识是本机 `runs/one_system/manipulation/panda/` 下的目录及会话 `core_sha256` 前 12 位。每行都单独记录实际执行版本。协议摘要相同，源码仍在迭代，不能直接比较两种环境的成绩。

| 运行 | 经过的控制与证据 | 终止与判分 |
| --- | --- | --- |
| `libero_first_d`，`47a4ecdec9f7` | SAM 4 次。第 103 拍夹住，164 拍绑定负载，324 拍到达篮子上方，423 拍完成下降，424 拍开爪。431 拍发现罐身下落，触发动态净空保护。432–477 拍主动撤离，477 拍确认分离并解除负载 | 原开爪段报 `dynamic_obstacle_clearance`，主动撤离代替原定的 75 mm 撤离。末次腕图可见罐子在篮里，外部图可见空爪。487 拍回执含 10 拍静置，场景无碰撞。第二个罐子未操作，`blocked`，`success=false` |
| `dynamic_place_e`，`9e2a8b3afa16`，0.2 秒 | SAM 6 次。157 拍确认握住，249 拍完成抬升。移动箱的转运计划在补偿实际规划耗时后过期，394 拍拒绝并交回。物理评测确认双指接触和抬起，未释放 | 共 448 拍，含模型补偿 8 拍、感知 15 拍、规划 179 拍、认证 2 拍和末尾 10 拍。场景无碰撞，`finish_unconfirmed`，`success=false` |
| `dynamic_place_f`，`9e2a8b3afa16`，9.41 秒 | SAM 5 次。372 拍确认握住，464 拍抬升完成。预计到达时箱子的 y 为 −0.522 m，三个候选均没有可行关节姿态。重试前用完规划时间，532 拍交回。实际抬起，未释放 | 共 770 拍，含模型补偿 376 拍、感知 45 拍、规划 103 拍、认证 1 拍和末尾 10 拍。场景无碰撞，`finish_unconfirmed`，`success=false` |

上述运行都没有未决或未守卫步。LIBERO 的第 431 拍步后发现障碍，保留该失败回执。两次 Dynamic 使用同一份源码快照、策略、协议、回复和首帧。后者模型等待多了 368 拍，实际总步数仅增加 322 拍，差额来自其他时间补偿和安全等待。动态回放只能说明这两次运行发生了什么，不能单独归因于模型等待。

| 输入 | 回复 SHA-256 前 12 位 | 首帧外部 PNG | 首帧腕部 PNG |
| --- | --- | --- | --- |
| LIBERO | `0815804714a9` | `b4469929a8c6` | `f896a1777f76` |
| Dynamic | `8db6d0ef6bde` | `461d38ed9bd1` | `ee11eedecf34` |

## LIBERO 中途更新持物形状

整合后用相同回复复测 `libero_first_e`。D、E 的核心摘要分别为 `47a4ecdec9f7`、`5afd72875b10`，策略摘要为 `d0bdedd99038`、`51697d09a018`。标定、参数和协议一致。前 164 拍实测关节和控制命令完全相同，首次分歧出现在抬起后的地图。第 164 拍 TRACE 的 v4 快照中罐体点集相同，抬升区域相差 40 个占据格和 36 个未知格。第 165 拍开始采用不同的转运路径。

E 在第 300 拍识别到一块随手移动的表面，载荷几何新增 32 个采样点，旧路径证书随即失效。第 302 拍刹停，距目标 17.3 mm，图像中汤罐仍在篮子上方。原固定回复到此结束。另用[追加重试的回复](../tests/fixtures/manipulation/libero_retry.jsonl)复测，保留原始两轮和末轮，在中间人工加一轮，原样重试第二段转运及其后的动作。

```bash
python3 run.py libero --task t00 --episode 2 --gpu 7 --trace-dump-snapshots \
  --replay-responses "$REPLIES/libero_retry.jsonl" --out "$OUT/libero_retry"
```

`libero_first_f` 的核心摘要为 `d813f16d396a`，策略摘要为 `b336992e54fc`。重试 1 次，6 个终点全部因载荷与未分割表面相交被拒绝。E、F 的 312 拍命令和实测关节逐项一致，全部有回执且场景无碰撞。两次均未释放，`blocked`，`success=false`。该重试用于复现第 302 拍交回上层的情况。如果已有版本在第二轮完成释放，仍应使用原始 `libero.jsonl`，避免再次执行预设的下降动作。

另以记录现场的快照复验 F，前 312 拍命令和实测关节均无变化。第 302 拍新增的占据格中心为 (−0.185, 0.075, 0.730) m，最近的实测点距篮边约 154 mm。该点按夹爪运动回推到第 296、300 拍，深度分别相差 1.94、2.80 mm，固定坐标在这两帧均为远景。证据与新出现的持物边缘相符。此处腕部存在遮挡，无法从这一个样本确定整个区域的归属。

改用中心射线采集后，`libero_first_g` 用原始 3 条回复完成了第一罐抓放，没有追加重试。核心摘要为 `e36bee325da4`，策略摘要为 `be2b4d11fdd6`，首帧外部和腕部 PNG 摘要为 `5f4d3c95089f`、`d59ea9753343`。实际调用 SAM 4 次，负载绑定使用夹指附近的 655 个 RGB-D 实测点。第 103 拍完成闭爪，164 拍绑定，夹持期间水平移动 405.8 mm。第 409 拍开始开爪，416 拍下落的罐子触发动态保护，之后主动撤离 45 拍。第 461 拍开度 78.59 mm，确认分离。腕图可见罐子立在篮内，外部图可见空爪。471 拍均有回执，包含一次步后动态净空拒绝和末尾 10 拍。场景无碰撞。未尝试第二罐，正式任务仍为 `blocked`、`success=false`。

## 统一地图后的回归

`fused_test` 沿用 LIBERO G 的任务、首图和 3 条回复。核心摘要为 `70551ac37c9c`，策略摘要为 `2c21597f52ac`。第一次 TRACE 请求就看到地图差异。1,680,000 个格子中未知格由 156,882 增至 462,780。旧版首段采用初始路径，共 41 拍。此次初始路径求解达到时限，搜索得到 115 拍的新路径。首个控制命令就发生变化。同期也修改了接触和持物处理，此次对照无法单独估计地图融合对总用时的影响。

第 176 拍闭爪，第 237 拍绑定 656 个 RGB-D 点，第 316 拍完成第一段带载转运。下一段因载荷离未标记表面太近被拒绝，未放下。326 拍回执完整，场景无碰撞，`blocked`，`success=false`。带诊断记录的副本逐拍复现了该轨迹。争议格在第 316 拍观测前为空，本次观测有 19 个外部像素投到该格，其中 8 个判为持物，剩余 11 个经降采样后保留 7 个。7 个样本的首次与末次时间均为第 316 拍。按实测手部姿态回推到第 237 拍，最近观测误差为 0.33–1.46 mm，支持它们来自正在携带的物品。该次拒绝与更早地图的残留障碍无关。

`fused_test_b` 在该快照上只更新了持物归属相关的四个文件，核心摘要 `6482a922a068`。两次回放前 316 拍的控制和实测关节完全一致。第 316 拍有 155 个归属样本，原争议格清除，第 6 次请求通过认证。第 434 拍完成第二段转运，第 533 拍完成下降。第 534 拍开始开爪，541 拍出现下落的动态区域，与载荷包络重叠。安全控制器撤离两次，各 45 拍，最终开度 78.94 mm，未能确认分离。631 拍回执完整，场景无碰撞，`unsafe_to_wait`，`success=false`。

## LIBERO 放置高度和局部动作对照

[降低开爪位置](../tests/fixtures/manipulation/libero_seated.jsonl) 沿用同一抓取、两段完整转运、开爪和撤手，只在第二条回复里人工调整下降。依据 `fused_test_b` 的双目深度与实测关节，起抓时夹持点高度 491.8 mm，原放置开爪前 627.2 mm。罐盖中心初始约 509 mm，放下后约 526 mm，据此估计完全支承时夹持点约 509 mm。外部图和腕图实测两侧篮沿约在 y=55、200 mm，最高处约 577 mm。用放下前实测点和载荷、手掌、夹指球近似检查，保持原手势下降至 510–555 mm 时，手掌与篮沿可能重叠。先在下降时把夹持点沿世界坐标移动 (−16, 23) mm，再追加 53 mm 下降，目标开爪高度约 575 mm。该几何估计用于选择动作，由实际执行器复核每一步。

[局部抓放](../tests/fixtures/manipulation/libero_local.jsonl) 保留相同首轮抓取和抬升，根据原位置附近观测到的平坦桌面，改为夹持横移 (22, 17) mm、下降 65 mm 后开爪、向上 75 mm 撤离。另做两条局部对照，只改第二轮的第一个动作。[短距离转运](../tests/fixtures/manipulation/libero_local_transit.jsonl) 用绝对位置转运到近似相同的 (86, −187, 566) mm。[扩大横移](../tests/fixtures/manipulation/libero_local_offset.jsonl) 转运到 (150, −204, 566) mm，较抬升位置横移约 86 mm。第 237 拍双目实测该处半径 48 mm 内桌高约 425 mm，外部 4,934 个像素和腕部 14,238 个像素均未见高于 431 mm 的点。三条局部对照都不进入篮子。四份回复都明确未完成整项任务，原始 `libero.jsonl` 保持不变。

```bash
for sample in libero_seated libero_local libero_local_transit libero_local_offset; do
  python3 run.py libero --task t00 --episode 2 --gpu 7 --trace-dump-snapshots \
    --replay-responses "$REPLIES/$sample.jsonl" --out "$OUT/$sample"
done
```

四次都使用 `source_libero_seated` 的核心快照 `1c6ffa881c0d`，按上述顺序锁定回复 SHA-256 前 12 位为 `d8ff26e9746a`、`c1f4fd4a3690`、`90ae3c70dbc8`、`f30b2868d99b`。

* `libero_seated` 在第 434 拍完成第二次转运，579 拍到达 (−213.6, 128.1, 574.8) mm。580–590 拍完成开爪，读数 74.98 mm。腕图可见罐盖在篮内，策略尚未确认分离。撤手首拍保守载荷与实测表面重叠 1.8 mm，控制器拒绝继续，末尾 10 拍也未进入。590 拍回执完整，场景无碰撞，`obstacle_clearance`，`success=false`。
* `libero_local` 从第 237 拍已抬起的姿态开始执行相对接触动作。263 拍完成横移，下降第 2 拍手掌与旧观测点间的净空 1.7 mm，保护停止。该点与第 237 拍罐沿的外部和腕部测量分别相距 0.052、0.091 mm。此轮没有出现转运前的 `bound_geometry` 事件。265 拍回执完整，场景无碰撞，未能开爪，`no_feasible_brake`，`success=false`。
* `libero_local_transit` 在第 237 拍绑定了 656 个载荷点并清理 835 个旧点。253 拍完成横移，267 拍手掌与另一处旧观测重叠 1.6 mm。该点与第 237 拍外部和腕部测量分别相距 0.041、0.298 mm。267 拍回执完整，场景无碰撞，未开爪，`obstacle_clearance`，`success=false`。
* `libero_local_offset` 在第 277 拍完成转运，326 拍下降到夹持点高度 501.29 mm。开爪期间第 334 拍出现下移的 `__motion_1`，与保守载荷间净空 −3.55 mm。保护撤手合计 88 拍，未确认载荷分离。422 拍回执完整，场景无碰撞，`unsafe_to_wait`，`success=false`。

按 `libero_seated` 的控制回执在 OSMesa 重放至第 590 拍，编码器逐项吻合。第 579 拍两图的罐盖中心高度约 591.4 mm，589、590 拍外部图约 526.5 mm、腕图约 525.5 mm。原撤手阻塞点与腕图 (182, 338) 的实测点相距 0.043 mm。可见罐子已下降约 66 mm。保护仍然生效，因为控制器尚未从观测确认分离。

同一快照上另做高度对照 `libero_clear`，仅把第三段下降 53 mm 改为 30 mm，原始输入保持不变。前 539 拍命令相同，561 拍到达 598.27 mm，第 569 拍开爪过程中触发动态载荷净空保护。两次撤离合计 90 拍，659 拍回执完整，场景无碰撞，`unsafe_to_wait`，`success=false`。提高开爪位置未解决分离判定。

## 移动窗口诊断

观察到短、长等待分别遇到工作区两端后，追加 4 秒模型等待，目的是在箱子靠近中央时进入转运。这个时间来自已观察到的相机和执行反馈。它用于排查交接，不与上述两次形成盲测对照。除等待长度和输出目录外，沿用同一组动作。

```bash
python3 run.py dynamic --task belt_place --init 0 --sim-model-latency 4.0 \
  --gpu 7 --trace-dump-snapshots --replay-responses "$REPLIES/dynamic.jsonl" \
  --out "$OUT/dynamic_4"
```

首次 `dynamic_place_g` 在第 343 拍遭外部中断，未生成终局评分。复跑 `dynamic_place_g2` 与它使用同一源码快照 `ab4a36d7dc0c`，已包含搜索计时修复。413 拍认证，414–451 拍实际带载转运，随后等待箱子。557–583 拍计时补偿期间夹爪随箱子向侧方移动，下一次接触预演仍引用等待开始时的手部位置，首拍产生 73.8 mm 偏差。控制器拒绝继续下降并后撤。759 拍回执完整，场景无碰撞，评测确认双指接触和抬升，未释放，`finish_unconfirmed`，`success=false`。

修复预备等待后，`dynamic_place_h` 使用 `72dedd0ca62b`，第 458–575 拍的手部目标位置保持不变。第 574 拍交接时，第 7 个预测步出现夹指净空不足，575 拍选择另一候选，620 拍完成保护撤离。750 拍回执完整，场景无碰撞，未释放，`finish_unconfirmed`，`success=false`。

Panda 改用像素中心射线同步采集彩色图、深度与机械臂掩码后，`dynamic_place_j` 使用 `5a370a53ed7e`、同一初态和 4 秒等待。首帧外部与腕部 PNG 摘要变为 `418956c836ef`、`30a56520ef20`。第 249 拍确认夹持，341 拍绑定负载，435–474 拍带载转运。第 559 拍交接预演第 7 个预测步，夹指净空 2.588 mm，低于要求的 5 mm，未执行下降。689 拍回执完整，场景无碰撞，实际抬起但未释放，`finish_unconfirmed`，`success=false`。

`dynamic_place_k` 使用 `c76b9b83d23f`，在 J 上更新持物表面归属。首轮两图相同，感知补偿从 33 拍变为 34 拍。第 159 拍首次出现动作差异。第 365 拍转运请求比 J 晚 2 拍，地图多出或移除了 76 个占据格和 47 个未知格。移动箱预测有效期还剩 3.9 秒，扣除已用时间后第 3 次请求只剩 1931 ms，求解及冲突诊断共用 3116 ms，结果因过期而丢弃。606 拍回执完整，场景无碰撞，抬起后未完成转运和释放，`finish_unconfirmed`，`success=false`。该回放未到达 J 的交接位置，无法验证原拒绝点是否已经修复。

另用隔离副本 `dynamic_place_k_clock` 排查原因。对 K 的前七次感知、规划或认证补偿沿用 J 的拍数，其中两次认证时长按能复现原拍数的区间中点推算，保留本次实测值。两轮同索引的 688 拍控制和实测关节一致，地图 v2、v4 相同。第 363 拍唯一限制来自 18.05 秒实测的移动箱，有效期至 22.05 秒。此时全局预算还剩 7.99 秒，受观测期限限制实际仅得 1854 ms，第 3 次求解用时 1540 ms，通过认证和转运。第 558 拍预演仍因另一处夹指净空 4.289 mm 低于 5 mm 被拒，未释放，任务失败。修改过补偿时间的结果只用于定位问题。

第二个时钟诊断副本 `dynamic_place_k_clock2` 只更新持物平面支持点的合并规则。与 J 的前 572 拍控制和实测关节完全相同。第 542 拍有 30 个持物表面样本，572 拍通过交接，615–625 拍开爪，680 拍撤离。环境确认双指接触、真实抬升、释放、最后十拍相对位姿稳定及无场景碰撞。策略未取得视觉分离证据，保留持物状态。760 拍跳过额外的 P2 撤手，静置 40 拍后仍有未决证据，调用预算耗尽。810 拍回执完整，`finish_unconfirmed`，`strict_dynamic_success=false`。该诊断在第 432 拍以历史两拍代替当次认证实际需要的三拍，不能计入正常计时的结果。

在 `dynamic_place_k_clock3` 另存开爪时的原始观测和载荷，810 拍的动作、实测关节、阶段及两轮输入图与上次诊断全部一致。独立按动作回执重新渲染，开爪前第 614 拍双视角的棕色表面高度第 99 百分位为 1004.49、1004.56 mm，第 625 拍均为 956.79 mm，下降约 47.7 mm。对第 623–807 拍的 47 次测量逐项重算，外部视角均未获得与原模板匹配的连通区域。第 623 拍的 333 点连通区域到原模板的距离第 85 百分位为 29.60 mm，高于候选阈值 25 mm。该失败发生在拟合前，后面的确认条件尚未触发。

`dynamic_place_k_clock4` 保留第二个诊断副本的历史补偿，仅更新开爪后测量方法和下降表面的识别。前 760 拍控制与实测关节及两轮输入图完全相同。第 643 拍从外部和腕部两图分别取得 552 和 4880 个像素，建立 537 点的独立运动轨迹，确认分离，夹指净空 51.07 mm。P2 在 761–851 拍主动上移 109 mm，再静置 40 拍。策略仍报告相对运动、遮挡与视角变化，两条固定回复已用尽，故终止于 `finish_unconfirmed`。环境确认双指接触、真实抬升、释放、末十拍稳定及无场景碰撞。901 拍回执完整，`success=false`。该诊断使用历史补偿，不能充当主线正常计时的抓放结果。

主线实测 `dynamic_place_l` 使用 `ffe05409ccfe`，已包含平面归属改动，当时还未加入后续下降表面识别。首帧两张 PNG 与 J、K 一致，标定摘要因增加 `tracking_views` 字段而变化。第 359 拍第 3 次请求求解预算为 1673 ms，求解耗时 1677 ms，其中诊断约 41 ms。执行器拒绝过期结果。578 拍回执完整，场景无碰撞，真实双指接触并抬升，未到达交接和释放，`finish_unconfirmed`，`success=false`。

## 独立的局部抓放

[局部动作](../tests/fixtures/manipulation/dynamic_local.jsonl) 只验证抓住、抬升、横移、放回和撤离。沿用同一场景和两处测量。根据 `dynamic_place_d` 的外部图和腕图，人工在木块抬升后的第 5 个动作插入检查点，将目的地改为绿色支承面空位。保持夹持并沿世界坐标横移 (10, 27) mm，分 50、45 mm 两次下降，开爪，向上撤离 70 mm。末条固定回复主动报告放入移动箱的任务尚未完成。此样例与移动目标的交接测试分开记录。

```bash
python3 run.py dynamic --task belt_place --init 0 --sim-model-latency .2 \
  --gpu 7 --trace-dump-snapshots --replay-responses "$REPLIES/dynamic_local.jsonl" \
  --out "$OUT/dynamic_local"
```

`dynamic_pad_a` 使用 `ab4a36d7dc0c`，回复 SHA-256 前 12 位 `9fe6d88c0228`。10 个动作均到达或完成。第 156 拍确认夹住木块，末端高度增加 113.1 mm，水平位移 27.3 mm。365 拍开始开爪，375 拍张开到 73.67 mm，430 拍完成撤离。外部图与腕图都能看到木块在支承面上，夹爪已空。物理评测的 `bilateral_contact`、`physically_lifted`、`physically_released` 都为 true。444 拍回执完整，场景无碰撞，任务结果为 `blocked`，`strict_dynamic_success=false`。

本次局部回放同时暴露了证据记录缺口。抬起后只执行了局部相对运动，未进入带载自由空间规划。第 156 拍有 `dyna_static_grip`，但状态机没有记录 `HELD`，第 365 拍开爪回执仍为 `CLOSING`，第 375 拍直接转为 `EMPTY`，没有独立的分离确认事件。此处真实释放来自物理评测和末帧证据，不能据此认定状态机已正确处理这一分支。

`dynamic_pad_b` 使用 `746b260447af`，第 157 拍根据夹指两侧的测量将状态更新为 `HELD`，159 拍载荷与初始表面重合，停止抬升。159 拍回执完整，场景无碰撞，未完成抬升和释放，`unsafe_to_wait`，`success=false`。

排查两个净空拒绝时，另用 CPU OSMesa 复放已执行的姿态参考和命令，重建 `dynamic_place_h` 前 575 拍与 `dynamic_pad_b` 前 159 拍的部分双相机观测。每拍机械臂和指关节读数与原 GPU 回执相同。软件渲染与 GPU 的像素取样可不同。两处拒绝坐标都投影到木块的棕色表面。颜色或位置重合本身不足以排除近处独立障碍。

再次复验时，局部动作 `dynamic_pad_d`（`8b85dc2f482a`）与移动目标 `dynamic_place_i`（`e5063b73acb0`）都在抬升第 6 拍遇到同一处重叠。两次分别执行 162 和 257 拍，均有完整回执，场景无碰撞，已双指接触，未完成抬升和释放，`unsafe_to_wait`，`success=false`。独立日志复现找到两个来自初始腕图的地图样本，距以外部相机建立的抓取表面 0.577 和 1.073 mm，均超过当时 0.5 mm 的匹配上限。两次回放还没到交接，不能用来验证 H 的后续修正。
