# ReHAM Static v1 离线验收

分支 `static-v1`，起点 `03d86f3`。冻结版本由本报告所在的 Git 提交标识。Step 3 于 2026-12-16 01:39:52 UTC 开始。全程固定模型回复，在线调用为 0。以下结果衡量静态仿真中的动作与反馈，在线成功率和官方整局成绩仍待测。

## 实现及范围

- 统一的 [ReHAMSession](../../src/reham/agent/session.py) 直接连接 PandaServo 和 ReHAMMotion。当前 RGB-D 解算测点，抓取锚点在批次交接时过期。保留连续抓提提示、空手持续开爪预测、终点静稳、F0–F5、P1/P2、T1、F7–F9。未启用 F6。
- [持物与场景](../../docs/ARCHITECTURE.md)采用 C 的持物过滤、采样点及凸包雕刻、11.5 mm 轮廓清空。首拍开爪回执触发解绑。没有按单局放宽碰撞阈值。
- 相比起点，`src/` 新增 672 行、删除 17,121 行，净减 **16,449 行**。连同脚本和入口共净减 **17,308 行**。测试单列，新增 705 行、删除 14,949 行。按 Git 文本差异计，二进制不计行。
- LIBERO10-Collision 使用 `337099c362ae88a94a0eca9155f03ecf3b65a4d4`。每次 TRACE 请求上限分别为 2 s 和 10 s。LIBERO 另有 50 次请求、600 s 上限，DROID 由宿主控制步数。固定回复客户端还受输入条数限制。
- 代码、配置和入口的 `source_sha256` 为 `ab0731276d0ce027a1d1b6f603c1e9c5bdbc6bb7a02d4ef5eeecc44b8f7f8ad1`。两侧 `core_sha256` 均为 `41db28047e0f1f41cd6e81bdffabf4b80e20c2c3940824309c45f521e29f8960`。离线清单在提交前生成，清单中的 Git HEAD 仍是起点。核对了运行时核心、驱动、适配器和输入摘要。

## 两条物理操作脚本

| 证据 | LIBERO | RoboLab |
| --- | ---: | ---: |
| 通过段数 | 9/9 | 8/8 |
| 闭爪首拍、上提结束、开爪首拍、撤手结束 | 190、255、382、451 | 74、128、187、236 |
| 主动步 + 终止观察或宿主保位 | 451 + 10 | 236 + 1,114 |

使用 `scripts/validate_one_system.py` 的 `check_run` 复核两份 `final/manipulation/*.receipt.json`。LIBERO 全程无场景碰撞。RoboLab 的 1,350 条命令与 HDF5 一致，宿主在最后一条命令处结束，1,349 条有完整后检，最后一条独立记为 interrupted。两份脚本都以预录的 block 结束，均未达成对应整局官方目标。

RoboLab 的 `red_block` 在第 85 至 128 步由 26.5 mm 升至 87.4 mm，第 128 至 156 步水平移动 193.8 mm。第 187 步开爪首拍确认并解绑。第 194 至 236 步末端上升 68.8 mm，方块仅移动约 0.002 mm。到宿主末步相对第 194 步仅移动约 0.007 mm。物体位姿从宿主 HDF5 事后读取，策略只收到相机和机器人观测。

## 历史首批动作

输入由 [convert.py](../../src/reham/offline/convert.py) 转换。Fast 使用 `v3_p22_gpu_libero10_full_20261206T153211Z/test/*/ep000`，C 使用 `robolab120_C_698630da_seed0/slots`。每局保留首批动作前的测点请求，首批后加一条显式 block。下表上提量取末端实测 z 变化。

| 首批 | 成功段 | 上提 mm | 回交步与结果 |
| --- | ---: | ---: | --- |
| t03 | 4/4 | 73.9 | 156，抓持复核 |
| t05 | 4/4 | 73.9 | 163，抓持复核 |
| t06 | 4/4 | 73.8 | 245，抓持复核，见下方重跑说明 |
| t09 | 4/4 | 66.8 | 178，抓持复核 |
| t04 | 5/5 | 67.4 | 398，重试找到路径，另验规划拒绝 |
| BananaInBowlTask | 4/4 | 68.7 | 137，抓持复核 |
| PickOrangeObjectTask | 4/4 | 63.4 | 198，抓持复核 |
| RubiksCubeBehindBowlTask | 4/4 | 63.1 | 114，抓持复核 |
| ElectronicsInBinTask | 1/4 | — | 41 步到达 30 mm 预留终点，F3 接力候选 0，第 68 步受阻回交 |

- 首次 LIBERO 操作诊断中，直线试解和 CP-5 挤占了搜索时间。按历史实现分开计时后同版复测 9/9。开发期间 `offline/` 与 `retry/` 的旧源码回执只供诊断，主证据来自 `final/`、`fast/`、`recheck/` 和 `t06_check/`。
- `fast/cases/t06` 首轮搜索用满预算，零动作返回 no_path。实测已静稳，新增保位 0 拍，下一轮收到位姿、指间距和新观察。`t06_check` 用同一输入、源码和上限完成抓提。路径能否在预算内求出对运行耗时敏感。
- `offline/cases/t04` 早期自然出现 no_path 并正常返回。当前源码的 `final` 和 `recheck` 均在前三次请求 no_path 后第四次求得认证路径。
- Electronics 的接触段返回 segment_stall。受检 q_hold 被手指护栏拒绝，仿真保持最后确认状态，记录为 interrupted、0 追加步。第 68 步重新请求包含三张新图和失败证据。首批交接核验后主动结束冗长的宿主保位，未核算这局完整 HDF5 或官方成绩。
- 为单独检验 t04 拒绝分支，在本地 `refusal_check/` 使用当前仿真与同一条动作输入，仅在 TRACE 服务边界回注初测记录的两次 no_path。第 0 步实测关节最大速度 0.01668 rad/s，已静稳，零提交交回，下一次 model_request 仍在第 0 步。该项仅验证拒绝后的处理。诊断脚本初稿未过滤日志中的空统计字段，曾在 `budget_return/` 报错，修正读取后重跑通过。产品源码未随诊断改动。
- 三例 RoboLab 首批均用宿主 HDF5 交叉核实了物体上提。香蕉 +55.1 mm，橙色目标 +36.1 mm，魔方 +62.6 mm。当前 DROID 环境的可选 Numba 近场加速受 `coverage.types.Tracer` 导入问题影响，使用参考近场计算。

## 静态回归和边界

- 单测覆盖相邻同名物体、自碰、双指扫掠、F9 硬限位、非有限反馈、未对账命令、抓空和滑落回交，以及开爪零提交与首拍回执的区别。TRACE 转运、终点静稳、受检制动和 P2 撤手保留连续扫掠。普通接触和开合爪沿用静态接触控制与自碰检查，未把整场景的无接触要求套给主动接触段。
- 在起点和本版都复现了 `snapshot.exact` 引用当前近场查询器的行为。原测试对旧查询恒定不变的预期与起点实现不符。现在直接验证同一占用格内出现新表面后，旧证书因 exact_geometry_changed 无法发车。
- 核心回放使用 `.venv-droid/bin/python scripts/recovery_screen.py`，分别调度两个虚拟环境。静态测试使用 `.venv-panda/bin/python scripts/test.py --only panda --gpu 4 --mesa` 和 `.venv-droid/bin/python scripts/test.py --only droid`。所有入口均在工作树根目录设置 `PYTHONPATH=src`。本机原始回放、审计回执与日志留在本目录，Git 只纳入本报告。
- 最终两次独立的 t06 成功记录分别在 `t06_check/` 和 `final/`。除明确截断宿主尾段的 Electronics 外，`final/` 中其余 10 条完整记录均通过执行审计，6 条 LIBERO 记录均无场景碰撞。
- Panda 含 GPU 和两项 Mesa 测试通过 831 项，缺 h5py 的 40 项在 DROID 环境全部补跑通过。DROID 共通过 343 项及 5 个子测试。两次运行有重叠用例，计数分列。最终无失败。
- 2026-12-16 01:58:39 UTC 完成回读，离线验证耗时 18 分 47 秒。对本目录 448 个 JSON、JSONL 和日志文件全文检索，`anchor_tracking_lost`、`release_unobservable_reobserve`、`no_feasible_brake`、`unsafe_to_wait` 各 0 次。
