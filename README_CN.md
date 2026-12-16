# ReHAM Static v1

[English](README.md) · [统一架构](docs/ARCHITECTURE.md) · [离线验证](runs/static_v1/OFFLINE_CHECK.md)

两个静态环境共用 [ReHAMSession](src/reham/agent/session.py)。Agent 在当前 RGB-D 画面上测点并提出动作，TRACE 规划转运，驱动逐拍预测、提交和核对回执。局部动作受阻时，中断当前批次，带着原因、实测位姿、指间距和新画面返回决策。

| 环境 | 驱动 | 整局预算 | 每次 TRACE 请求 |
| --- | --- | --- | --- |
| [LIBERO10-Collision](configs/libero.json) | Panda，20 Hz | 50 次请求，600 秒 | 2 秒 |
| [RoboLab-120](configs/robolab.json) | DROID，15 Hz | 官方宿主步数 | 10 秒 |

## 离线检查

从仓库根目录运行。新工作树只需在第一次使用时链接已有环境和外部资源。

```bash
/workspace/ReHAM_v1/.venv-panda/bin/python scripts/link_runtime.py --from-checkout /workspace/ReHAM_v1
export PYTHONPATH=src
.venv-panda/bin/python run.py libero --check
.venv-droid/bin/python run.py robolab --check
.venv-panda/bin/python scripts/test.py --mesa
```

测试入口按机器人自动切换解释器。空闲 GPU 可通过 `--gpu 0` 选用。下面的离线入口读取同级目录中的 Fast 与 Controller C 历史记录，转换并回放九局首批动作和两组操作脚本。执行前请选用新的输出路径和空闲 GPU。

```bash
PYTHONPATH=src .venv-droid/bin/python scripts/recovery_screen.py runs/replay --gpus 0 1
```

回放使用固定回复。首批历史动作之后的 `block` 是脚本结束标记。核验动作时查看 `events.jsonl` 和 `steps.jsonl` 中的交接事件与实际回执。在线成功率需要单独评测。

## 七局 Canary 预检

在干净的冻结提交上生成清单，使用新的清单和审计文件名。下方两条命令仅离线核对版本、资源、运行环境和实际参数。在线评测需另行授权。

```bash
export PYTHONPATH=src
.venv-droid/bin/python scripts/evaluation_plan.py --suite canary --gpu 0 --output runs/plan.json
.venv-droid/bin/python scripts/general_eval.py runs/plan.json --audit runs/preflight.json --dry-run
```

模拟器、SAM 权重和虚拟环境由外部提供。各项路径见 [link_runtime.py](scripts/link_runtime.py)，许可见[来源与资产](docs/ARCHITECTURE.md#来源与资产)。
