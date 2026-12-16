# ReHAM Static v1

[中文](README_CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Offline checks](runs/static_v1/OFFLINE_CHECK.md)

Both static environments use [ReHAMSession](src/reham/agent/session.py). One agent interprets the current RGB-D views, orders candidate actions and reviews measured feedback. TRACE plans free moves. The robot adapter predicts and executes each command. A local refusal interrupts the batch and returns the measured pose, finger gap and next images to the agent.

| Profile | Robot | Episode limits | TRACE per request |
| --- | --- | --- | --- |
| [LIBERO10-Collision](configs/libero.json) | Panda, 20 Hz | 50 model calls, 600 s | 2 s |
| [RoboLab-120](configs/robolab.json) | DROID, 15 Hz | Official host step budget | 10 s |

## Offline checks

Run from the checkout root. For a fresh worktree, link the external environments and assets once with the configured checkout's interpreter.

```bash
/workspace/ReHAM_v1/.venv-panda/bin/python scripts/link_runtime.py --from-checkout /workspace/ReHAM_v1
export PYTHONPATH=src
.venv-panda/bin/python run.py libero --check
.venv-droid/bin/python run.py robolab --check
.venv-panda/bin/python scripts/test.py --mesa
```

The test launcher selects each robot's interpreter. Add `--gpu 0` on a free GPU for CUDA coverage. To reproduce the two manipulation scripts and nine recorded first batches, supply a new output path and free GPU indices. The conversion script reads the two historical run folders next to this checkout. It removes model credentials from the worker environment and uses fixed replies.

```bash
PYTHONPATH=src .venv-droid/bin/python scripts/recovery_screen.py runs/replay --gpus 0 1
```

The recorded prefixes end with a scripted block. Inspect `events.jsonl` and `steps.jsonl` for feedback and acknowledged actions. A successful replay establishes feasibility for that input. Measuring online success requires a separate authorized evaluation.

## Seven-episode preflight

Use new manifest and audit paths on a clean commit. Both commands below are offline. The audit verifies the revision, assets, runtime and expanded worker arguments. A live launch requires separate authorization.

```bash
export PYTHONPATH=src
.venv-droid/bin/python scripts/evaluation_plan.py --suite canary --gpu 0 --output runs/plan.json
.venv-droid/bin/python scripts/general_eval.py runs/plan.json --audit runs/preflight.json --dry-run
```

External simulators, SAM assets and Python environments live outside this repository. See [link_runtime.py](scripts/link_runtime.py) for individual paths and [asset provenance](docs/ARCHITECTURE.md#来源与资产) for licenses.
