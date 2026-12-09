# Tiny-SONIC · MicroDuck / RK3566

这是一个面向官方 MicroDuck 的参考轨迹跟踪器，不是 NVIDIA GEAR-SONIC 权重移植。第一版只覆盖**站稳、左右转头、回正**；同一个 ONNX 收不同轨迹，嘴仍由原控制器管理。没有实现人体动捕、共享离散 token、行走或起身等扩展技能。

| 阶段 | 入口 | 验证范围 |
| --- | --- | --- |
| 训练 | `scripts/train_cpu.sh` | Linux CPU 服务器已跑通；Linux CUDA 并行后端已实现，尚未实跑 CUDA |
| 独立仿真 | `sim` | CPU ONNX Runtime 驱动官方 MuJoCo/BAM 闭环，不回放已录好的传感器代替物理 |
| 真机迁移 | `fixture`、`tiny_sonic.board` | 仅 shadow：原控制器控制舵机，候选网络只读取传感器；已编译和离线跨语言对齐，未在 RK3566 实测 |

## 0. 安装（Linux / WSL）

从项目根目录运行以下 Bash 命令。需要 **Python 3.12、Git 和 uv**；CPU 流程不需要 GPU。Windows 推荐使用 WSL Ubuntu 24.04，不要混用 Windows 和 WSL 的虚拟环境。

```bash
export ROOT="$PWD"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
uv sync --locked --python 3.12
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$PY" \
  --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
"$PY" -m tiny_sonic.upstream microduck_rl
"$PY" -m pytest -q
```

官方训练仓、固件仓固定提交见 `tiny_sonic/upstream.py`，CPU 依赖见 `uv.lock`，BAM 固定到对应上游版本。也可以用 `--upstream` 指向同一提交的干净检出目录。已存在的检出不会被覆盖更新。模型、轨迹和运行结果默认在忽略的 `runs/` 下；官方专家权重不纳入本库。

## 1. CPU 训练：一条命令复现

```bash
mkdir -p "$ROOT/runs"
RUN="$ROOT/runs/experiment-42"
PYTHON_BIN="$PY" bash scripts/train_cpu.sh "$RUN" 42
```

脚本按顺序采集 4 条参考轨迹、做 20 轮专家模仿和 10 次 PPO 微调，再导出 ONNX、运行独立仿真、生成跨语言测试样本。只接受新的绝对输出目录，避免覆盖旧实验。服务器可在 `tmux` 里运行；通过 `tail -f "$RUN/train.log"` 查看进度，`exit_code` 为 `0` 表示所有步骤都通过。

| 输出 | 用途 |
| --- | --- |
| `refs/` | 训练轨迹、留出轨迹及专家模型采集记录 |
| `imitation.pt`、`tracking.pt` | 专家模仿初始化、PPO 检查点 |
| `tracking.onnx` | 50 Hz、277 输入 / 14 输出的 FP32 策略 |
| `sim.json`、`parity.json` | 带模型哈希的仿真验收报告、逐帧 Python/Rust 对齐样本 |

这些生成物不会提交到 Git；克隆后可用上述命令重建。

### 分步运行

```bash
"$PY" -m tiny_sonic.expert runs/velstand.onnx
"$PY" -m tiny_sonic record --expert runs/velstand.onnx --out runs/refs
"$PY" -m tiny_sonic imitate --expert runs/velstand.onnx --refs runs/refs \
  --rounds 20 --out runs/imitation.pt
"$PY" -m tiny_sonic train --device cpu --updates 10 --horizon 256 --minibatch 64 \
  --lr 0.00001 --init runs/imitation.pt --out runs/tracking.pt \
  runs/refs/left.json runs/refs/right.json
"$PY" -m tiny_sonic export runs/tracking.pt runs/tracking.onnx
```

冷启动先用专家控制官方 CPU BAM 仿真，记录实际关节角及根速度；失败片段拒绝写出。模仿阶段随着轮次把控制权逐步交给候选策略，专家在候选策略访问到的状态上补监督信号。PPO 再学习稳定跟踪，Critic 可见参考坐标系下实际根部速度及足端接触；Actor 不需要这些真机难测的量。当前失败自适应只按**片段**权重调整，不是原版 SONIC 的时间游标分桶。留出数据 `heldout_left.json` 和 `heldout_right.json` 不参与训练。

### CUDA 训练（尚未实测）

Linux NVIDIA 训练机从同一份参考出发。使用上游锁定环境，不把 Windows CPU 依赖混入训练：

```bash
nvidia-smi
env -u UV_PROJECT_ENVIRONMENT uv sync --locked --project "$ROOT/.upstream/microduck_rl" --python 3.12
GPY="$ROOT/.upstream/microduck_rl/.venv/bin/python"
"$GPY" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
"$GPY" -m tiny_sonic train --device cuda:0 --num-envs 16 --updates 2 \
  --horizon 64 --minibatch 128 --lr 0.00001 --init runs/imitation.pt \
  --out runs/cuda-smoke.pt runs/refs/left.json runs/refs/right.json
```

冒烟通过后再把 `--num-envs` 提到 512，先试 50 次更新并重新跑仿真验收，再根据结果加量；不要用训练奖励代替独立仿真。`--resume runs/cuda-smoke.pt` 恢复权重和优化器，但会开启新 rollout，不是逐比特重放；不能与 `--init` 同用。相同长度/形状但数据内容或顺序不同的 checkpoint 会被拒绝。CUDA 训练采用上游平地 `robot_walk.xml` 与 BAM 随机化；扩展到坐下或摔倒接触时需切换对应模型并重新验收。

## 2. Sim2Sim 验收

```bash
"$PY" -m tiny_sonic sim runs/tracking.onnx \
  runs/refs/left.json runs/refs/right.json runs/refs/heldout_left.json runs/refs/heldout_right.json \
  --seeds 7 42 143 --report runs/tracking-multiseed.json
"$PY" -m tiny_sonic fixture runs/tracking.onnx runs/refs/left.json runs/parity.json
```

需要图形环境时可加 `--viewer`，建议一次只回放一条。验收要求每条 180 帧完整执行、无跌倒、头 yaw 平均绝对误差不超过 0.08 rad、支撑脚累计滑移不超过 0.04 m、峰值方向正确且达到参考的 50%。失败返回状态码 2。JSON 包含模型哈希与逐片报告，不能用其他模型的报告替代。

Linux CPU 服务器实测（训练种子 42）：**12/12 次闭环回放通过，无跌倒**；头部偏航 MAE 为 `0.0017–0.0125 rad`，PyTorch 与 ONNX 最大输出差为 `7.45e-08`，4 项自动测试通过。未做专家初始化的 25 次 PPO 冒烟模型会跌倒，不可当作上板候选。留出测试只改变转头幅度，不代表不同动作类别，也不是抗扰动或真机鲁棒性认证。

### `tracking-v1` ABI

- `obs: float32[1,277]`，`actions: float32[1,14]`，50 Hz。关节依官方顺序，去掉索引 9 的嘴。
- 4×48 本体帧：角速度、重力投影、`q−home`、关节速度、上一次原始网络动作；由旧到新。起始帧重复、上一动作清零。
- 5×17 参考帧：14 个 `q_ref−home`、参考航向下 `vx, vy`、世界竖轴 yaw rate；取 `+1,+3,+6,+12,+20` 帧。末帧保持关节角、速度为零。轨迹 JSON 带布局、频率和关节名。
- FP32 模型内含固定物理单位归一化，两个 32 维编码器共享一个解码器，输出是相对官方 home 的偏移，缩放 1.0，V1 限幅 ±0.4 rad（**不是硬件安全限位**）。

## 3. RK3566：先离线，再 shadow

```bash
cd "$ROOT"
RUN="$ROOT/runs/experiment-42"  # 改为要验证的训练产物目录
"$PY" -m tiny_sonic.upstream microduck
"$PY" -m tiny_sonic.board "$ROOT/.upstream/robotd-tracking-shadow"
cd "$ROOT/.upstream/robotd-tracking-shadow"
cargo check --locked -p robotd -p duck-control --all-targets
export ORT_DYLIB_PATH="$(find "$UV_PROJECT_ENVIRONMENT" -name 'libonnxruntime.so.1.24.4' -print -quit)"
cargo run --locked -p duck-control --example tracking-parity -- \
  "$RUN/tracking.onnx" "$RUN/refs/left.json" "$RUN/parity.json"
```

已在 WSL 实跑离线一致性校验：181 帧同输入逐项匹配，Rust/Python ORT 输出最大差 0。`tiny_sonic.board` 生成隔离 worktree，不会安装软件、替换生产 `robotd`、启动服务或打开串口。它给候选模型使用单独 ONNX loader，不把 `277→14` 注册为生产 updater policy family；旧策略清单完全不变。

上板时先准备同一 Pollen 固件版本的测试镜像，确保保留原二进制、原服务配置和物理停机方式；在 aarch64 构建环境运行 `cargo build --locked --release -p robotd`，或按固定上游的 `scripts/board-test.sh` 配置交叉工具链。仅在**测试** `robotd` 的启动环境设置以下变量，模型和片段均使用板上的绝对路径：

```ini
MICRODUCK_TRACKING_SHADOW_MODEL=/opt/microduck-tracking/tracking.onnx
MICRODUCK_TRACKING_SHADOW_CLIP=/opt/microduck-tracking/left.json
```

确认测试机只运行一个 `robotd`。先用原二进制测基线，再运行 shadow 版本：每 250 次有效循环在服务日志记录推理耗时、到原有超时统计点为止的整圈 P50/P99/最大值和超 20 ms 次数。丢失传感器帧或 IMU 未收敛时不推理，模型或推理报错时关闭 shadow、原控制器继续运行。拔掉供电、姿态失稳等原有保护均不由候选策略接管。验收时还要查看原 daemon 的丢帧/超时计数：shadow 只统计有有效候选推理且到达统计点的循环。禁用时移除两个变量并恢复原二进制，原策略与配置无变更。

**当前止于 shadow。** 没有 RK3566 延迟、IMU 安装偏差、舵机零位、温度/电流和支撑架实测记录前，不提供开启候选电机输出的开关。下一阶段的接管应在板端时间和硬件审查通过后独立实现与验证，不把仿真通过当作放行。