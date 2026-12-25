# Tiny-SONIC · MicroDuck / RK3566

## MOZI · 从零训练 Tiny SONIC

本项目默认使用 [MOZI V2 轻量外壳与训练说明](docs/mozi-v2.md)。V2 保留 19 轴和原足底，将外壳估计质量、质心、惯量与碰撞计入仿真。历史 V1.1 实验请在启动进程前指定 `MOZI_ROBOT=v1`。

### 2026-12-15 高速直行仿真

[训练权重、三栏回放和复验记录](releases/mozi-20261215/README.md) 已归档。新版完成 12/12 次独立 5 米直行，全程速度中位数 7.16 cm/s，有效摆腿率 93.2%。本轮沿用既有权重，调整了换脚和纠偏参数。该结果只覆盖长直道仿真，LAFAN1 整段验收仍按下文单独统计。

### 项目进度（2026-12-13）

- **LAFAN1 整段验收**：77 条原始录制中，62 条已按原场景完成整段评测，0 条满足综合通过条件。其余 15 条障碍录制只有部分地形证据。最近一批 6 条障碍复验都跑到了片尾，首次摔倒在 2.46 至 7.06 秒。其中 1 条使用已覆盖的原验收场景，另 5 条仍需补齐场景证据。
- **自训权重对照**：从同一检查点出发，每组训练 18,432 个环境步。加入腿部指令速率余量奖励后，留出短段的平均路线误差由基线的 0.167 米降至 0.157 米，等预算对照为 0.163 米。候选通过 144/144 个静站窗口，3 条走路留出录制的原始整段均未通过。
- **当前卡点**：对 3 条走路留出录制的摔前换脚窗口复查，最早持续偏离的信号都是落脚相对位置误差超过 5 厘米并持续至少 0.2 秒。6 条障碍开局中，只有 1 条在摔倒前触发腿部指令限速削顶。针对该现象的残差平滑复验仍有 6/6 条摔倒。

MOZI 使用 `mozi-tiny-sonic-local-v1`。本体历史（340 维）和动作参考（170 维）分别经过 Tiny SONIC 编码器，各输出 32 维特征。共享解码器给出 19 个关节的修正量。控制频率为 50 Hz，仿真环境在下一帧参考角上叠加修正量。模型与 MicroDuck 的 14 关节权重、MOZI 的单路网络权重不兼容。

下列命令使用已经重定向并按录制划分的 9 条训练轨迹和 3 条留出轨迹。将 `AB` 设为包含 `train-refs`、`holdout-refs`、`manifest.json` 的目录，`UP` 设为固定版本的 `mozi_rl` 仓库路径，`OUT` 指向新实验目录。服务器启动训练或评测前先检查 CPU 和可用内存。

```bash
python -m tiny_sonic.mozi_mocap_train train "$AB/train-refs" "$OUT/policy.pt" \
  --upstream "$UP" --expected 9 --follow local --policy tiny-sonic \
  --workers 6 --per-worker 8 --horizon 48 --episode-ticks 200 \
  --updates 320 --snapshot-every 40 --assistance-updates 0 --seed 42 --lr 0.0003

python -m tiny_sonic.mozi_tracking_study evaluate \
  "$AB/train-refs" "$AB/holdout-refs" "$AB/manifest.json" --upstream "$UP" \
  --checkpoint "$OUT/policy.pt" --report "$OUT/holdout.json" --workers 3
```

从零训练时不传 `--init` 或 `--resume`。第 0 轮快照保存随机初始化参数，后续快照按轮数单独保存。使用完整检查点 `policy.pt` 续训时需要保持策略类型和训练轨迹一致。留出评测使用固定的走路、停步、转身窗口，逐段记录首次摔倒时间、局部跟踪和路线误差。仅含动作网络的导出文件不能恢复优化器。

## MicroDuck · 原始跟踪器

这是一个面向官方 MicroDuck 的参考轨迹跟踪器，不是 NVIDIA GEAR-SONIC 权重移植。第一版只覆盖**站稳、左右转头、回正**；同一个 ONNX 收不同轨迹，嘴仍由原控制器管理。没有实现人体动捕、共享离散 token、行走或起身等扩展技能。

| 阶段 | 入口 | 验证范围 |
| --- | --- | --- |
| 训练 | `scripts/train_cpu.sh` | Linux CPU 服务器已跑通；Linux CUDA 并行后端已实现，尚未实跑 CUDA |
| 独立仿真 | `sim` | CPU ONNX Runtime 驱动官方 MuJoCo/BAM 闭环，不回放已录好的传感器代替物理 |
| MOZI 仿真 | `sim-mozi` | MOZI V1.1 的 MuJoCo 预览；可选用官方工具回放 MOZI 策略 |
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

### MOZI（墨子）仿真

`mozi_hardware` 提供打印件与装配资料。仿真使用官方 `mozi_rl` 中的 **MOZI V1.1 (`moziv1.1-1128`)，19 关节** 作为装配基准。固定版本检出到 `.upstream/mozi_rl`。项目在进程私有目录内组合 V2 分件与原网格。前掌分色网格派生自上游足部装配，检出和使用时请参考上游许可。实物装配仍需试装和称重。

Linux / WSL（已有 Python 3.12 项目环境；不需要 PyTorch、GPU、MicroDuck 上游或策略权重）：

```bash
"$PY" -m tiny_sonic.upstream mozi_rl
"$PY" -m tiny_sonic sim-mozi                  # 默认 400 个物理步，输出 JSON
"$PY" -m tiny_sonic sim-mozi --viewer         # 有图形环境时，运行完保留窗口
```

原生 Windows（从项目根目录运行 PowerShell；如无已安装依赖的 Python 3.12 环境）：

```powershell
uv sync --locked --python 3.12
uv run --no-sync python -m tiny_sonic.upstream mozi_rl
uv run --no-sync python -m tiny_sonic sim-mozi
uv run --no-sync python -m tiny_sonic sim-mozi --viewer
```

默认预览用 MuJoCo 位置伺服保持零位并左右转头，不使用 BAM 或 ONNX，不代表行走能力。有自己的**可信、兼容的 MOZI 导出策略**时，将 `--policy` 指向 `policy.json`（与对应 ONNX 同目录），例如 `"$PY" -m tiny_sonic sim-mozi --policy "$ROOT/runs/mozi/policy.json" --steps 100`。此模式交给固定版本的官方 Sim2Sim 执行契约检查与 MOZI BAM 回放；`--steps` 此时只用于无窗口模式，单位是策略步。`--upstream` 可指定另一个相同提交的干净 `mozi_rl` 检出。MicroDuck 的 `sim`、`tracking-v1` 模型和训练流程保持独立。

#### LAFAN1 多动作仿真

用 `--bvh` 从本地选择动作。程序复用固定版本的 MOZI BVH 读取器，把人体骨段方向拟合到 MOZI V1.1 的 19 个关节，按模型限位约束关节角。默认读取前 5 秒，可用 `--bvh-start` 和 `--bvh-duration` 裁剪。无需 GPU 或策略权重。

```mermaid
flowchart LR
    A[本地人体 BVH] --> B[骨段方向与 MOZI 关节拟合]
    B --> C[逐帧姿态预览]
    B --> D[关节舵机跟踪]
    D --> E[MuJoCo 自由机身与接触仿真]
```

在项目根目录运行。Windows 已有专用动作仿真环境时，可以直接用
`.\.venv\mozi-mocap\Scripts\python.exe` 代替下方的 `uv run --no-sync python`。
如果项目的 `.venv` 存放多套环境，先将 `UV_PROJECT_ENVIRONMENT` 指向独立目录再运行 `uv sync`。

```bash
uv sync --locked --extra mocap --python 3.12
uv run --no-sync python -m tiny_sonic.upstream mozi_rl
uv run --no-sync python -m tiny_sonic sim-mozi --bvh data/lafan1/walk1_subject1.bvh --bvh-start 5 --bvh-duration 5 --viewer
uv run --no-sync python -m tiny_sonic sim-mozi --bvh data/lafan1/pushAndStumble1_subject2.bvh --bvh-start 146.37 --bvh-duration 5 --bvh-physics
```

| 动作主题 | 可替换的 BVH 文件 | 示例起点（秒） |
| --- | --- | ---: |
| 行走 | `walk1_subject1.bvh` | 5 |
| 跑步与冲刺 | `run1_subject2.bvh`、`sprint1_subject2.bvh` | 5 |
| 下蹲与爬行 | `ground1_subject1.bvh` | 78.4 |
| 舞蹈 | `dance1_subject1.bvh` | 5 |
| 跳跃 | `jumps1_subject1.bvh` | 222.16 |
| 踉跄 | `pushAndStumble1_subject2.bvh` | 146.37 |
| 跌倒起身 | `fallAndGetUp1_subject1.bvh` | 140.7 |

逐帧预览回放根位姿和关节角，适合检查重定向和穿地。加 `--bvh-physics` 后，仅用参考轨迹初始化机身和关节，之后由有限扭矩的关节位置舵机驱动，机身随重力和接触运动。JSON 报告给出关节角误差、根位置误差和非足部触地步数；对跌倒或爬行片段，非足部接触可能是动作的一部分。场景使用平地，踉跄片段只提供动作参考。通过该命令完成回放仅说明仿真正常运行，机器人的动作稳定性要单独评估。

本机可直接用 `data/lafan1/` 中的已解压文件。其他机器可从 [Ubisoft 官方仓库](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) 用 Git LFS 取得 `lafan1/lafan1.zip` 后自行解压。官方记录 5 位演员、77 条序列、30 FPS。数据按 CC BY-NC-ND 4.0 发布，原始 BVH 和导出的动作数据留在本地。后续划分训练集和留出集时，应把相同主题和场次的同步录制放在同一侧；留出演员时也要排除来自同场录制的其他演员序列。

#### LAFAN1 动作跟踪训练

Linux CPU 训练使用 50 Hz 参考、限扭矩关节舵机和一个共享的 PPO 策略。训练从不同动作和时间点开始，策略依据当前机身与关节状态修正参考目标。验收从每条原片开头运行。持续非预期触地或姿态下坠判作摔倒，持续位置偏离判作丢失跟踪。低姿态参考允许对应的触地。完整通过还要求平均机身位置误差不超过 0.12 m，关节角均方根误差不超过 0.35 rad。当前观测含仿真中的机身位置，策略用于仿真。

在有 Python 3.12、CPU PyTorch 和 `mocap` 依赖的 Linux 环境里运行。每次先采样共享服务器的 CPU 占用、可用内存和换页，通过检查后再启动：

```bash
UPSTREAM=".upstream/mozi_rl"
RUN="runs/lafan1-training"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/check_linux_training_capacity.py --workers 8 &&
  nice -n 10 python -m tiny_sonic.mozi_mocap_reference data/lafan1 "$RUN/refs" --upstream "$UPSTREAM" --workers 8
python scripts/check_linux_training_capacity.py --workers 9 &&
  nice -n 10 python -m tiny_sonic.mozi_mocap_train train "$RUN/refs" "$RUN/policy.pt" --upstream "$UPSTREAM" \
    --workers 8 --per-worker 8 --updates 300 --assistance-updates 120
python scripts/check_linux_training_capacity.py --workers 8 &&
  nice -n 10 python -m tiny_sonic.mozi_mocap_train evaluate "$RUN/refs" "$RUN/policy.pt" --upstream "$UPSTREAM" \
    --workers 8 --report "$RUN/evaluation.json"
```

机身辅助力仅用于课程初期，并在指定更新数内逐步撤掉；报告始终基于零辅助的模拟。用 `--resume` 继续既有检查点时，参考文件必须完全一致。训练集全量验收衡量这 77 条动作的回放能力，泛化需要单独留出场次或演员验证。

平地步行训练可先从 77 条原参考中修复 12 条 `walk*.bvh`。修复器用人体足部高度和速度估计支撑相，将支撑脚在世界坐标中固定，调整髋、膝、踝和骨盆，再按 MOZI 实际脚底网格测量修复前后的高度、速度和倾角。参考保留原始时长。训练增加双脚接触观测，分别采样走路、停步和转身阶段。

```bash
WALK="$RUN/walk"
python scripts/check_linux_training_capacity.py --workers 6 &&
  nice -n 10 python -m tiny_sonic.mozi_walk_reference data/lafan1 "$RUN/refs" "$WALK" --upstream "$UPSTREAM" --workers 6
python scripts/check_linux_training_capacity.py --workers 9 &&
  nice -n 10 python -m tiny_sonic.mozi_mocap_train train "$WALK" "$RUN/walk.pt" --upstream "$UPSTREAM" \
    --expected 12 --workers 8 --per-worker 8 --updates 300 --assistance-updates 100
python scripts/check_linux_training_capacity.py --workers 7 &&
  nice -n 10 python -m tiny_sonic.mozi_mocap_train evaluate "$WALK" "$RUN/walk.pt" --upstream "$UPSTREAM" \
    --expected 12 --workers 6 --full-rollout --report "$RUN/walk-evaluation.json"
```

`--full-rollout` 在第一次摔倒或丢失跟踪后仍继续仿真到片尾，同时保留首个失败时刻。物理状态出现数值错误时提前结束，并在报告里标记。报告分别统计实际运行到片尾和通过稳定跟踪的序列。

#### MOZI Tiny SONIC 与塑料支架柔性

训练使用 `--follow local --policy tiny-sonic`，不指定 `--init` 或 `--resume` 时随机初始化。策略在 50 Hz 下读取 5 帧本体历史（340 维）和含当前帧的 5 帧动作参考（170 维）。两个编码器各输出 32 维，拼接后预测 19 轴的角度残差，单轴上限为 0.65 rad，叠加到参考姿态后按模型限位裁剪。此处 64 维拼接特征与 NVIDIA 的 64 维运动 Token 无直接互换关系。

`mozi_mocap_train` 的训练、整段评估及 `mozi_tracking_study evaluate` 可加 `--plastic-flex random --flex-seed 1234`。默认 `rigid` 保留刚性结果。随机模式按回合抽取刚性 20%、轻度 40%、较软 40%。固定评测建议分别选 `rigid`、`light` 和 `soft`，复用留出窗口和扰动种子。

左右髋、膝、踝 12 轴根据上一物理子步的输出力矩计算弹性让位，再修正下一子步的位置目标。轻度使用 120 N·m/rad、22 Hz、阻尼比 0.30 和 6% 载荷噪声，较软使用 60 N·m/rad、15 Hz、阻尼比 0.20 和 12% 载荷噪声。单轴限幅为 3°。这些数值用于敏感性分析，缺少实物标定。报告中的 RMS 和峰值衡量模型内的等效偏角，不能推算断裂强度。

#### HD1910M 执行器与平地起步

训练、整段评估和留出短段复验均可选择下列 `--actuator` 模式。旧权重保留 19 轴 MJCF 树顺序，刚度、摩擦、动作顺序和延迟均由固定版本的上游代码提供。训练快照记录所选模式、模型哈希、固件增益和随机种子，评估时需显式指定要验证的物理条件。

| 模式 | 执行器和地面 | 链路延迟 |
| --- | --- | --- |
| `position`（默认） | 旧位置伺服、±2 N·m、原地面，5 毫秒物理步 | 无 |
| `bam-no-delay` | 官方原生 BAM M6、8 V、负载压降、官方接触参数，4 毫秒物理步 | 无 |
| `bam` | 同上 | 24 毫秒 |
| `bam-random` | 按回合从上游训练配置抽取电压和压降系数 | 16 至 48 毫秒，每个控制周期加入最多 4 毫秒抖动 |

通过 [MOZI 官方回放器](https://github.com/ZhibanpandaRobot/mozi_rl/blob/db66e771ed8fef0f0d43f0baf0d59b09a45539a8/tools/sim2sim.py) 和 [SuperMimic 配置](https://github.com/ZhibanpandaRobot/mozi_rl/blob/db66e771ed8fef0f0d43f0baf0d59b09a45539a8/rl/tasks/supermimic/configs/actuator_cfg.py) 加载舵机模型，无需引入其策略权重。所有模式保留 50 Hz 控制。要单独观察通信延迟，比较 `bam-no-delay` 和 `bam`。位置伺服与 BAM 之间还改变了物理步长、触地和自碰撞设置。

可选 `--contact-reset` 仅用于带支撑标记的平地片段。重置时按实际足底网格微调根高度、腿部角度和支撑点竖直速度，支撑脚最低点目标为 −0.3 毫米，摆动脚净空至少 3 毫米。修正量受限，评估按实际碰撞状态记录是否匹配。原始参考、起点时刻和打分条件保持不变。该选项不修复片段中途的换脚。

例如在已有训练和留出划分的服务器上复验，以下两个命令应在同一终端连续执行。

```bash
python scripts/check_linux_training_capacity.py --workers 3 &&
  nice -n 10 python -m tiny_sonic.mozi_tracking_study evaluate "$SPLIT/train-refs" "$SPLIT/holdout-refs" \
    "$SPLIT/manifest.json" --upstream "$UPSTREAM" --checkpoint "$CHECKPOINT" --report "$RUN/bam-start.json" \
    --workers 3 --actuator bam --contact-reset --plastic-flex rigid --flex-seed 42
```

#### 站姿修正后的平地移重参考

对连续有脚支撑的平地走、停、转录制，先生成修正静站内八的控制轨迹，再调用 `tiny_sonic.mozi_step_transfer.project_walk(scene, poses, velocity, stance, shift=.38, blend=.75)`。传入整条录制的站姿修正结果、参考速度和双脚支撑标记，返回控制轨迹与几何检查统计。函数用前后约 0.14 秒的高斯平滑处理支撑切换，提前一个控制周期移重，静站时保留站姿修正。该方法需要未来参考，不能直接用于含腾空的动作。

本轮用 9 条训练录制选择参数，候选轨迹占 75%，其余沿用站姿修正结果。控制参考生成后重新限速、贴地和避碰，原始录制仍用于评分。第 1800 轮权重仅用站姿修正参考续训，提前移重在评估时加入。复验时固定权重和留出窗口，分别报告未摔、局部跟踪与路线均通过的次数，以及从片头连续运行的第一次摔倒时间。静止控制参考与动力学回放中的脚尖内扣要分开统计。

#### 慢走步幅和半秒位移反馈

在平地局部跟踪训练命令中增加 `--progress-reward`，即可对比最近半秒内的净位移和转向。两组都应固定起始权重、控制选项、参考轨迹、种子和更新轮数。该开关默认关闭，只影响训练奖励。验收仍使用原始路线、局部速度、足部位置和关节误差门槛。

每个并行机器人维护独立历史。每次复位时清空历史，用实际和参考各自的起点朝向分别投影位移，再比较前进与侧向运动。角度差按整圈折返。控制频率为 50 Hz，历史不足 12 个周期时不加分，满 25 个周期后使用滚动半秒窗口。距离与转角按窗口时长折算，速度误差尺度为 0.12 米/秒，转速误差尺度为 0.65 弧度/秒。

`tiny_sonic.mozi_stride_targets` 用于单独验证移重时损失的前后摆幅。输入同一条原始参考、移重前和贴地后的控制轨迹，输出新文件。仅在向前行走时恢复双腿差动俯仰，配对补偿踝角，在静站与快速转向时关闭补偿。输出再次经过足底接触、自碰撞、关节限位与每秒 9 弧度的限速检查。原始路线与机身朝向保持不变。

```powershell
python -m tiny_sonic.mozi_stride_targets holdout-refs/walk2_subject3.npz stance-v1/holdout/walk2_subject3.npz step-v1/holdout/walk2_subject3.npz stride-v1/holdout/walk2_subject3.npz --upstream .upstream/mozi_rl --restore 0.45 --push 0
```

`--restore` 是损失摆幅的恢复比例，范围为 0 到 1。`--push` 是后脚离地前的额外跖屈角，范围为 0 到 0.20 弧度，默认关闭。该角度不能用来估算蹬地力。第 1960 轮同权重留出对照中，恢复 45% 摆幅后 16 段通过数从 3 降至 2，此选项仅供复现实验。

通过 `--turning-reward` 可以单独比较最近 8 个控制周期（160 毫秒）的转向与平移。分别把实测与参考位移投影到各自窗口起点的朝向，按期望的转角变化计算误差，跨越 ±π 时取短角。窗口尚未填满或目标静止时不增加奖励。该选项只用于局部跟踪训练，与 `--progress-reward` 互斥，评估时不启用。原有的短段、静站和整段验收门槛保持不变。

`--yaw-compensation` 是独立的控制对照选项，需要配合 `--quiet-legs` 及已贴地的双足参考。根据离线参考的支撑次序提前计算左右髋共同的偏航偏移，最大 0.14 弧度，并按前进速度、转向速度和静站过渡系数缩放。计算依赖整条离线参考，不能直接当成只用当前帧的在线控制器。第 1960 轮自训权重开启此选项后，16 段未摔数从 12 降至 10，达标数从 3 降至 2。默认关闭，八帧奖励实验也保持关闭。

`--ankle-speed` 用于试验慢走时的双踝速度反馈，需配合 `--quiet-legs`、贴地控制参考与局部跟踪。控制器将机身平面速度投影到当前朝向，使用每个环境独立的低通误差状态，在双踝俯仰指令上叠加 −0.0375 到 0.015 弧度的偏移。参考速度与转向来自离线平滑的命令，静站、后退和快速转向时关闭偏移。该选项默认关闭，不能直接视为只依赖当下传感器的真机控制方案。第 2000 轮同权重对照中，四个共同未摔的慢走窗口平均多前进 1.15 厘米，固定达标数从 3/16 降至 2/16。

连续逆运动学对照可用 `python -m tiny_sonic.mozi_continuous_ik 原始参考.npz 上一版目标.npz 新目标.npz --upstream 上游目录 --smooth 256 --grip 10` 生成。输出目录需存在。求解同时约束机身平面加速度和连续支撑时脚心的滑动，再检查贴地、自碰撞和每秒 9 弧度的关节限速。静止期间保留已校正的脚向，前后各用 10 帧过渡。新文件的 `preview_xy` 只用于计算控制器的预览速度，评分仍从原始参考读取，旧目标的校验值保持不变。

第 2000 轮固定权重复验中，36 段静站共 2,005 个评分帧均未超出左右脚各 ±5° 的范围。连续逆解使固定短段未摔数从 11/16 提至 13/16，扰动下从 35/48 提至 41/48。局部和路线同时达标仍为 3/16 和 10/48，三条整段都摔倒，保留原控制目标。以上结果仅覆盖走停转留出集。

静站脚向反馈由 `--quiet-legs --still-heading` 开启，默认关闭。它使用当前和前一控制帧的脚尖相对躯干偏角，向前预测 20 毫秒。单帧预测增量限制为 ±3°，0.5° 以内不修正，每侧髋偏航最多修正 5°。离开静站和重置时清除历史，动作仍受原关节限位、指令速度和舵机延迟约束。第 2000 轮固定权重实测 114 个训练和 36 个留出静站窗口，最大绝对偏角分别为 4.71° 和 3.18°。三组扰动中没有静站摔倒，但双脚同时接地减少了 35/6,015 帧。完整走停转仍有摔倒。

`python -m tiny_sonic.mozi_stance_audit` 的 `--integration-steps` 可选 1、2、4、8。默认 1 沿用原始 4 毫秒积分。细分仅用于标称 BAM 的积分精度诊断，报告标为 `diagnostic_only`。每次舵机更新仍为 4 毫秒，队列和电压压降也按原节拍更新，策略仍为 50 Hz。接触时刻对积分精度敏感，不能把细分后的接触帧数计入原设置的验收。

`--swing-reward plant` 在训练时保留 `stride` 奖励，并按承重脚的旋转稳定性评价最近 100 毫秒的局部移动和转向。独立开关 `--reduce-ankle-roll` 将前进时双踝同向侧摆修正最多减半，保留左右差值。两项实验均默认关闭。静站脚向仍单独验收，按各脚相对躯干的朝向计算，绝对偏角上限为 5°。

第 2000 轮自训权重分别按原奖励和承重脚奖励续训 160 轮。固定 16 段中，原奖励有 13 段未摔，承重脚奖励有 12 段未摔，两组均只有 3 段停步通过全部跟踪条件。两组在演员 1 的完整测试中首次摔倒都提前，保留第 2000 轮作为对照。单独开启双踝修正的版本多摔了一段停步。详见本地人工审阅报告中的“静站与慢走复验”。

#### 停步时的后仰纠偏和速度补偿

第 2040 轮候选支持两个默认关闭的实验选项。先按下节加载换脚速度预览和贴地目标，再增加 `--brake-balance` 启用后仰纠偏，可继续增加 `--brake-speed` 补偿前向欠速。训练、短段验收和静站复核均接受这两个选项。开关不修改权重，切换配置后应单独保存评测记录。

控制器在持续低速双支撑前渐入，使用参考轨迹、机身竖直方向与角速度预测后仰，髋踝反向修正。速度补偿根据近期机身局部前向速度与目标的差值调整俯仰，离开窗口时清空累积误差。预处理使用完整录制的未来参考，实时使用前需要提供足够的动作预览。所有修正仍经过腿部限速和 BAM 驱动。

同一批 4 个停步窗口、每个 51 个扰动种子，原控制 198/204 次未摔、163 次综合通过，两项同时开启后 204/204 次未摔、165 次综合通过。原 12 次扰动的综合成绩由 11 次降到 10 次，慢走、转身及整段仍未通过。详见人工审阅报告“停步 204 对复验”。

#### 换脚速度预览和停步复验

在训练、短段验收和静站复核时，`--transfer-preview-radius 9` 将支撑切换时多出的水平位移分配至前后各 9 个控制间隔。默认值为 0，启用时需使用 `--quiet-legs` 和独立贴地目标。不要与已包含水平速度预览的轨迹叠加。该选项只改变策略看到的两个局部水平速度通道，不改变评分参考、初始速度、足底控制姿态或舵机限制。使用预生成参考时可读取未来帧，实时部署还需提供相应的预览缓冲。

第 2040 轮候选沿用第 2000 轮的自训权重和训练配置，开启 9 帧换脚预览。对应文件为 `step-v1/pace294-u002040.pt`，评估时使用 `--quiet-legs --stop-preview --transfer-preview-radius 9 --leg-command-speed 11 --contact-reset --reset-from-targets`，指定同批贴地目标和 BAM 舵机。固定停步 4/4 达标，扰动停步 11/12 达标。该候选是在查看训练快照的留出成绩后选出的，完整三场均未通过，继续保留原第 2000 轮作为基准。完整结果见人工审阅报告中的“第 2040 轮停步与换脚复验”。

`tiny_sonic.mozi_stride_audit` 提供五项复核方法。

- `landing_speeds` 按参考标注从离地转为触地的时刻对齐。沿该段起点到终点的方向，分别平均落脚前后 60 至 140 毫秒各 5 个控制帧的质心速度。默认两侧各保留 16 帧上下文。时间锚点取自参考，实际承重切换可能提前或滞后。

- `support_progress` 沿目标水平方向核对机身位移。按每步末达到体重 10% 的双脚载荷归一化，承重脚相对机身的后扫、脚心在地面坐标系的移动与无明显承重时的机身位移三项相加，应等于机身实际前进量。脚心移动包含足部滚动，接触点滑动需要另算。
- `landing_spacing` 按原始支撑标注由离地转为着地的帧，比较右脚减左脚的前向间距，并按落脚侧统一正负号。负数表示落脚时位于另一脚后方。
- `spacing_lag` 比较等长的步幅序列，所有候选时差使用相同的中间区间。正数代表实测较晚，返回值是控制周期数和相关系数。估计包含策略和动力学影响，不能直接当作通信延迟。
- `contact_motion` 仅用于固定水平地面。它通过接触点雅可比计算水平速度，以各点的法向载荷加权，同时保留脚底中心速度。统计滑动时要排除无载荷样本。净滑动位移要保留方向，不能直接将速率积分当作路线偏差。

#### 摆腿离地与落脚间距对照

使用贴地轨迹 `--sole-targets` 时，还可以在 `stride` 的基础上做两组对照。两组都在参考连续静站至少半秒时，按左右脚中较大的内扣角计算惩罚。超过 3° 开始增加，达到 7° 后封顶。静站验收仍单独统计任一脚和双脚同时超过 5° 的帧数。

- `--swing-reward height` 在摆腿中段按 9 毫米的尺度跟踪贴地轨迹中的机身高度。预期支撑脚未接地时不给正奖励。
- `--swing-reward support` 再对齐机身坐标系中的竖直方向，误差尺度为 0.12。该项不限制水平转向。两组之间可比较倾斜奖励的影响，与 `stride` 比较时还须计入静站惩罚的差异。

在平地局部跟踪训练中启用 `--transfer-reward` 后，可使用 `--swing-reward clearance` 或 `--swing-reward stride`。默认值 `off` 保留原有奖励。使用同一套移重参考、起始权重和采样预算对照。两组在摆腿中段都检查鞋底碰撞网格最低点，另一只脚要接地，抬高至 12 毫米后不再追加奖励。离地和落脚边缘用 6 个控制周期平滑过渡。`stride` 还在预计落脚前后约 120 毫秒内，比较双脚沿躯干前向的有符号间距与原始参考间距。12 毫米是训练参数，不是硬件标定结果。两个选项只改变训练奖励，均不增加策略输入，也不修改复验门槛。

`tiny_sonic.mozi_swing_audit.swing_contacts(reference, actual)` 接收按右脚、左脚排列的两列接地标记。保留原始参考边界，对实际接触做 5 帧中值滤波。统计至少持续 8 帧且两端完整的摆腿，意外接地帧按离地偏晚、中段重新接地、落地偏早和全程没有离地分别计数。保留未滤波计数用于复查。比较不同策略时应先报告全部窗口的判摔和跟踪分数，再单独对齐共同未摔的窗口分析步态。

#### 限制平地支撑脚滑移

对已经移重的完整控制参考，调用 `tiny_sonic.mozi_foot_anchor.project_anchored(scene, poses, velocity, stance, forward=0., lateral=.30, yaw=.35)`。参数依次为前后、侧向和偏航修正比例。按左右脚单独找连续接触区间，以区间平均脚位和解开角度环绕后的平均朝向为目标，在区间中点的躯干坐标系里分解位移。用髋、踝雅可比求关节增量，摆动期插值衔接，最后检查限速、碰撞与贴地。静站时不施加锚定增量。输入只适用于每帧至少一脚支撑的平地动作。

当前比例供对照实验使用。在 9 条训练录制上各取首个有效慢走、停步、转身和起步窗口，保留同一份 35 段清单。较大的前后修正会损害稳定性。正式复验从完整录制生成控制参考，不用裁切后的短段重新求锚点。支撑脚水平速度按连续两帧都处于支撑时的脚部参考点位移计算。动力学回放另按真实接触计算，接触点切换和脚底滚动也会使参考点移动。必须同时报告未摔次数、跟踪误差与完整录制结果。

#### 单独复验静站时的脚尖方向

平地局部跟踪的训练、短段验收和独立静站复验可以显式使用 `--quiet-legs --stop-preview`。两项默认关闭，要求已加载贴地控制参考。训练和复验时应记录控制选项及权重哈希，同一权重也可分开验证原控制与修正后的控制。

- `--quiet-legs` 在连续双脚支撑且低速、低角速度至少半秒的参考区间内，按 6 个控制周期平滑减小策略对 12 个腿部关节的附加动作，稳定期跟踪贴地姿态。保留上肢动作、舵机响应、关节限位和指令限速。该功能依赖参考动作的未来片段。
- `--stop-preview` 在进入静站之前的连续双支撑内，将腿部修正的收敛过程提前最多 6 帧。在停步前最多 10 帧内平滑引入 3 帧的髋部偏航预览，预览不跨越停步边界，单侧附加值限制在 0.12 弧度内。50 Hz 下的 3 帧为 60 毫秒。此项不改变静站统计区间。
- `--transfer-lead` 是独立的侧向移重实验，默认为 0。它只在非静站时给髋和踝的侧摆添加反向补偿。在第 1880 轮权重上，设为 3 后固定短段未摔数从 11 降到 7，不建议与停步预览混用。

审阅时同时检查每段单独复位和从片头连续运行的静站帧。分别看内扣、外展、双脚接地和跌倒情况。若比较绝对偏角，按每帧左右脚绝对值的较大者统计。静站角度合格不能替代原有的整段跟踪和防摔验收。

在服务器确认 CPU、内存和交换写入允许启动后，可对同一套留出控制参考比较多份自训权重。

```bash
python -m tiny_sonic.mozi_stance_audit "$DATASET" "$CONTROL/holdout" "$MOZI_UPSTREAM" "$OUTPUT/standing.json" "$CKPT_A" "$CKPT_B"
```

`DATASET` 下需有冻结的 `manifest.json` 和 `holdout-refs`。每个连续静站区间独立复位，使用固定 BAM 舵机、刚性支架和 11 弧度/秒腿部指令限速。排除复位首帧，从下一帧测到区间末尾或首次判摔之前。每帧依次记录原始帧号、右脚与左脚内扣角度、是否双脚同时接地。正角为内扣，任一脚超过 5° 就计入 `either`，双脚都超过时另计入 `both`。将实际统计帧数与预期帧数、摔倒次数一起看，避免提前摔倒导致内扣次数看似更少。此项只诊断站立，仍须独立完成走停转和整段评测。

#### 换脚承重和膝关节跟踪对照

本地坐标跟踪训练可以开启 `--transfer-reward`。双脚支撑时向前查看最多 5 帧（100 毫秒），逐步把期望承重移到下一只支撑脚。单脚期保持该脚承重。根据两脚实际地面法向力、质心速度估计的捕获点和承重膝相对控制参考的角度误差计算额外奖励。它与 `--support-reward` 互斥。额外物理量只用于训练奖励，策略仍使用同一组历史和参考输入。评测时不传这两个开关。

两组从同一份自训检查点的独立副本续训。保留相同的参考、起点、种子、采样步数、学习率和随机化，仅实验组开启 `--transfer-reward`。若控制轨迹已做连续避碰和足底复核，可组合使用 `--contact-reset --sole-targets` 和 `--reset-from-targets`，从控制轨迹初始化关节与垂向速度。训练与评测应使用对应数据划分下的同版投影。原始动作仍用于评分。

要确认扰动生效，先检查检查点的 `training_actuator` 和 `training_flex`，再查看随机评测的每段 `actuator` 与 `flex`。训练组合为 `--actuator bam-random --plastic-flex random`。固定评测组合为 `--actuator bam --plastic-flex rigid`。随机复验按每个窗口固定种子，逐段比较实际延迟、最低电压和支架等效偏转。随机组合中有 20% 概率抽到刚性支架，此时偏转为零。柔性参数属于假设，不能用于证明材料强度。

#### 整段平地控制参考

`mozi_sole_targets` 根据每一帧的支撑标记和鞋底网格生成单独的控制目标。先做几何投影，再平滑修正量并重新投影。控制器读取校正后的腿部姿态和落脚位置，跟踪误差、摔倒判定、速度和路线仍使用原始参考。输出的 `projection.json` 记录穿地次数、支撑高度偏差和关节最大修正量。投影解决几何约束，仍须检查电机响应和动态平衡。

```bash
python scripts/check_linux_training_capacity.py --workers 4 &&
  nice -n 10 python -m tiny_sonic.mozi_sole_targets "$SPLIT/train-refs" "$RUN/targets-train" --upstream "$UPSTREAM" --workers 4
python scripts/check_linux_training_capacity.py --workers 3 &&
  nice -n 10 python -m tiny_sonic.mozi_sole_targets "$SPLIT/holdout-refs" "$RUN/targets-holdout" --upstream "$UPSTREAM" --workers 3
```

在 Tiny SONIC 的 `--follow local` 训练命令中加入 `--actuator bam-random --contact-reset --sole-targets "$RUN/targets-train" --plastic-flex random --flex-seed 1234`。留出复验使用对应的 `--sole-targets "$RUN/targets-holdout"`，读取时会逐文件核验原始参考哈希。对比校正作用时固定同一权重、相同物理设置和种子。

生成足底控制参考时可加 `--leg-speed 9`，将转速约束放进每帧足底投影，单位为 rad/s。投影报告会记录限速后残留的足底误差和实际的最大参考转速。训练或评估可另加 `--leg-command-speed 11`，对策略修正叠加后的最终腿部位置指令限速。评估记录实际指令峰值和触发限速的关节次数。参考转速、指令转速和电机实际转速是不同测量项。

若某帧的足底高度和限速冲突，投影器会把前后 2 帧一起求解，仍有偏差时扩大到前后 4 帧。验收时检查参考报告里的摆动脚穿地、支撑脚高度和实际峰值。训练选项 `--support-reward` 使用计划支撑脚的法向载荷及捕获点到支撑区的距离计算奖励，适用于 `--follow local`。部署时本体历史和动作参考共 510 维。

#### 跳箱演示

两个 `32 × 32 × 12 cm` 的刚性箱子，箱边净距 `10 cm`。MOZI 从蓝箱双脚起跳，在绿箱顶面双脚落地。它用预调的关节位置目标和 MuJoCo 物理完成，不直接移动机身、不依赖权重，也不是可迁移到真机的跳跃策略。

```bash
"$PY" -m tiny_sonic sim-mozi --jump-gap           # 默认仿真 3 秒，输出 JSON
"$PY" -m tiny_sonic sim-mozi --jump-gap --viewer  # 半速播放，按 J 重播
```

原生 Windows 可给上面的 `uv run --no-sync python -m tiny_sonic sim-mozi` 命令加 `--jump-gap`。验收要求双脚从起跳箱离开、腾空后落在目标箱顶面、结束时持续双脚支撑至少 0.5 秒且机身接近静止；碰地、碰箱侧或非足部碰箱均不通过，退出码为 `2`。`--jump-gap` 与 `--policy` 不能同时使用。

#### MOZI 跳箱 ONNX / RK3566 离线验证

参考 MicroDuck 使用单线程 CPU ONNX Runtime 和 50 Hz 推理，但使用独立的 `mozi-gap-v1` 契约。输入是跳跃起始后的 `tick: int64[1]`，输出为 `targets: float32[1,5,8]`：每推理一次提供接下来的五组绝对关节角（rad），仿真每 4 ms 应用一组。8 个关节按右侧后左侧的髋俯仰、膝、踝俯仰、肩俯仰排列。其余关节保持原有仿真正中位置。ONNX 是现有关节轨迹的封装，不是传感器反馈策略；关节位置伺服和扭矩限制仍由 MuJoCo 模拟，不使用 BAM，不兼容 MicroDuck 的 `tracking-v1`。

```bash
JUMP="$ROOT/runs/mozi-gap-onnx/mozi-gap-v1.onnx"
"$PY" -m tiny_sonic.mozi_jump_onnx export "$JUMP"  # 不覆盖已有文件
"$PY" -m tiny_sonic sim-mozi --jump-gap --jump-onnx "$JUMP"
"$PY" -m tiny_sonic sim-mozi --jump-gap --jump-onnx "$JUMP" --viewer --jump-speed 1
"$PY" -m tiny_sonic.mozi_jump_onnx benchmark "$JUMP" --rounds 1000
```

在 RK3566 的 Linux/aarch64 系统上，仅需把本项目源码和导出的 ONNX 带到板上，在安装了兼容 NumPy 和 ONNX Runtime 的 Python 环境中从项目根目录运行最后一条命令（`$JUMP` 改为板上的绝对路径）。离线工具不需要 MuJoCo、PyTorch 或机器人串口，校验参考轨迹并报告推理 P50/P99/最大值和超过 20 ms 的次数。它只测推理，不测真机完整控制周期；目前未在 RK3566 实测，也没有接入真机读传感器的 shadow 服务或启用舵机输出。

#### 固定 10 cm 跳箱：服务器闭环训练

用第 0 节的 Linux CPU 环境运行，不需要 MicroDuck 专家权重或 CUDA。脚本先录制成功跳跃的实际状态、根部运动、足接触和每个物理步的舵机目标，再用 PPO 训练独立的 `mozi-gap-track-v2`。Actor 以 50 Hz 读取 4 帧机身角速度、重力方向和 19 个关节角/速度相对参考的偏差及上一拍输出，加 5 帧参考以及动作相位（358 维）；输出 19 个关节角修正，叠加到同一拍的 5 组基础目标。零历史误差和零上一拍修正时，网络输出结构上为零。实际根部位置和箱面接触只用于仿真奖励、Critic 或验收。第一阶段仍用仿真位置伺服，不包括相机、箱子定位、不同间距泛化或真机输出。

```bash
mkdir -p "$ROOT/runs"
PYTHON_BIN="$PY" bash scripts/train_mozi_gap_cpu.sh "$ROOT/runs/mozi-fixed-10cm-42" 42 35
```

脚本拒绝覆盖旧运行，支持 `MOZI_UPSTREAM` 指向同一提交的已有检出。产物有 `reference.json`、`tracking.pt`、`tracking.onnx`（模型绑定参考哈希）、`sim.json`、`train.log` 与 `exit_code`。`sim.json` 比较同一批留出小扰动下的零残差基线与 ONNX 控制器。标称过箱是第一道门槛；即使标称通过，留出通过率没有优于基线时也不能宣称学到了更可靠的跳跃。该 ONNX 与查表式 `mozi-gap-v1` 不兼容；独立复验用 `python -m tiny_sonic.mozi_track evaluate <reference.json> <tracking.onnx>`，可用 `--scale` 提高扰动幅度单独做压力测试。

#### 落箱恢复：先训练站稳，再接回整跳

先固定起跳与空中轨迹，保存多条物理仿真中实际落在目标箱顶面后的完整 MuJoCo 快照。从这些落地状态反复训练 `mozi-gap-recover-v1`，不在每次优化时重跑起跳。模型是通过采样搜索拟合的**小型线性反馈**，不是新的 PPO 网络：输入机身重力 `x/y` 和角速度 `y/x` 四项，50 Hz 输出关节目标修正，主要作用于髋踝和俯仰关节。仿真用目标箱接触作切换条件（这不代表真机有该传感器）；起跳和腾空阶段不调用恢复策略。

```bash
PYTHON_BIN="$PY" bash scripts/train_mozi_recover_cpu.sh \
  "$ROOT/runs/mozi-fixed-10cm-42/reference.json" "$ROOT/runs/mozi-recovery-42" 42 20
```

分别用训练快照、内部验证快照和独立留出整跳进行优化、选模和验收。`sim.json` 记录标称整跳、20 组配对扰动与交接时刻；只有标称整跳和基线都通过且留出成功数高于基线，脚本才返回 0。产物不能直接用于真机：未做基于真实传感器的落地检测、舵机建模或 RK3566 实测，也没有加入箱子识别。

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
