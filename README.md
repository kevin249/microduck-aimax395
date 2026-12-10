# Tiny-SONIC · MicroDuck / RK3566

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

`mozi_hardware` 提供打印件与装配资料；仿真使用其指向的官方 `mozi_rl` 中的 **MOZI V1.1 (`moziv1.1-1128`), 19 关节** MJCF 和网格。固定版本检出到本项目的 `.upstream/mozi_rl`，不复制硬件模型、文档或策略权重进本仓库。检出和使用资产时请参考上游许可；不要把这个仿真模型视为与任意实机版本兼容。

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
