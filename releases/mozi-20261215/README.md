# MOZI 高速换脚仿真与训练权重

2026 年 12 月 15 日完成仿真，12 月 16 日归档。[查看三栏回放](transfer.mp4)。左栏为上轮高速档，中栏为调整版，右栏为调整版的足底特写。前 8 秒按实速播放，其后为 5 倍速。

## 5 米直道复验

两版各使用 12 个相同的留出种子（90201 至 90212），每次只在起点复位，连续走两段各 64 步。两版都完成了 12 次。表中速度按整段纵向净位移除以总时间计算，侧偏与偏航取首次越过 5 米线时的绝对值。

| 指标 | 上轮 long | 本轮 transfer |
|---|---:|---:|
| 全程速度中位数 | 7.06 cm/s | 7.16 cm/s |
| 过线侧偏中位数 | 2.63 cm | 1.38 cm |
| 过线偏航中位数 | 4.33° | 3.07° |
| 有效摆腿 | 1395/1536 | 1432/1536 |
| 连续三拍净空中位数 | 8.15 mm | 9.09 mm |

有效摆腿要求连续 3 个控制拍同时满足摆脚离地超过 5 mm、摆脚载荷低于体重的 10%、支撑脚载荷高于 50%。新版仍有 104 个窗口未达标。另按每拍 5 个物理子步的平均载荷复核时，新版为 1536/1536。平均值会掩盖短时卸载，主指标仍使用瞬时载荷。

- [逐条对照](test5.json) 按种子交替保存 long 和 transfer。at3、at5 依次记录过线秒数、有符号侧偏（厘米）、偏航（度）及此前最大绝对侧偏（厘米）。
- [复核摘要](test5-audit.json) 的两个元素分别对应 long 和 transfer。[故障回归](test5fix.json) 另含 12 条开发阶段样本，未计入留出组。
- 本轮保留了起步与收步动作，在中段调整髋膝踝联动和航向反馈。高速档限独立长直道仿真，未经室内高速导航或实机验收。

## 模型文件

| 文件 | 用途 |
|---|---|
| [mozi.pt](mozi.pt) | MOZI 自训 Tiny SONIC 检查点。50 Hz、19 轴，状态字典在 agent 字段中 |
| [contact-model.npz](contact-model.npz) | 虚拟足底接触估计，含关节顺序和归一化参数 |
| [load-model.npz](load-model.npz) | 虚拟承重估计，配合动态重力补偿 |
| [pilot.pt](pilot.pt) | 室内导航的自训上层网络，使用缩小的 GR00T N1.7 动作头，170,888 个参数。上限 5 Hz，未参与表中直道复验 |

本次步态调整沿用了此前训练好的权重。上层模型使用本项目的视觉特征与中文字符嵌入，未包含 NVIDIA 完整预训练主干。动作头代码来自 [Isaac GR00T 固定版本](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f)，见 [上游许可](LICENSE-NVIDIA)。

## 复现

将本目录复制到独立目录，校验后在其中解压 [runtime.zip](runtime.zip)。压缩包保留了本版对应的 Python 模块与运行脚本，权重、动作参考和配置存放在包外同一目录。未包含上游机器人网格、Python 环境和全部逐帧轨迹。

环境使用 Linux、Python 3.12、PyTorch 2.9.1 CPU、MuJoCo、NumPy、SciPy 和项目的 BAM 依赖。额外运行室内导航需 EGL、diffusers 0.35.1、transformers 4.57.3、huggingface_hub 0.36.0、safetensors 0.6.2、tokenizers 0.22.1。将 MOZI_UPSTREAM 和 MOZI_PYTHON 分别设为本机 mozi_rl 上游目录和 Python 解释器路径。

```bash
sha256sum -c SHA256SUMS
unzip -o runtime.zip
MOZI_WORKERS=1 MOZI_GAIT=transfer MOZI_SEED=90201 bash batch.sh example straight.py
MOZI_WORKERS="28 24 20 16" bash batch.sh audit5 freeze.py
"$MOZI_PYTHON" summary5.py audit5
```

每批仿真由 batch.sh 先检查 CPU、可用内存和交换写入。单条对照可将 MOZI_GAIT 设为 long。批量命令用 audit5 前缀生成回归和留出组轨迹，可据此重算摘要。
