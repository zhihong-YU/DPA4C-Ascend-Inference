# DPA4C-Ascend-Inference · 未压缩模型 .pt · HF32

[.pt · FP32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-fp32) · **.pt · HF32（当前分支）** · [.pt2 · FP32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-fp32) · [.pt2 · HF32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-hf32)

[H100 对照](docs/h100.md) · [验证方法](docs/validation.md) · [大批次与多卡](docs/scaling.md) · [运行环境](docs/installation.md) · [Benchmark 数据](benchmarks) · [单卡与多卡运行](#复核指标与运行推理)

**标准单卡测例下，昇腾 910C 的 MFU 为 20.239%，相当于 H100 TF32 的 656.29%。** 昇腾每步 47.147 ms，实际吞吐是 H100 的 **9.181 倍**。

## 标准单卡结果

2026-12-22 · DPA4C-Plus 未压缩模型 `.pt`。昇腾 910C 和 H100 使用相同的未压缩权重和输入，每步同时计算能量、原子力和维里。

**标准测例**　循环取用 11 个非周期分子构型，用固定的随机种子对坐标施加扰动。每步 6,144 帧，每帧 32 个原子，共 196,608 个原子和 4,735,208 条有效有向边。昇腾预热 60 步、计时 600 步，H100 预热 18 步、计时 75 步。各平台取 4 张卡，每张卡独立运行 2 次，表中列出 8 次运行的算术平均值。

| 指标 | 昇腾 910C · HF32 | H100 80GB · TF32 |
| --- | ---: | ---: |
| **MFU** | **20.239%** | **3.084%** |
| 每步耗时 | 47.147 ms | 432.839 ms |
| 吞吐 | 130,322 帧/秒 | 14,195 帧/秒 |
| 每步逻辑 FLOP | 1,520,685,740,855 | 6,603,363,952,953 |
| 模型有效算力 | 32.26 TFLOPS | 15.26 TFLOPS |
| MFU 分母 | 159.3713 TFLOPS | 494.7 TFLOPS |
| 独立运行次数 | 8 | 8 |

**如何读这组数据**　相对 MFU = 昇腾 MFU ÷ H100 MFU，实际速度看相同输入下的帧吞吐。在默认电荷和自旋下，昇腾复用按元素对预先计算的调制参数，H100 逐边计算，因此两端按各自的推理路径统计逻辑 FLOP。H100 将每步分为 3 批，每批 2,048 帧，拼接和同步均计时。

昇腾采用实测 HF32 矩阵乘峰值。H100 的框架和拟合层都允许矩阵乘使用 TF32，MFU 采用稠密 TF32 标称峰值。[计时范围、算子设置与计算方法](docs/h100.md)

**输出精度**　取一次完整推理的 6,144 帧，与同一模型的 CPU FP32 输出逐项比较。力的相对 L₂ 误差为昇腾 **0.04344%**、H100 **0.08399%**。两端的能量、力和维里 RMSE 均超过项目的 FP32 限值。[能量、力和维里的误差与判定方法](docs/validation.md)

## 测了哪些负载

下表固定每卡每步 55,296 帧，每帧 32 个原子。各卡独立处理不同的输入分片，吞吐按所有卡合计。相对 MFU 和相对吞吐均以相同卡数的 H100 为分母。

| 卡数 | 每卡帧数 | 每步总原子数 | 昇腾 MFU | H100 MFU | 相对 MFU | 相对吞吐 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55,296 | 1,769,472 | 20.388% | 3.074% | **663.29%** | 927.74% |
| 2 | 55,296 | 3,538,944 | 20.349% | 3.074% | **661.97%** | 925.89% |
| 4 | 55,296 | 7,077,888 | 20.083% | 3.074% | **653.32%** | 913.79% |
| 8 | 55,296 | 14,155,776 | 20.057% | 3.074% | **652.41%** | 912.52% |

- **固定每卡负载**　昇腾 8 卡吞吐达到同批量单卡的 **7.870 倍**，每卡 MFU 保留 **98.37%**。两端均以最早开始和最晚完成的时间计算整组耗时，含卡间等待。
- **固定总帧数**　将同一批 55,296 帧均分到各卡。昇腾从单卡的 441.899 ms 降至 8 卡的 56.668 ms，加速 **7.798 倍**。H100 同一批次加速 **7.982 倍**。
- **不同原子数**　分子、分子组合和碳团簇覆盖每帧 8 至 1,024 个原子。15 组负载均测了 1、2、4 卡，其中 6 组还测了 8 卡。[逐组步时、显存与多卡效率](docs/scaling.md)

## 复核指标与运行推理

[标准单卡](benchmarks/standard.csv) · [逐次计时](benchmarks/observations.csv) · [多卡与不同原子数](benchmarks/scaling.csv) · [计时与精度记录](benchmarks/evidence) · [昇腾配置](configs/ascend) · [H100 配置](configs/h100)

使用 Python 3.11 或更高版本即可从计时记录复算 MFU、相对吞吐和多卡效率，无需加速卡、模型和外部数据。默认核对仓库内的 CSV，使用 `--export` 可将复算结果写入新目录。

```bash
git clone --branch pt-hf32 https://github.com/zhihong-YU/DPA4C-Ascend-Inference.git
cd DPA4C-Ascend-Inference
python3 -B benchmarks/compare_h100.py
python3 -B benchmarks/compare_h100.py --export rebuilt
```

### 昇腾单卡

按[运行环境](docs/installation.md)配置 CANN、torch_npu、Triton Ascend、DeePMD-kit 和 FlagGems。设置本分支的模型路径。普通预测可先使用仓库生成的 32 原子碳团簇，标准单卡基准使用 `inference_n32.npz`。

```bash
export PT=/path/to/dpa4c.pt
source examples/env.sh
python -m pip install --no-deps --no-build-isolation .
python -m dpa4c_ascend.build
python -m examples.diamond example.npz
python -m dpa4c_ascend predict --model "$PT" --input example.npz --output prediction.npz

export FIXTURE=/path/to/inference_n32.npz
bash scripts/standard_ascend.sh "$PT" 0 single.json
```

[标准单卡脚本](scripts/standard_ascend.sh) 的三个参数依次为模型文件、逻辑卡号和新的结果文件。`single.json` 包含逐步耗时、MFU 和计时外的 CPU 精度校验结果。

### 昇腾多卡并行

沿用上面的模型和输入。每张卡启动一个进程，按完整帧分配任务。`BM32` 固定每张卡的帧数，`SMt32` 固定所有卡合计的帧数。

```bash
source examples/scaling.sh
python -m lab.runner configs/ascend/BM32.json --devices 4 --name per-card-4
python -m lab.runner configs/ascend/SMt32.json --devices 4 --name fixed-total-4
```

`--devices 4` 使用 0–3 号卡，覆盖 1、2、4 卡。如需复现表中的 8 卡结果，将 `--devices 4` 改为 `--devices 8`。每次运行使用新的 `--name`，逐卡记录写入 `measurements/runs/<name>/`。测试其他结构时替换[配置文件](configs/ascend)。例如 [8 原子碳团簇](configs/ascend/BD8.json) 只需要模型，[16 原子分子](configs/ascend/CM16.json) 还需将 `FIXTURE16` 设为 `training_source.npz` 的路径。

### H100 单卡与多卡

在独立的 CUDA 环境中，按 [H100 复测说明](docs/h100.md#如何在-h100-复测) 配好模型、输入文件和 CUDA 扩展。多卡计时前先在 CPU 上生成抽样参考。下例从 0 号卡开始，两种并行方式共用一份参考。

```bash
python -m cuda_bench.standard configs/h100/R32.json measurements/single --device 0 --probe
CUDA_VISIBLE_DEVICES="" DEVICE=cpu python -m cuda_bench.reference configs/h100/BM32.json
python -m cuda_bench.launch configs/h100/BM32.json measurements/large --devices 4 --first-device 0 --probe
python -m cuda_bench.launch configs/h100/SMt32.json measurements/fixed --devices 4 --first-device 0
```

## 推理实现

- **径向网络**　两个方向的边共用同一份距离和径向网络输出。标准批次共有 2,367,604 对有效距离，两条有向边分别保留各自的元素参数、方向向量和梯度。
- **求力与维里**　每步按当前坐标重建 6 Å 截断半径内的邻居表。按中心原子汇总各条边的梯度，同时累加维里。逐帧能量在主机端加上元素偏置并求和。
- **帧并行**　标准单卡将 6,144 帧分配给 7 条计算流，各流独立执行计算图。多卡测试在进程间分配完整帧，同一帧内的邻居和梯度保留在同一张卡。

### FlagGems 算子覆盖率

标准单卡采样中，1,077 次关联调用有 900 次匹配到 FlagGems 注册内核，按调用次数计为 **83.565%**。在 7,092 个设备任务中匹配到 5,692 个，按任务数计为 **80.259%**。[采样记录](benchmarks/evidence/coverage.json) · [算子实现](docs/optimization.md)

## 代码结构

```text
DPA4C-Ascend-Inference/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/              # 昇腾与 H100 的单卡、多卡测试配置
├── dpa4c_ascend/         # 模型加载、推理接口、计算图和算子
│   ├── kernels/          # Triton 算子与 FlagGems 调度
│   └── native/           # Ascend C 算子
├── lab/                  # 不同原子数与多卡并行测试
├── cuda_bench/           # H100 推理、计时与精度校验
├── benchmarks/           # 基准数据、原始计时与离线复算
├── examples/             # 环境配置和输入示例
├── scripts/              # 单卡测试、构建与校验脚本
├── tests/                # 单元测试
├── tools/                # 运行环境检查与运算量统计
└── docs/                 # 模型、输入、精度与多卡测量方法
```

[预测接口](dpa4c_ascend/engine.py) 处理每帧 32 个原子的非周期结构，电荷和自旋取默认值 `[0, 1]`。其他原子数由[扩展测试入口](lab/runner.py)运行。模型和原始分子数据需要[另行准备](docs/installation.md)。训练结果见 [DPA4C-Ascend-Train](https://github.com/zhihong-YU/DPA4C-Ascend-Train)。
