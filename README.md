# DPA4C-Ascend-Inference · 压缩 .pt2 · HF32

[pt-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-fp32)　·　[pt-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-hf32)　·　[pt2-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-fp32)　·　**pt2-hf32**

[运行环境](docs/installation.md) · [H100 对照](docs/h100.md) · [输出精度](docs/validation.md) · [优化方法](docs/optimization.md) · [多卡与不同原子数](docs/scaling.md)

**单卡推理，昇腾 910C 的 MFU 为 13.692%，相当于原生 H100 的 65.32%。** 相同批量下，昇腾每步用时 20.391 ms，吞吐为 H100 的 **1.554 倍**。

H100 上，TF32 开关会影响初始化时的电荷与自旋常量。压缩模型的稳态拟合仍使用 FP32。**这里的 H100 分母采用实际运行的 FP32 峰值。** [核名与源码核对](docs/h100.md)


## 四个分支的标准单卡对照

每行对照同一份权重和输入。未压缩模型在 H100 上逐边计算调制参数，昇腾在默认电荷和自旋下预先计算这部分结果。各自按对应路径计数，MFU 比值不等于推理速度比。昇腾用实测峰值，H100 用标称峰值。

| 分支 | 昇腾精度 | H100 矩阵精度 | 昇腾 MFU | H100 MFU | 相对 MFU | 昇腾步时 | H100 步时 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [pt-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-fp32) | FP32 | FP32 | 36.867% | 17.815% | 206.94% | 46.727 ms | 553.226 ms |
| [pt-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-hf32) | HF32 | TF32 | 20.239% | 3.034% | 667.13% | 47.147 ms | 439.988 ms |
| [pt2-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-fp32) | FP32 | FP32 | 23.945% | 20.965% | 114.21% | 21.049 ms | 31.676 ms |
| [pt2-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-hf32) | HF32 | FP32（开启 TF32） | 13.692% | 20.960% | 65.32% | 20.391 ms | 31.684 ms |

## 本分支单卡结果

DPA4C-Plus · 非周期分子 · 每次同时输出能量、原子力和维里。两端使用相同的压缩表和模型参数，每步 6,144 帧，每帧 32 个原子，共 196,608 个原子、4,735,208 条有效有向边。

| 指标 | 昇腾 910C · HF32 | 原生 H100 80GB · FP32 |
| --- | ---: | ---: |
| **MFU** | **13.692%** | **20.960%** |
| 每步耗时 | 20.391 ms | 31.684 ms |
| 每秒帧数 | 301,317 | 193,915 |
| 每步逻辑 FLOP | 444,941,187,415 | 444,941,187,415 |
| 模型有效算力 | 21.821 TFLOPS | 14.043 TFLOPS |
| MFU 分母 | 159.3713 TFLOPS | 67 TFLOPS |

每个平台各取 4 张卡独立运行 2 轮。两端每轮预热 60 步、计时 1,200 步。步时包含重新构建邻居表、正向计算、求力、维里和逐帧能量回传。H100 使用官方二级 CUDA 融合，整批 6,144 帧一次完成。

**相对 MFU** 用昇腾 MFU 除以 H100 MFU，各自按对应路径统计逻辑计算量。实际速度看每秒帧数。昇腾用推理环境实测的矩阵乘峰值，H100 用项目标称峰值。两端都改用方阵实测峰值时，相对 MFU 为 **46.96%**，吞吐比不变。[逐轮结果](benchmarks/observations.csv) · [实测峰值与官方接口](docs/h100.md)

## 输出精度

对同一批 6,144 帧只比较一次完整推理输出。参考是相同模型的 CPU FP32 结果。相对误差以全部分量的差值 L₂ 范数除以参考 L₂ 范数。每次推理都从相同坐标开始，重复计时不累积误差。

| 输出 | 昇腾 RMSE | H100 RMSE | 昇腾相对误差 | H100 相对误差 | RMSE 上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 每原子能量（eV/原子） | 1.222e-04 | 7.011e-05 | 7.762e-06% | 4.454e-06% | 1.0e-05 |
| 力（eV/Å） | 1.027e-03 | 6.304e-04 | 3.788e-02% | 2.325e-02% | 1.0e-04 |
| 维里（eV） | 4.083e-03 | 2.444e-03 | 6.167e-02% | 3.691e-02% | 1.0e-03 |

昇腾三项均超限，H100 三项均超限。优化前后，力的相对差为 5.458e-03%。 [查看误差计算和优化前后对照](docs/validation.md)

## 增加卡数后，MFU 保持了多少

每卡处理 55,296 帧 32 原子分子。保持率使用本平台相同批量的单卡结果作分母。

| 卡数 | 每步总帧数 | 昇腾 MFU | H100 MFU | 相对 MFU | 吞吐比 | 昇腾 MFU 保持率 | H100 MFU 保持率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55,296 | 13.529% | 21.726% | 62.27% | 1.481× | 100.00% | 100.00% |
| 2 | 110,592 | 13.533% | 21.724% | 62.29% | 1.482× | 100.03% | 99.99% |
| 4 | 221,184 | 13.479% | 21.718% | 62.06% | 1.476× | 99.64% | 99.97% |
| 8 | 442,368 | 13.407% | 21.715% | 61.74% | 1.469× | 99.10% | 99.95% |

**负载不同，吞吐比也会变化。** 在 8 卡上，每卡 55,296 帧的 32 原子分子，昇腾吞吐为 H100 的 **1.469 倍**。每卡 1,232 帧的 256 原子碳团簇，两端步时分别为 184.159 ms 和 82.403 ms，昇腾吞吐为 H100 的 **0.447 倍**。两组的结构、邻居数和帧数都不同。

如果全机总帧数固定为 55,296，昇腾从 1 卡到 8 卡的耗时为 190.757 → 24.442 ms，加速 **7.805 倍**。H100 同批次加速 **7.892 倍**。[查看 8 至 1,024 原子测例](docs/scaling.md) · [全部 60 组对照](benchmarks/scaling.csv)

## 昇腾优化

同卡对照下，步时由 22.525 ms 缩短到 **20.391 ms**，MFU 从 12.395% 提高到 **13.692%**。从同一份五次压缩表预计算带截断函数的三次 Hermite 表，推理时一次读取同时得到函数值与导数。重排角向特征和拟合网络输入，让不同计算流并行处理彼此独立的帧。

分项测试中，「重排角向特征、拟合计算和分流」一组每步节省 0.569 ms。其他改动的实现、分段收益以及 FlagGems 和 Ascend C 的分工见[优化说明](docs/optimization.md)。

## 快速开始

若只想复算表格，下载本分支后使用 Python 3.11 或更高版本，无需加速卡、模型和第三方库。

```bash
git clone --branch pt2-hf32 --single-branch https://github.com/zhihong-YU/DPA4C-Ascend-Inference.git
cd DPA4C-Ascend-Inference
python benchmarks/compare_h100.py
```

在已安装 CANN、torch_npu、DeePMD-kit、FlagGems 和昇腾 Triton 的环境中，准备与本分支匹配的模型，先用自带的碳团簇示例跑一次。模型权重和原始分子数据需要另行准备。

```bash
export PT2=/path/to/dpa4c.pt2
source examples/env.sh
python -m pip install --no-deps --no-build-isolation .
python -m dpa4c_ascend.build
python -m examples.diamond example.npz
python -m dpa4c_ascend predict --model "$PT2" --input example.npz --output prediction.npz
```

[模型和数据要求](docs/installation.md) · [预测接口](dpa4c_ascend/engine.py) · [命令行](dpa4c_ascend/cli.py) · [多原子数测试](lab/runner.py) · [单元测试](tests)

常规预测接口处理每帧 32 个原子的非周期结构，限默认电荷与自旋。不同原子数使用独立测试入口。本仓库聚焦推理，训练工作见 [DPA4C-Ascend-Train](https://github.com/zhihong-YU/DPA4C-Ascend-Train)。
