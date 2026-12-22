# DPA4C-Ascend-Inference · 压缩 .pt2 · HF32

[pt-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-fp32)　·　[pt-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-hf32)　·　[pt2-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-fp32)　·　**pt2-hf32**

[运行环境](docs/installation.md) · [H100 对照](docs/h100.md) · [输出精度](docs/validation.md) · [优化方法](docs/optimization.md) · [多卡与不同原子数](docs/scaling.md)

**单卡推理，昇腾 910C 的 MFU 为 13.692%，相当于 H100 拟合层 TF32 修改版的 377.56%。** 相同批量下，昇腾每步用时 20.391 ms，吞吐为 H100 的 **1.216 倍**。

两端加载相同的压缩表和权重，H100 沿用同一个 CUDA 导出包。

## H100 改了什么

本分支以 **TF32 拟合层修改版** 为主。两次都开启 `DP_TF32_INFER=1` 和 `DP_CUDA_INFER=2`。官方拟合层在自己的 cuBLAS 句柄上指定严格 FP32。我们只改了 [graph_fitting.cu 第 59 行](https://github.com/deepmodeling/deepmd-kit/blob/8cfd46e37448feca361ff3427a6c2b514ce5a2bb/source/op/pt/graph_fitting.cu#L52-L90)，将 `CUBLAS_PEDANTIC_MATH` 改成 `CUBLAS_TF32_TENSOR_OP_MATH`，允许拟合层的矩阵乘使用 TF32。

| H100 · 6,144 帧/卡 | 官方步时 | 修改后步时 | 每步节省 | 吞吐变化 | 官方 MFU | 修改后 MFU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单卡独立测量 | 31.684 ms | 24.802 ms | 6.882 ms | +27.75% | 2.839% | **3.626%** |
| 四卡同步测量 | 31.827 ms | 24.990 ms | 6.838 ms | +27.36% | 2.826% | **3.599%** |
| 八卡同步测量 | 31.884 ms | 25.030 ms | 6.854 ms | +27.39% | 2.821% | **3.593%** |

两列 MFU 均用稠密 TF32 峰值 **494.7 TFLOPS** 计算。两个版本使用同一份 CUDA 导出包和同一组卡。修改版的能量、力和维里均超过本项目的 FP32 误差限值。

[单行补丁](scripts/fit.patch) · [编译脚本](scripts/build_tf32_fit.sh) · [官方与修改版逐项对照](benchmarks/fitter_comparison.csv) · [上次发布的原版代码和数据](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/783820af50b421804cb42f2a86b6d8b63b676071)


## 四个分支的标准单卡对照

H100 的两个 FP32 分支保留官方实现，两个 TF32 对照都应用拟合层补丁。每行对照同一份权重和输入。未压缩模型在 H100 上逐边计算调制参数，昇腾在默认电荷和自旋下预先计算这部分结果。各自按对应路径计数，MFU 比值不等于推理速度比。昇腾用实测峰值，H100 用标称峰值。

| 分支 | 昇腾精度 | H100 矩阵精度 | 昇腾 MFU | H100 MFU | 相对 MFU | 昇腾步时 | H100 步时 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [pt-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-fp32) | FP32 | FP32（官方版） | 36.867% | 17.815% | 206.94% | 46.727 ms | 553.226 ms |
| [pt-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-hf32) | HF32 | TF32（拟合层修改版） | 20.239% | 3.084% | 656.29% | 47.147 ms | 432.839 ms |
| [pt2-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-fp32) | FP32 | FP32（官方版） | 23.945% | 20.965% | 114.21% | 21.049 ms | 31.676 ms |
| [pt2-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-hf32) | HF32 | TF32（拟合层修改版） | 13.692% | 3.626% | 377.56% | 20.391 ms | 24.802 ms |

## 本分支单卡结果

DPA4C-Plus · 非周期分子 · 每次同时输出能量、原子力和维里。两端使用相同的压缩表和模型参数，每步 6,144 帧，每帧 32 个原子，共 196,608 个原子、4,735,208 条有效有向边。

| 指标 | 昇腾 910C · HF32 | H100 80GB · TF32 拟合层修改版 |
| --- | ---: | ---: |
| **MFU** | **13.692%** | **3.626%** |
| 每步耗时 | 20.391 ms | 24.802 ms |
| 每秒帧数 | 301,317 | 247,723 |
| 每步逻辑 FLOP | 444,941,187,415 | 444,941,187,415 |
| 模型有效算力 | 21.821 TFLOPS | 17.940 TFLOPS |
| MFU 分母 | 159.3713 TFLOPS | 494.7 TFLOPS |

每个平台各取 4 张卡独立运行 2 轮。两端每轮预热 60 步、计时 1,200 步。步时包含重新构建邻居表、正向计算、求力、维里和逐帧能量回传。H100 使用二级 CUDA 融合，整批 6,144 帧一次完成。

**相对 MFU** 用昇腾 MFU 除以 H100 MFU，各自按对应路径统计逻辑计算量。实际速度看每秒帧数。昇腾用推理环境实测的矩阵乘峰值，H100 用项目标称峰值。两端都改用方阵实测峰值时，相对 MFU 为 **312.13%**，吞吐比不变。[逐轮结果](benchmarks/observations.csv) · [实测峰值与官方接口](docs/h100.md)

## 输出精度

对同一批 6,144 帧只比较一次完整推理输出。参考是相同模型的 CPU FP32 结果。相对误差以全部分量的差值 L₂ 范数除以参考 L₂ 范数。每次推理都从相同坐标开始，重复计时不累积误差。

| 输出 | 昇腾 RMSE | H100 RMSE | 昇腾相对误差 | H100 相对误差 | RMSE 上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 每原子能量（eV/原子） | 1.222e-04 | 8.253e-05 | 7.762e-06% | 5.243e-06% | 1.0e-05 |
| 力（eV/Å） | 1.027e-03 | 1.265e-03 | 3.788e-02% | 4.666e-02% | 1.0e-04 |
| 维里（eV） | 4.083e-03 | 4.571e-03 | 6.167e-02% | 6.903e-02% | 1.0e-03 |

昇腾三项均超限，H100 三项均超限。优化前后，力的相对差为 5.458e-03%。 [查看误差计算和优化前后对照](docs/validation.md)

## 增加卡数后，MFU 保持了多少

每卡处理 55,296 帧 32 原子分子。保持率使用本平台相同批量的单卡结果作分母。

| 卡数 | 每步总帧数 | 昇腾 MFU | H100 MFU | 相对 MFU | 吞吐比 | 昇腾 MFU 保持率 | H100 MFU 保持率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55,296 | 13.529% | 3.792% | 356.73% | 1.149× | 100.00% | 100.00% |
| 2 | 110,592 | 13.533% | 3.792% | 356.92% | 1.150× | 100.03% | 99.98% |
| 4 | 221,184 | 13.479% | 3.791% | 355.58% | 1.146× | 99.64% | 99.96% |
| 8 | 442,368 | 13.407% | 3.789% | 353.83% | 1.140× | 99.10% | 99.91% |

拟合层修改版已收录 37 组同步测量。各组仅列出已完成的卡数。[官方版原始记录](benchmarks/official)

[查看逐卡步时和测试方法](docs/scaling.md) · [下载对照数据](benchmarks/scaling.csv)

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
