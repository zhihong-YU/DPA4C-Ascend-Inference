# DPA4C-Ascend-Inference · 未压缩 .pt · HF32

[pt-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt-fp32)　·　**pt-hf32**　·　[pt2-fp32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-fp32)　·　[pt2-hf32](https://github.com/zhihong-YU/DPA4C-Ascend-Inference/tree/pt2-hf32)

[运行环境](docs/installation.md) · [H100 对照](docs/h100.md) · [输出精度](docs/validation.md) · [优化方法](docs/optimization.md) · [多卡与不同原子数](docs/scaling.md)

**单卡推理，昇腾 910C 的 MFU 为 20.239%，相当于原生 H100 的 667.13%。** 相同批量下，昇腾每步用时 47.147 ms，吞吐为 H100 的 **9.333 倍**。

官方未压缩模型逐边计算原子对的调制参数，昇腾在默认电荷条件下提前计算并复用。两端每步逻辑计算量分别为 H100 的 6.603 TFLOP 和昇腾的 1.521 TFLOP。实际跟踪到 TF32 矩阵核，官方融合拟合层仍用 FP32。 [查看两种计数方式与官方 CUDA 设置](docs/h100.md)

## 标准单卡结果

DPA4C-Plus · 非周期分子 · 每次同时输出能量、原子力和维里。两端使用相同的未压缩权重，每步 6,144 帧，每帧 32 个原子，共 196,608 个原子、4,735,208 条有效有向边。

| 指标 | 昇腾 910C · HF32 | 原生 H100 80GB · TF32 |
| --- | ---: | ---: |
| **MFU** | **20.239%** | **3.034%** |
| 每步耗时 | 47.147 ms | 439.988 ms |
| 每秒帧数 | 130,322 | 13,964 |
| 每步逻辑 FLOP | 1,520,685,740,855 | 6,603,363,952,953 |
| 模型有效算力 | 32.256 TFLOPS | 15.008 TFLOPS |
| MFU 分母 | 159.3713 TFLOPS | 494.7 TFLOPS |

每个平台各取 4 张卡独立运行 2 轮。昇腾每轮预热 60 步、计时 600 步，H100 每轮预热 18 步、计时 75 步。步时包含重新构建邻居表、正向计算、求力、维里和逐帧能量回传。H100 启用官方二级 CUDA 融合，直接调用未压缩模型，按显存预算分成 3 批，每批 2,048 帧，三批与拼接全部计时。

**相对 MFU** 用昇腾 MFU 除以 H100 MFU，各自按对应路径统计逻辑计算量。实际速度看每秒帧数。昇腾用推理环境实测的矩阵乘峰值，H100 用项目标称峰值。两端都改用方阵实测峰值时，相对 MFU 为 **551.52%**，吞吐比不变。[逐轮结果](benchmarks/observations.csv) · [实测峰值与官方接口](docs/h100.md)

## 输出精度

对同一批 6,144 帧只比较一次完整推理输出。参考是相同模型的 CPU FP32 结果。相对误差以全部分量的差值 L₂ 范数除以参考 L₂ 范数。每次推理都从相同坐标开始，重复计时不累积误差。

| 输出 | 昇腾 RMSE | H100 RMSE | 昇腾相对误差 | H100 相对误差 | RMSE 上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 每原子能量（eV/原子） | 1.145e-04 | 1.116e-04 | 7.271e-06% | 7.090e-06% | 1.0e-05 |
| 力（eV/Å） | 1.178e-03 | 2.006e-03 | 4.344e-02% | 7.397e-02% | 1.0e-04 |
| 维里（eV） | 4.491e-03 | 6.817e-03 | 6.783e-02% | 1.030e-01% | 1.0e-03 |

昇腾三项均超限，H100 三项均超限。优化前后这批结构的能量、力和维里逐项相同。 [查看误差计算和优化前后对照](docs/validation.md)

## 增加卡数后，MFU 保持了多少

每卡处理 55,296 帧 32 原子分子。保持率使用本平台相同批量的单卡结果作分母。

| 卡数 | 每步总帧数 | 昇腾 MFU | H100 MFU | 相对 MFU | 吞吐比 | 昇腾 MFU 保持率 | H100 MFU 保持率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55,296 | 20.388% | 3.025% | 674.02% | 9.428× | 100.00% | 100.00% |
| 2 | 110,592 | 20.349% | 3.025% | 672.72% | 9.409× | 99.81% | 100.00% |
| 4 | 221,184 | 20.083% | 3.025% | 663.99% | 9.287× | 98.51% | 99.99% |
| 8 | 442,368 | 20.057% | 3.025% | 663.11% | 9.275× | 98.37% | 99.99% |

**负载不同，吞吐比也会变化。** 在 8 卡上，每卡 55,296 帧的 32 原子分子，昇腾吞吐为 H100 的 **9.275 倍**。每卡 1,232 帧的 256 原子碳团簇，两端步时分别为 502.458 ms 和 2024.203 ms，昇腾吞吐为 H100 的 **4.029 倍**。两组的结构、邻居数和帧数都不同。 这两组 H100 每个窗口预热 1 步、计时 3 步，共测两个窗口。

如果全机总帧数固定为 55,296，昇腾从 1 卡到 8 卡的耗时为 441.899 → 56.668 ms，加速 **7.798 倍**。H100 同批次加速 **7.979 倍**。[查看 8 至 1,024 原子测例](docs/scaling.md) · [全部 60 组对照](benchmarks/scaling.csv)

## 昇腾优化

同卡对照下，步时由 102.879 ms 缩短到 **47.147 ms**，MFU 从 9.280% 提高到 **20.239%**。两条方向相反的边共用一次径向网络计算，保留两条方向各自的角向特征和梯度。按中心原子类型预排参数，避免在各条边上重复读取与转换。

分项测试中，「共用径向值和导数」一组每步节省 20.591 ms。其他改动的实现、分段收益以及 FlagGems 和 Ascend C 的分工见[优化说明](docs/optimization.md)。

## 快速开始

若只想复算表格，下载本分支后使用 Python 3.11 或更高版本，无需加速卡、模型和第三方库。

```bash
git clone --branch pt-hf32 --single-branch https://github.com/zhihong-YU/DPA4C-Ascend-Inference.git
cd DPA4C-Ascend-Inference
python benchmarks/compare_h100.py
```

在已安装 CANN、torch_npu、DeePMD-kit、FlagGems 和昇腾 Triton 的环境中，准备与本分支匹配的模型，先用自带的碳团簇示例跑一次。模型权重和原始分子数据需要另行准备。

```bash
export PT=/path/to/dpa4c.pt
source examples/env.sh
python -m pip install --no-deps --no-build-isolation .
python -m dpa4c_ascend.build
python -m examples.diamond example.npz
python -m dpa4c_ascend predict --model "$PT" --input example.npz --output prediction.npz
```

[模型和数据要求](docs/installation.md) · [预测接口](dpa4c_ascend/engine.py) · [命令行](dpa4c_ascend/cli.py) · [多原子数测试](lab/runner.py) · [单元测试](tests)

常规预测接口处理每帧 32 个原子的非周期结构，限默认电荷与自旋。不同原子数使用独立测试入口。本仓库聚焦推理，训练工作见 [DPA4C-Ascend-Train](https://github.com/zhihong-YU/DPA4C-Ascend-Train)。
