# 压缩 .pt2 · FP32 的运行环境

[返回本分支首页](../README.md) · [H100 实验](h100.md) · [误差定义](validation.md)

## 先核对环境

| 项目 | 本次昇腾环境 |
| --- | --- |
| 设备 | Ascend 910C，运行时型号 Ascend910_9382，每个逻辑设备 64 GiB |
| 系统 | Linux aarch64，CANN 9.0.0，Python 3.11.15 |
| 计算库 | PyTorch 2.10.0+cpu，torch_npu 2.10.0，昇腾版 Triton 3.5.1 |
| 推理依赖 | DeePMD-kit 3.2.0 项目构建，FlagGems 昇腾后端，NumPy 2.4.4，ASE 3.29.0，SciPy |
| 编译 | g++、bisheng、Python 开发头文件、对应版本的 CANN 环境 |

模型与算子依赖特定版本的描述符、查表接口和 `triton.experimental.tle.language`。实测版本和关键模块的 SHA-256 见 [environment.json](environment.json)。实测环境的三个 DeePMD 关键模块与 [官方 3.2.0 源码](https://github.com/deepmodeling/deepmd-kit/tree/8cfd46e37448feca361ff3427a6c2b514ce5a2bb) 逐字节一致。FlagGems 由源码加载，保留了两个关键模块的摘要。通用依赖见 [requirements.txt](../requirements.txt)。

请在可使用 CANN 的新终端中执行。若 DeePMD 和 FlagGems 已安装，可以省略前两行。

```bash
export DEEPMD_SRC=/path/to/deepmd-runtime
export FLAGGEMS_SRC=/path/to/FlagGems/src
source examples/env.sh
python -m pip install --no-deps --no-build-isolation .
python tools/doctor.py --check
python -m dpa4c_ascend.build
```

`doctor.py --check` 会读取设备并比较本机环境与记录，发现差异时退出码为 2。只想查看本机配置可省略 `--check`。原生算子缓存在 `$XDG_CACHE_HOME/dpa4c-ascend` 或 `~/.cache/dpa4c-ascend`。首次运行还需编译 Triton 算子并捕获计算图。更换工具链后可执行 `python -m dpa4c_ascend.build --force`。

## 模型与输入

本分支使用带有原始五次压缩表的 dpa4c_canonical 归档。只读取归档中的 DeePMD 模型定义、参数和压缩表。包内为其他架构编译的程序不会在昇腾上执行。原始模型由 deepmodelingcommunity 发布，名称为 [DPA4C-Plus-OMol25-100M-v20260820.pt](https://huggingface.co/deepmodelingcommunity/DPA4C-OMol/blob/main/DPA4C-Plus-OMol25-100M-v20260820.pt)。[模型发布页](https://huggingface.co/deepmodelingcommunity/DPA4C-OMol) 标注的许可为 CC BY-NC 4.0。请按发布页说明取得可信权重。本次压缩归档由项目从原始模型导出，使用 DeePMD 的 enable_compression(5, 0.01, 0.1, -1)，最小邻居距离设为 0。原始归档需另行准备。不同工具链会影响二进制指纹。仓库没有附带模型、原始分子数据或第三方二进制包。若两份模型都已备好，可设置 `PT` 和 `PT2`，在独立的 CPU 环境中运行 `CUDA_VISIBLE_DEVICES="" DEVICE=cpu python -m scripts.verify_weights`，逐项对比参数。

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| `.pt2` | 本分支测量所用模型 | `e785f49a50bfe4e771313546c8e7c8300affb3182449c67b6d4326482791f1dc` |
| `inference_n32.npz` | 32 原子分子及由它们组成的大结构 | `134ff359a7b302200eae1af82136fc451f07843766879cbd3cc09d1e7b769776` |
| `training_source.npz` | 16 原子构型，仅使用坐标、元素类型、电荷和自旋 | `9332345715a125c7aa79381332eb1a7f7042a297c7945eb260e2c377bb554d8a` |

普通预测可使用兼容的`.pt2`文件。标准 MFU 只针对登记过的模型和输入。缺少原始分子数据时，可以先用仓库内的生成器测试碳团簇。

```bash
export PT2=/path/to/dpa4c.pt2
python -m examples.diamond example.npz
python -m dpa4c_ascend predict --model "$PT2" --input example.npz --output prediction.npz
python -m dpa4c_ascend verify --model "$PT2" --input example.npz --report error.json
```

命令行拒绝覆盖已有文件。`verify` 在计时外做 CPU 参考计算。加入 `--require-limits` 后，若任一绝对误差超限，退出码为 2。

### 输入与返回值

一次可以输入多帧非周期结构，每帧固定 32 个原子。截断半径 6 Å，描述符 128 通道，最高角动量为 3。只支持默认电荷和自旋 [0, 1]。同批最多有 35 种元素。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| coord | [B, 32, 3] | 浮点坐标，单位 Å |
| Z | [32] 或 [B, 32] | 整数原子序数 |
| atype | [32] 或 [B, 32] | 模型元素表中从零开始的下标，和 Z 二选一 |
| charge_spin | [2] 或 [B, 2] | 可选，每帧均为 [0, 1] |
| energy | [B] | 输出总能量，含元素偏置，单位 eV |
| force | [B, 32, 3] | 原子力，单位 eV/Å |
| virial | [B, 3, 3] | 维里，单位 eV |

```python
import os
import numpy as np
from dpa4c_ascend import Predictor

predictor = Predictor(os.environ["PT2"], device=0)
with np.load("example.npz", allow_pickle=False) as batch:
    result = predictor.predict(batch)
print(result["energy"][0], result["force"].shape)
print(predictor.last_fallback_frames)
```

每个进程使用一张逻辑卡。连续处理多个请求时复用同一个 Predictor。首次建图需要建立对坐标求导的路径，请在 `torch.inference_mode()` 外调用。返回的数组可以跨调用保存。原子间距小于 0.5 Å 时只对相应帧用 CPU 复算，帧编号可从 `last_fallback_frames` 查看。性能测试遇到短距离告警会终止。

## 标准单卡与扩展测试

```bash
export FIXTURE=/path/to/inference_n32.npz
export FIXTURE16=/path/to/training_source.npz
bash scripts/standard_ascend.sh "$PT2" 0 single.json
source examples/scaling.sh
python -m lab.runner configs/ascend/BM32.json --devices 8 --name molecule32
python -m lab.runner configs/ascend/SMt32.json --devices 8 --name fixed32
```

标准单卡的脚本会加载 `examples/env.sh`。扩展测试请先加载 `examples/scaling.sh`，它将内存分配器的 `expandable_segments` 设为 `False`，并将仓库根目录加入 Python 搜索路径。

标准单卡先预热 60 步，再计时 1,200 步。标准表来自 4 张卡各 2 次独立启动，每次使用同一份输入。`lab.runner` 是多尺寸与多卡测试入口，独立于 32 原子预测接口。要复现碳团簇，可选 `configs/ascend/BD8.json` 等配置，只需模型，无需两个分子数据文件。

扩展测试默认使用 1 张卡，设备编号从 0 连续排列。每张卡一个进程，数据交换与计时都在同一节点。多卡测试使用空闲设备和共享目录，输出写入 `measurements/runs/`，复测时请换一个输出名。请保留 Python 断言。设备已占用、输入摘要不符、显存余量不足或输出检查失败，程序都会报错。
