# HGNet

**Hypergraph Learning for Dynamic Heterogeneous Wireless Network Performance Prediction**

HGNet 根据无线网络快照预测各终端（STA）的吞吐量。模型把经过同一条流路径的节点、接入同一接入点（AP）的设备和直接相连的节点分别组织成三类超边，在节点和超边之间传递信息，再通过 LSTM 和回归层输出预测值。FedHGT 在此基础上，按各子图与全局结构的相似度加权聚合客户端模型。

仓库已附带测试数据，可完成训练、验证和测试，只有重新生成数据时才需要 ns-3。

## 快速开始

### 安装环境

| 用途 | 版本与依赖 |
| --- | --- |
| HGNet 和 FedHGT 示例 | Python 3.11.8、NumPy 1.26.4、PyTorch 2.2.1（CPU） |
| 生成数据 | ns-3.38、GCC/G++ 9 或更高、CMake 3.10 或更高、Make、Python 3，使用 Linux 或 WSL2 |

用 Git 获取代码，用 Conda 创建独立环境。以下命令均从仓库根目录运行。

```bash
git clone https://github.com/lusa-hub/HGNet.git
cd HGNet
conda create -n hgnet python=3.11.8 -y
conda activate hgnet
python -m pip install numpy==1.26.4
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -c "import sys, numpy, torch; print(sys.version.split()[0], numpy.__version__, torch.__version__)"
```

其他平台或 CUDA 版本可查阅 [PyTorch 2.2.1 安装说明](https://pytorch.org/get-started/previous-versions/#v221)。主模型不依赖 PyG、DGL 或 ns-3 的 Python 绑定。

### 直接跑一轮

在 Bash 或 PowerShell 中整段复制下方命令。它直接调用 [HGNet 的训练和推理函数](model/hgnet.py)，无需改动源文件。

```bash
python -c "
import sys
import torch
sys.path.insert(0, 'test')
from process_hypergraph_data import parse_xml_data
from model.hgnet import PredNet, process_simulation_data, train, infer

torch.set_num_threads(1)
torch.manual_seed(42)
frames = parse_xml_data('data/mix.xml')
X, y, edges, attrs = process_simulation_data(frames)
a = int(0.6 * len(X))
b = a + int(0.2 * len(X))
def split(i, j):
    return X[i:j], edges[i:j], attrs[i:j], y[i:j]

net = PredNet(7, 7, 128)
opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)
print('frames:', a, b-a, len(X)-b, flush=True)
print('train MSE: %.5f' % train(net, *split(0, a), opt, 16))
print('val MSE:   %.5f' % infer(net, *split(a, b), 16))
print('test MSE:  %.5f' % infer(net, *split(b, None), 16))
"
```

## 数据与模型配置

[XML 解析器](test/process_hypergraph_data.py) 按文件顺序读取 `<root>` 下的 `<simulation>`。每个元素代表一个快照。
### 选择数据集

仓库中每份 XML 的全部快照统计。

| 数据文件 | 流量模型 |  每帧 AP + STA | `EdgeModel.max_nodes` | `NodeModel.max_nodes_per_edge` |
| --- | --- | ---:  | ---: | ---: |
| [mix.xml](data/mix.xml) | 混合流量 | 4 + 16 | 5 | 4 |
| [onoff.xml](data/onoff.xml) | On-Off | 11 + 121 | 12 | 11 |
| [possion.xml](data/possion.xml) | Poisson | 11 + 121 | 12 | 11 |
| [constant.xml](data/constant.xml) | Constant | 8 + 64 | 9 | 8 |
| [me.xml](data/me.xml) | Modulated Exponentials  | 11 + 121 | 12 | 11 |
| [ae.xml](data/ae.xml) | Autocorrelated Exponentials  | 11 + 121 | 12 | 11 |

Poisson 数据在仓库中的文件名为 `possion.xml`。

## 训练与评估

要查看逐轮日志、选择验证集上表现最好的模型或增加训练轮数，请使用 [`model/hgnet.py`](model/hgnet.py) 的主程序。

1. 在 `if __name__ == "__main__":` 中，将原来读取路径的一行替换为下方三行，保持原有缩进。
2. 按[数据表](#选择数据集)设置两个容量。
3. 按下方命令把 `test/` 加入模块搜索路径，再启动训练。

```python
    torch.set_num_threads(1)
    torch.manual_seed(42)
    simulations = parse_xml_data("data/mix.xml")
```

**Linux / macOS（Bash）**

```bash
PYTHONPATH="$PWD/test" python model/hgnet.py
```

**Windows（PowerShell）**

```powershell
$env:PYTHONPATH = "$PWD\test"
python model/hgnet.py
```

主程序按文件顺序将前 60% 用于训练、接下来 20% 用于验证、剩余部分用于测试。默认使用 CPU、`batch_size=16`、两层 LSTM、隐藏维度 128、Dropout 0.5，以及 Adam（`lr=0.001`、`weight_decay=1e-5`）。

## 联邦学习

[`fed/fedhgt.py`](fed/fedhgt.py) 在单机上模拟客户端训练和服务端聚合。

在 `fed/fedhgt.py` 中按下表修改相应位置。

| 位置 | 小实验配置 |
| --- | --- |
| `create_subgraphs` | 与每帧的 AP、STA 总数对应 |
| `SubgraphClient.__init__` 和主程序的 `global_model` | 与当前预处理输出对齐，保留原有的 `.to(device)` 调用 |
| 主程序开头 | 用下方代码替换原有的 `device` 和 `simulations` 赋值 |
| 主程序训练参数 | 设置num_subgraphs、num_rounds、local_epochs |

```python
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cpu")
    simulations = parse_xml_data("data/mix.xml")[:10]
```

```bash
# Bash
PYTHONPATH="$PWD/test:$PWD/model" python fed/fedhgt.py
```

```powershell
# PowerShell
$env:PYTHONPATH = "$PWD\test;$PWD\model"
python fed/fedhgt.py
```

## 仿真数据生成

已有 XML 可以直接用于上面的实验。需要生成新样本时，使用 [ns-3.38](https://www.nsnam.org/releases/ns-3-38/) 和 [`ns3/create_data.cc`](ns3/create_data.cc)。

### 编译和运行

在 Ubuntu 上准备构建工具。从 HGNet 根目录运行以下 Bash 命令，使用独立的构建目录和输出目录。ns-3 的配置、编译和仿真均以普通用户身份执行。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git python3

HGNET="$PWD"
BUILD_DIR=$(mktemp -d)
OUT=$(mktemp -d)
git clone --depth 1 --branch ns-3.38 https://gitlab.com/nsnam/ns-3-dev.git "$BUILD_DIR/ns-3.38"
cd "$BUILD_DIR/ns-3.38"
cp "$HGNET/ns3/create_data.cc" scratch/create_data.cc
./ns3 configure --disable-werror
./ns3 build
./ns3 run scratch/create_data --cwd="$OUT" > /dev/null
grep -c '<simulation ' "$OUT/lusa6.xml"
```

源程序会打印逐包跟踪信息，命令将标准输出丢弃，错误仍会显示。

## 对比实验与绘图

下表列出各入口在主环境之外导入的包。建议为需要不同 PyTorch 版本的图学习库单独建环境。

| 入口 | 额外依赖及注意事项 |
| --- | --- |
| [`model/mlp.py`](model/mlp.py) | 无额外依赖 |
| [`model/SINR.py`](model/SINR.py) | `scikit-learn`，拟合单变量线性回归 |
| [`model/xgboost.py`](model/xgboost.py) | `xgboost`、`scikit-learn`。 |
| `model/GCN.py`、`TGAT.py`、`atari.py`、`hetoGNN.py` | `torch-geometric` |
| `model/htnet.py`、`fed/fedgnn.py` | `torch-geometric`、`dgl` |
| `model/dcrnn.py` | `torch-geometric`、`torch-geometric-temporal` |
| `model/hgcn.py` | `dhg`。`process_hypergraph_data`  |
| [`test/performance_prediction.py`](test/performance_prediction.py) | `dhg`、`torch-geometric`，独立的实验脚本 |
| [`test/draw.py`](test/draw.py) | `matplotlib` |

[`fed/`](fed/) 还包含 FedAvg、FedProx、FedGTA、FedFGCL 等脚本。部分脚本指定了固定的 CUDA 设备和日志路径，启动前应同步修改客户端和服务端的设备、输入维度以及日志文件位置。
