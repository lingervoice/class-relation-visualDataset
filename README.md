# MS-CRD · 图像数据集类别诊断

给定按观测标签分组的图像，MS-CRD 同时检测类别语义混入与视觉退化，输出类别风险排序和 C、S、V、A 四状态判决。这里抽取了冻结主方法 Full（历史代码中的 Split）、六个对照、固定场景生成器、两阶段校准、配对统计和 F20 解释实验。

| 入口 | 内容 |
|---|---|
| [方法与数据规范](docs/protocol.md) | 数学定义、数据隔离、预处理、缺陷生成、指标 |
| [F20 类别](configs/F20.csv) | 连续索引、WNID、ImageNet 索引和英文名称 |
| [实验清单](configs/plan.json) | 20 类、40 个有向类对、场景与批次种子 |
| [固定参数](configs/protocol.json) | 划分数量、退化、校准、E1/E2 设置 |
| [实验计划和结果索引](docs/experiments.md) | 运行顺序、对照、统计单位、异常与限制 |
| [主结果](results/main/main.csv) | 5 个面板 × 7 种方法 × 4 个工作点 |
| [E1 配对差](results/E1/contrasts.csv) · [E2 重划分](results/E2/summary.csv) | 低置信度供体与批次误报敏感性 |

## 快速验证

从仓库根目录执行。推荐 Linux、Python 3.10、g++、GNU Make。仅测试场景和求解器不需要数据与 GPU。请保持 Python 断言开启。

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh test
bash run.sh scenes
bash run.sh figures
~~~

核心代码见 [core.py](mscrd/core.py)、[kernel.py](mscrd/kernel.py)、[batch.cpp](mscrd/batch.cpp)。程序现场编译 CPU 求解器。图表命令使用已随仓库提供的 CSV，写到 work/figures。更换输出位置可用 bash run.sh figures work/figures2。

## 从本地数据运行

需要自行准备有使用权限的 ImageNet ILSVRC 2012 和 CIFAR-10。图像、预训练权重、逐图特征、探针参数和人工核查记录没有随仓库发布。ImageNet 根目录下需有 train 和 val。CIFAR-10 根目录下需有解包的 cifar-10-batches-py。按 [weights.json](configs/weights.json) 放入对应 torchvision 权重，程序核验 SHA-256，不自动下载。

~~~bash
export IMAGENET_ROOT=/path/to/imagenet
export CIFAR_ROOT=/path/to/cifar10
export MS_WEIGHTS=/path/to/checkpoints
export MS_RUN=work/run
export MS_CACHE=work/features

# 先运行 F20 主面板
bash run.sh extract F20_R18
bash run.sh main F20_R18

# 补全其他面板，已有特征会复用
bash run.sh extract
bash run.sh main
bash run.sh check
~~~

可选面板为 F20_R18、F20_R50、F20_ViT-B16、C10_R18、C10_ViT-B16。默认有 CUDA 时启用 GPU，也可设置 MS_DEVICE=cpu。extract 冻结编码器，仅在 F 上拟合逻辑探针。main 从缓存重建校准并盲评分，评估模块在预测落盘后连接真值。输出写到 MS_RUN。check 需要全部五面板。

不同数据版本、硬件和浮点环境可能导致差异。切换输入或修改代码后应同时换用新的 MS_CACHE 和 MS_RUN，防止复用旧缓存。E1/E2 校验依赖原实验判决，遇到漂移应先对账。归档结果保存在 results 下，复跑不更新这些文件。

## 主要观察

F20 ResNet-18 的等权 Macro-F1 为 0.76945，双命中 380/720，正常批报警 10/120。F20 ViT-B/16 的原始语义 AUROC 达 0.9951，同时正常批报警 84/120。在同一有限母池上重新划分 50 次，ViT-B/16 批次误报率中位数仍为 58.33%。这些观察限制了自动报警的适用范围。

![同位置替换和重划分](results/figures/explanation.png)

左图由 ResNet-50 选图、ViT-B/16 评价。右图的一个点为一套重划分，菱形为原划分。未完成人工核验的低置信度图像仅按数据集现有标注分组。
