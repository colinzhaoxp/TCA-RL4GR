# TCA-GRPO

本文仓库是论文 **Token-Level Credit Assignment Optimization for Generative
Document Retrieval**（CIKM 2026，arXiv:2608.12049）的 TCA-GRPO 实现。

TCA 将生成式文档检索建模为逐 token 的序列决策过程。模型先通过 SFT
学习 query 到 DocID 的基本映射，再利用 gold DocID 的解码隐藏状态轨迹，
为每一个生成 token 提供细粒度奖励，并通过 GRPO 完成策略优化。

[论文](https://arxiv.org/abs/2608.12049) · [English README](README.md)

## 数据集与 DocID 编码配置

不同数据集和 DocID 编码方式共享同一套 TCA-GRPO 训练实现。通过
`--dataset` 选择数据集，通过 `--encoding` 选择 DocID 表示方式；对应的数据
路径、SFT 模型和超参数可以写在 `tca_grpo/profiles.py`，也可以从命令行覆盖。

下面使用两组配置作为环境搭建、训练和论文复现示例：

| 实验目录 | 数据集 | DocID 编码 | SFT 模型 | ModelScope 数据 |
| --- | --- | --- | --- | --- |
| `ms-tu` | MS MARCO Document Ranking | Title + URL | `Acaller03/ms-tu-sft` | `Acaller03/msmarco-tu` |
| `nq-pq` | Natural Questions | Product Quantization | `Acaller03/nq-pq-sft` | `Acaller03/nq_related` |

这两组配置用于演示数据集切换和编码方式切换，并不限制统一 Trainer 的使用。
配置其他数据集或编码组合时，只需提供相应的 query、qrels 或 ranking、编码
DocID 映射、SFT checkpoint 和 gold 轨迹保存路径。

## 目录结构

```text
TCA-GRPO/
├── tca_grpo/                    # TCA-GRPO 核心代码
│   ├── train_grpo.py            # 统一训练入口
│   ├── t5_grpo_trainer.py       # token-level GRPO Trainer
│   ├── rewarder.py              # TCA 奖励函数
│   ├── profiles.py              # 数据集和 DocID 编码配置
│   ├── build_gold_features.py   # gold 隐藏状态轨迹
│   ├── run.sh
│   └── build_gold_features.sh
├── scripts/                     # ModelScope 下载脚本
├── tests/                       # 配置和 DocID 逻辑测试
├── environment.yml             # Conda 环境
└── requirements.txt            # pip 依赖
```

数据和运行产物不会提交到 Git，建议按照 profile 组织目录，例如：

```text
data/<dataset>-<encoding>/
checkpoints/<dataset>-<encoding>-sft/
features/tca-grpo/<dataset>-<encoding>/
outputs/tca-grpo/<dataset>-<encoding>/
```

示例下载脚本会把公开的 ModelScope 资源分别保存到 `data/nq-pq`、
`data/ms-tu`、`checkpoints/nq-pq-sft` 和 `checkpoints/ms-tu-sft`。

## 安装环境

```bash
conda env create -f environment.yml
conda activate tca-grpo
```

该配置只安装 Python 依赖和 PyTorch CUDA runtime，不会替换本机 NVIDIA
驱动。已经验证的核心版本为 Python 3.10、PyTorch 2.6.0、Transformers
4.57.3、TRL 0.26.2、Accelerate 1.7.0 和 Datasets 3.6.0。

也可以使用 venv：

```bash
python3.10 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

## 下载数据和 SFT 模型

```bash
python scripts/download_modelscope_assets.py --kind all
```

只下载指定内容：

```bash
python scripts/download_modelscope_assets.py --kind datasets --dataset nq
python scripts/download_modelscope_assets.py --kind models --dataset msmarco
```

配置其他数据集或编码方式时，可以把文件保存在任意目录，并通过命令行指定。
编码 DocID 文件每行格式为
`original_docid<TAB>comma-separated-token-ids`。基于 qrels 的数据需要传入
`--train_qrels_file` 和 `--dev_qrels_file`；基于候选排序的数据需要传入
`--train_rankings_file`、`--dev_rankings_file` 和
`--train_data_format ranking`。

## 检查数据配置

下面的命令只检查数据和 DocID 映射，不加载模型：

```bash
python tca_grpo/train_grpo.py --dataset nq --encoding pq --validate_only
python tca_grpo/train_grpo.py --dataset msmarco --encoding tu --validate_only
pytest -q
```

## 预计算 gold 轨迹

```bash
# 示例 1：Natural Questions + PQ
bash tca_grpo/build_gold_features.sh nq pq 0

# 示例 2：MS MARCO + TU
bash tca_grpo/build_gold_features.sh msmarco tu 0
```

训练程序也可以自动构建 gold 轨迹；提前构建更方便检查数据并支持多卡
并行生成特征。

## 开始训练

```bash
# NQ-PQ，使用 GPU 0
bash tca_grpo/run.sh nq pq tca_token_absolute_hit_global 0

# MS-TU，使用 GPU 1
bash tca_grpo/run.sh msmarco tu tca_token_absolute_hit_global 1
```

`run.sh` 会把 GPU 参数之后的内容继续传给统一训练入口。配置其他数据集或
编码组合时可使用下面的通用形式：

```bash
bash tca_grpo/run.sh DATASET ENCODING \
  tca_token_absolute_hit_global GPU_LIST \
  --checkpoint_path /path/to/PROFILE-sft \
  --train_queries_file /path/to/train-queries.tsv.gz \
  --dev_queries_file /path/to/dev-queries.tsv.gz \
  --encoded_docid_path /path/to/encoded-docids.txt \
  --eval_docid_path /path/to/encoded-docids.txt \
  --gold_feature_path /path/to/gold-features.pt \
  --train_qrels_file /path/to/train-qrels.tsv.gz \
  --dev_qrels_file /path/to/dev-qrels.tsv.gz
```

如果数据采用候选排序格式，将最后两个 qrels 参数替换为 ranking 参数。
`DATASET` 可取 `nq` 或 `msmarco`，`ENCODING` 可取 `tu` 或 `pq`。

可以通过环境变量指定输出目录：

```bash
OUTPUT_DIR=/path/to/run \
  bash tca_grpo/run.sh nq pq tca_token_absolute_hit_global 0
```

完整参数：

```bash
python tca_grpo/train_grpo.py --help
```

## 致谢

感谢 [DDRO](https://github.com/kidist-amde/ddro) 和
[TRL](https://github.com/huggingface/trl) 的优秀工作。

## 引用与许可证

论文 BibTeX、依赖项目和引用信息见 [README.md](README.md)。源码采用
Apache License 2.0；数据与模型遵循各自 ModelScope 页面中的许可条款。
