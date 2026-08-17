# TCA-GRPO

Official GRPO implementation for **Token-Level Credit Assignment Optimization
for Generative Document Retrieval** (CIKM 2026 / arXiv:2608.12049).

TCA-GRPO refines a supervised generative retriever with token-level rewards.
For every generated DocID token, it compares the policy's decoder trajectory
with the gold trajectory produced by the SFT model. Group-relative advantages
then assign credit to individual decoding decisions. Trie-constrained decoding
keeps all generated DocIDs inside the valid identifier space.

[Paper](https://arxiv.org/abs/2608.12049) · [中文说明](README_zh.md)

## Dataset and DocID configuration

TCA-GRPO uses one training implementation for different datasets and DocID
encodings. Select the dataset with `--dataset`, select the DocID representation
with `--encoding`, and keep the corresponding paths and hyperparameters in
`tca_grpo/profiles.py` or override them from the command line.

The following two configurations are used throughout this README as concrete
reproduction examples:

| Profile | Dataset | DocID | SFT checkpoint | ModelScope data |
| --- | --- | --- | --- | --- |
| `ms-tu` | MS MARCO document ranking | Title + URL | `Acaller03/ms-tu-sft` | `Acaller03/msmarco-tu` |
| `nq-pq` | Natural Questions | Product Quantization | `Acaller03/nq-pq-sft` | `Acaller03/nq_related` |

They demonstrate both dataset switching and DocID-encoding switching; they are
not a restriction on the shared trainer. For another dataset/encoding pair,
provide its query files, relevance labels or rankings, encoded DocID mapping,
SFT checkpoint, and gold-trajectory output path through CLI overrides.

## Repository layout

```text
TCA-GRPO/
├── tca_grpo/
│   ├── train_grpo.py           # unified training entry point
│   ├── t5_grpo_trainer.py      # token-level seq2seq GRPO trainer
│   ├── rewarder.py             # TCA reward functions
│   ├── profiles.py             # dataset and DocID configurations
│   ├── build_gold_features.py  # offline gold trajectories
│   ├── evaluate.py
│   ├── trie.py
│   ├── utils.py
│   ├── run.sh
│   └── build_gold_features.sh
├── scripts/
│   └── download_modelscope_assets.py
├── tests/
├── environment.yml
└── requirements.txt
```

Downloaded assets and runtime artifacts follow a profile-based layout. For
example:

```text
data/<dataset>-<encoding>/
checkpoints/<dataset>-<encoding>-sft/
features/tca-grpo/<dataset>-<encoding>/
outputs/tca-grpo/<dataset>-<encoding>/
```

The example downloader maps the published ModelScope assets to `data/nq-pq`,
`data/ms-tu`, `checkpoints/nq-pq-sft`, and `checkpoints/ms-tu-sft`.

## Environment

Python 3.10 and the pinned package versions in `environment.yml` reproduce the
environment used to validate this release. Creating the environment installs a
PyTorch CUDA runtime but does **not** replace the host NVIDIA driver.

```bash
conda env create -f environment.yml
conda activate tca-grpo
```

Alternatively, use a virtual environment:

```bash
python3.10 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

The validated core versions are Python 3.10, PyTorch 2.6.0, Transformers
4.57.3, TRL 0.26.2, Accelerate 1.7.0, and Datasets 3.6.0.

## Download data and SFT checkpoints

```bash
python scripts/download_modelscope_assets.py --kind all
```

Selective downloads are also supported:

```bash
python scripts/download_modelscope_assets.py --kind datasets --dataset nq
python scripts/download_modelscope_assets.py --kind models --dataset msmarco
```

The data and model files remain subject to the terms of their respective
ModelScope repositories. They are not redistributed by this source repository.

For a different dataset or DocID encoding, arrange the files in any directory
and pass the paths explicitly. The encoded DocID file contains one document per
line as `original_docid<TAB>comma-separated-token-ids`.

```bash
COMMON_PATH_ARGS=(
  --checkpoint_path /path/to/PROFILE-sft
  --train_queries_file /path/to/train-queries.tsv.gz
  --dev_queries_file /path/to/dev-queries.tsv.gz
  --encoded_docid_path /path/to/encoded-docids.txt
  --eval_docid_path /path/to/encoded-docids.txt
  --gold_feature_path /path/to/gold-features.pt
)
```

Add `--train_qrels_file` and `--dev_qrels_file` for qrels-based data, or add
`--train_rankings_file`, `--dev_rankings_file`, and
`--train_data_format ranking` for ranking-list data.

## Validate the setup

Validation checks data paths and DocID mappings without loading a model:

```bash
python tca_grpo/train_grpo.py --dataset nq --encoding pq --validate_only
python tca_grpo/train_grpo.py --dataset msmarco --encoding tu --validate_only
pytest -q
```

For a small end-to-end smoke test, add `--max_train_samples`,
`--max_eval_samples`, and `--max_steps` to a training command. Results from a
smoke test are not comparable with the paper.

## Build gold trajectories

Gold decoder hidden-state trajectories are computed offline under teacher
forcing. The training entry point can build them automatically, but explicitly
building them first makes startup and distributed execution easier to inspect.

```bash
# Example 1: Natural Questions with PQ DocIDs
bash tca_grpo/build_gold_features.sh nq pq 0

# Example 2: MS MARCO with TU DocIDs
bash tca_grpo/build_gold_features.sh msmarco tu 0

# Multiple visible GPUs (example)
bash tca_grpo/build_gold_features.sh nq pq 0,1,2,3
```

## Train TCA-GRPO

```bash
# NQ-PQ on GPU 0
bash tca_grpo/run.sh nq pq tca_token_absolute_hit_global 0

# MS-TU on GPU 1
bash tca_grpo/run.sh msmarco tu tca_token_absolute_hit_global 1
```

The launcher accepts additional CLI overrides after the GPU argument. This is
the general pattern for configuring another dataset/encoding pair:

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

Use the ranking-list arguments described above instead of qrels when the
dataset is prepared as ranked candidates. `DATASET` accepts `nq` or `msmarco`,
and `ENCODING` accepts `tu` or `pq`.

The output directory can be overridden without editing source code:

```bash
OUTPUT_DIR=/path/to/run \
  bash tca_grpo/run.sh nq pq tca_token_absolute_hit_global 0
```

Every profile path and hyperparameter is exposed as a command-line override:

```bash
python tca_grpo/train_grpo.py --help
```

## Acknowledgements

We thank [DDRO](https://github.com/kidist-amde/ddro) and
[TRL](https://github.com/huggingface/trl) for their excellent work.

## Citation

```bibtex
@article{zhao2026token,
  title   = {Token-Level Credit Assignment Optimization for Generative Document Retrieval},
  author  = {Zhao, Xinpeng and Liu, Yang and Chen, Ran and Ma, Xinyu and Shi, Daiting and Ren, Pengjie and Chen, Zhumin and Ren, Zhaochun and Xin, Xin},
  journal = {arXiv preprint arXiv:2608.12049},
  year    = {2026}
}
```

## License

The source code is released under the Apache License 2.0. See `LICENSE` and
`NOTICE`. Dataset and model licenses are governed by their upstream providers.
