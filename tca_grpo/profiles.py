"""Dataset/DocID profiles for the unified TCA-GRPO entry points."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Profile:
    dataset: str
    encoding: str
    checkpoint_path: Path
    train_queries_file: Path
    dev_queries_file: Path
    encoded_docid_path: Path
    train_qrels_file: Optional[Path] = None
    dev_qrels_file: Optional[Path] = None
    train_rankings_file: Optional[Path] = None
    dev_rankings_file: Optional[Path] = None
    train_data_format: str = "qrels"
    max_prompt_length: int = 32
    max_completion_length: int = 100
    beta: float = 0.01
    num_train_epochs: float = 4.0
    per_device_train_batch_size: int = 256
    per_device_eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-6
    num_generations: int = 8
    num_iterations: int = 2
    eval_steps: int = 100
    eval_num_beams: int = 15
    terminal_match_reward: float = 5.0
    docid_collision_order: str = "preserve"

    @property
    def name(self) -> str:
        paper_dataset = "ms" if self.dataset == "msmarco" else self.dataset
        return f"{paper_dataset}-{self.encoding}"

    @property
    def output_root(self) -> Path:
        return REPO_ROOT / "outputs" / "tca-grpo" / self.name

    @property
    def gold_feature_path(self) -> Path:
        return REPO_ROOT / "features" / "tca-grpo" / self.name / "gold-features.pt"


def get_profile(dataset: str, encoding: str) -> Profile:
    nq_data = REPO_ROOT / "data" / "nq-pq"
    ms_data = REPO_ROOT / "data" / "ms-tu"
    if dataset == "nq":
        return Profile(
            dataset=dataset,
            encoding=encoding,
            checkpoint_path=REPO_ROOT / "checkpoints" / "nq-pq-sft",
            train_queries_file=nq_data / "nq_queries_train.tsv.gz",
            train_qrels_file=nq_data / "nq_qrels_train.tsv.gz",
            dev_queries_file=nq_data / "nq_queries_dev.tsv.gz",
            dev_qrels_file=nq_data / "nq_qrels_dev.tsv.gz",
            encoded_docid_path=nq_data / ("pq_nq_docids.txt" if encoding == "pq" else "nq_docids.txt"),
            max_prompt_length=64,
            max_completion_length=24 if encoding == "pq" else 100,
            # The paper and the known-good NQ-PQ run both disable KL.
            beta=0.0 if encoding == "pq" else 0.01,
            num_iterations=1 if encoding == "pq" else 2,
            eval_steps=300,
            eval_num_beams=100 if encoding == "pq" else 50,
        )
    return Profile(
        dataset=dataset,
        encoding=encoding,
        checkpoint_path=REPO_ROOT / "checkpoints" / "ms-tu-sft",
        train_queries_file=ms_data / "msmarco-doctrain-queries.tsv.gz",
        train_rankings_file=ms_data / "msmarco-4096-top100-train.tsv",
        dev_queries_file=ms_data / "final_filtered_queries_dev.tsv.gz",
        dev_qrels_file=ms_data / "msmarco-docdev-qrels.tsv.gz",
        dev_rankings_file=ms_data / "msmarco-4096-top100-dev.tsv",
        encoded_docid_path=ms_data / ("tu_msmarco_docids.txt" if encoding == "tu" else "pq_msmarco_docids_eos.txt"),
        train_data_format="ranking" if encoding == "tu" else "qrels",
        max_prompt_length=32,
        max_completion_length=100 if encoding == "tu" else 25,
        beta=0.01 if encoding == "tu" else 0.0,
        num_iterations=2 if encoding == "tu" else 1,
        eval_steps=100,
        eval_num_beams=15 if encoding == "tu" else 80,
        # The paper's MS-TU implementation deterministically expands DocID
        # collisions; random shuffling changes R@k/MRR across evaluations.
        docid_collision_order="sorted" if encoding == "tu" else "preserve",
    )


def require_paths(**paths: Optional[str]) -> None:
    missing = [f"--{name}={path}" for name, path in paths.items() if path and not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n  " + "\n  ".join(missing))
