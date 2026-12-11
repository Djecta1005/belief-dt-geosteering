from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import json
import os

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("GEOSTEERING_DT_DATA", ROOT / "data"))
DDRL_PKL = DATA_DIR / "ddrl-data" / "decision_transformer_dataset_cleaned.pkl"
EXPERT_DIR = (
    DATA_DIR
    / "expert-data"
    / "geosteering-no-10000-geosteering-interpretations-and-decisions-47134fd"
)
ARTIFACTS = Path(os.environ.get("GEOSTEERING_DT_ARTIFACTS", ROOT / "artifacts"))
PROCESSED_DIR = ARTIFACTS / "processed"


STATE_DIM = 266
N_REALIZATIONS = 5
N_LOOKAHEAD = 26
PAIR_STRIDE = 1 + 2 * N_LOOKAHEAD

N_ACTIONS = 625
ACTION_GRID = 25

EPISODE_LEN = 29


@dataclass
class ActionConfig:
    mode: str = "continuous"
    grid: int = ACTION_GRID
    n_actions: int = N_ACTIONS
    incl_halfspan: float = 1.0
    azim_halfspan: float = 1.0

    @property
    def action_dim(self) -> int:
        return 2 if self.mode == "continuous" else self.n_actions


@dataclass
class ModelConfig:
    context_length: int = 20
    hidden_size: int = 128
    ff_size: int = 512
    n_heads: int = 2
    n_layers: int = 3
    dropout: float = 0.1
    state_dim: int = STATE_DIM
    belief_dim: int = 2
    belief_mode: str = "point"
    max_rtg: float = 20000.0

    variant: str = "coupled"


@dataclass
class TrainConfig:
    lr: float = 1e-4
    batch_size: int = 64
    epochs: int = 200
    weight_decay: float = 0.0
    lambda_belief: float = 1.0
    grad_clip: float = 0.25
    seed: int = 0
    val_split: float = 0.10
    test_split: float = 0.10
    num_workers: int = 0
    device: str = "auto"
    log_every: int = 50
    max_episodes: Optional[int] = None


@dataclass
class Config:
    action: ActionConfig = field(default_factory=ActionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dataset: str = "ddrl"

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            action=ActionConfig(**d.get("action", {})),
            model=ModelConfig(**d.get("model", {})),
            train=TrainConfig(**d.get("train", {})),
            dataset=d.get("dataset", "ddrl"),
        )


def resolve_device(name: str = "auto") -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
