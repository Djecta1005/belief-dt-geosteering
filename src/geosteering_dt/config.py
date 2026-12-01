"""Central configuration for the belief-aware geosteering Decision Transformer.

The numbers here follow the experimental configuration reported in the papers
(Djecta et al. 2025a/b; the Belief-Aware DT manuscript, Table 2): context
length K=20, hidden 128, ff 512, 2 heads, Adam 1e-4, batch 64, 200 epochs.

The DDRL-dataset layout constants were reverse-engineered from
``decision_transformer_dataset_cleaned.pkl``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import json
import os

# --------------------------------------------------------------------------- #
# Repository paths (data/ and artifacts/ in the repository, unless the
# GEOSTEERING_DT_DATA / GEOSTEERING_DT_ARTIFACTS environment variables point elsewhere)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# DDRL dataset layout (verified against the simulator, geosteering_landing_md.py)
#
# state_t is a 266-d particle-filter state laid out as:
#   [inc] + 5 * ( [posterior_weight] + 26 * [pair0, pair1] )
#   1 + 5 * (1 + 52) = 266
# state[0] is the bit inclination. The 5 blocks are the 5 highest-posterior
# particles; each starts with its posterior weight, then 26 lookahead boundary
# pairs (pair0+pair1==1). The nearest-to-bit pair is index -1 (see state_decode).
# Action is a discrete index in [0, 624] over a 25x25 (d_incl, d_azim) grid.
# --------------------------------------------------------------------------- #
STATE_DIM = 266
N_REALIZATIONS = 5      # best=5 particles kept in the state
N_LOOKAHEAD = 26
PAIR_STRIDE = 1 + 2 * N_LOOKAHEAD  # posterior weight + 26 pairs = 53

N_ACTIONS = 625
ACTION_GRID = 25  # 25 x 25 discretised (d_incl, d_azim)

EPISODE_LEN = 29  # every episode in the DDRL set has 29 steps


@dataclass
class ActionConfig:
    """How the steering action is represented for the action head.

    The raw dataset stores 625 discrete indices. The papers describe the action
    as continuous (d_incl, d_azim) trained with MSE. We support both behind a
    flag; ``mode='continuous'`` decodes the index onto a symmetric 25x25 grid in
    [-1, 1]^2 and regresses with MSE (paper-faithful default). ``mode='discrete'``
    keeps the 625-way classification head with cross-entropy.
    """

    mode: str = "continuous"  # 'continuous' | 'discrete'
    grid: int = ACTION_GRID
    n_actions: int = N_ACTIONS
    # physical half-range of each axis; only affects target scaling, not topology
    incl_halfspan: float = 1.0
    azim_halfspan: float = 1.0

    @property
    def action_dim(self) -> int:
        return 2 if self.mode == "continuous" else self.n_actions


@dataclass
class ModelConfig:
    context_length: int = 20          # K
    hidden_size: int = 128            # d_model
    ff_size: int = 512                # d_ff
    n_heads: int = 2
    n_layers: int = 3                 # transformer blocks (DDRL/NeurIPS appendix)
    dropout: float = 0.1
    state_dim: int = STATE_DIM
    belief_dim: int = 2               # [d_top, d_base]
    # 'point'    : belief head predicts b_hat, supervised with squared-L2 (Eq. 10)
    # 'gaussian' : belief head predicts (mu, log var) per dim, trained with the
    #              Gaussian NLL extension (probabilistic belief). The PF posterior
    #              spread over the 5 particles is kept as a calibration reference.
    belief_mode: str = "point"
    max_rtg: float = 20000.0          # for RTG normalisation (|rtg| <= ~18104)

    # Belief-aware architecture variant.
    #   'dt'        : plain Decision Transformer (no belief head)
    #   'parallel'  : belief head as auxiliary task, action sees h_t only
    #   'coupled'   : action head sees (h_t, b_hat)            <- best per paper
    #   'bottleneck': action head sees b_hat only (strict bottleneck)
    variant: str = "coupled"


@dataclass
class TrainConfig:
    lr: float = 1e-4
    batch_size: int = 64
    epochs: int = 200
    weight_decay: float = 0.0
    lambda_belief: float = 1.0        # joint-loss weight on L_belief
    grad_clip: float = 0.25
    seed: int = 0
    val_split: float = 0.10
    test_split: float = 0.10
    num_workers: int = 0
    device: str = "auto"              # 'auto' | 'cpu' | 'cuda' | 'mps'
    log_every: int = 50
    # smoke-test knobs (subset of episodes / capped epochs)
    max_episodes: Optional[int] = None


@dataclass
class Config:
    action: ActionConfig = field(default_factory=ActionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dataset: str = "ddrl"             # 'ddrl' | 'expert'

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
