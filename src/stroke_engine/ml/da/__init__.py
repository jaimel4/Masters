"""Domain adaptation methods for cross-site ICH detection (§6.6).

Each submodule implements one adaptation strategy following the original
paper, with matching unit tests and a platform-agnostic CLI entrypoint.

Implemented:
    - coral: Deep CORAL (Sun & Saenko, 2016)
    - dann: Domain-Adversarial Neural Network (Ganin & Lempitsky, 2015)

Planned:
    - shot: Source HypOthesis Transfer (Liang et al., 2020)
    - tent: Test-time entropy minimisation (Wang et al., 2021)
    - cotta: Continual Test-Time Adaptation (Wang et al., 2022)

Research / education only — NOT for clinical use.
"""

from stroke_engine.ml.da.coral import (
    CORALLoss,
    CORALTrainer,
    coral_loss,
)
from stroke_engine.ml.da.dann import (
    DANNTrainer,
    DomainClassifier,
    compute_lambda,
    grad_reverse,
)

__all__ = [
    "CORALLoss",
    "CORALTrainer",
    "DANNTrainer",
    "DomainClassifier",
    "compute_lambda",
    "coral_loss",
    "grad_reverse",
]
