"""Domain adaptation methods for cross-site ICH detection (§6.6).

Each submodule implements one adaptation strategy following the original
paper, with matching unit tests and a platform-agnostic CLI entrypoint.

Implemented:
    - coral: Deep CORAL (Sun & Saenko, 2016)
    - dann: Domain-Adversarial Neural Network (Ganin & Lempitsky, 2015)
    - shot: Source HypOthesis Transfer (Liang et al., 2020)
    - tent: Test-Time Entropy Minimisation (Wang et al., 2021)
    - cotta: Continual Test-Time Adaptation (Wang et al., 2022)
    - finetune: Supervised fine-tuning baseline (§6.6 comparison table)

Research / education only — NOT for clinical use.
"""

from stroke_engine.ml.da.coral import (
    CORALLoss,
    CORALTrainer,
    coral_loss,
)
from stroke_engine.ml.da.cotta import (
    CoTTAAdapter,
    CoTTAStepLog,
    CoTTAStreamLog,
    apply_cotta_augmentations,
    ema_update,
    stochastic_restoration,
)
from stroke_engine.ml.da.dann import (
    DANNTrainer,
    DomainClassifier,
    compute_lambda,
    grad_reverse,
)
from stroke_engine.ml.da.finetune import (
    FineTuneEpochLog,
    FineTuneStepLog,
    FineTuneTrainer,
    stratified_cq500_split,
)
from stroke_engine.ml.da.shot import (
    SHOTTrainer,
    compute_multilabel_pseudo_labels,
    information_maximisation_loss,
)
from stroke_engine.ml.da.tent import (
    TENTAdapter,
    TENTStepLog,
    TENTStreamLog,
    collect_norm_layers,
    configure_model_for_tent,
    entropy_loss,
)

__all__ = [
    "CORALLoss",
    "CORALTrainer",
    "CoTTAAdapter",
    "CoTTAStepLog",
    "CoTTAStreamLog",
    "DANNTrainer",
    "DomainClassifier",
    "FineTuneEpochLog",
    "FineTuneStepLog",
    "FineTuneTrainer",
    "SHOTTrainer",
    "TENTAdapter",
    "TENTStepLog",
    "TENTStreamLog",
    "apply_cotta_augmentations",
    "collect_norm_layers",
    "compute_lambda",
    "compute_multilabel_pseudo_labels",
    "configure_model_for_tent",
    "coral_loss",
    "ema_update",
    "entropy_loss",
    "grad_reverse",
    "information_maximisation_loss",
    "stochastic_restoration",
    "stratified_cq500_split",
]
