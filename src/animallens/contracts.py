"""Shared boundaries. Changing these requires notifying all three owners."""
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal


@dataclass(frozen=True)
class Score:
    label: str
    score: float


@dataclass(frozen=True)
class Prediction:
    status: Literal['ok', 'unavailable', 'fixture']
    label: str | None = None
    top_k: tuple[Score, ...] = ()
    score_type: Literal['softmax', 'decision', 'none'] = 'none'
    elapsed_ms: float = 0.0
    stages: dict[str, Any] = field(default_factory=dict)
    model_role: str = 'unavailable'
    message: str = ''

    def __post_init__(self):
        if self.status not in {'ok', 'unavailable', 'fixture'}:
            raise ValueError('Unknown prediction status')
        if not isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError('elapsed_ms must be finite and nonnegative')
        if self.status == 'unavailable':
            if self.label is not None or self.top_k or self.score_type != 'none':
                raise ValueError('Unavailable backend cannot return a prediction')
            return
        if not self.label or not self.top_k or self.top_k[0].label != self.label:
            raise ValueError('label must match first ranked score')
        if self.score_type not in {'softmax', 'decision'}:
            raise ValueError('Prediction requires an explicit score type')
        scores = [entry.score for entry in self.top_k]
        if len({s.label for s in self.top_k}) != len(self.top_k):
            raise ValueError('Duplicate ranked labels')
        if not all(isfinite(v) for v in scores) or scores != sorted(scores, reverse=True):
            raise ValueError('Scores must be finite and ranked descending')
        if self.score_type == 'softmax' and (any(v < 0 or v > 1 for v in scores) or sum(scores) > 1.00001):
            raise ValueError('Invalid softmax scores')
        if self.status == 'fixture' and self.model_role != 'fixture':
            raise ValueError('Test fixture must identify itself')


@dataclass(frozen=True)
class RunResult:
    run_id: str
    split: str
    n_samples: int
    config: dict
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    elapsed_ms: float
    evidence_kind: str = 'measured'

    def __post_init__(self):
        if not self.run_id or self.split not in {'train', 'validation', 'test'} or self.n_samples < 1:
            raise ValueError('Invalid run identity/split/sample count')
        for value in [self.accuracy, self.macro_precision, self.macro_recall, self.macro_f1]:
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Metrics must be ratios in [0, 1], not percentages')
        if not isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError('Invalid measured duration')
        if self.evidence_kind not in {'measured', 'fixture'}:
            raise ValueError('Unknown evidence kind')
