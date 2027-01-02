from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

from trustdoc.core.calibration import TemperatureScaler, probabilities_to_logits
from trustdoc.core.reliability import ALL_SIGNAL_COLUMNS
from trustdoc.qa.metrics import normalize_qa_answer
from trustdoc.schemas.qa import QAExample, QAPrediction, RetrievedRegion


@dataclass(frozen=True)
class MCDropoutQAUncertainty:
    """Epistemic uncertainty summary from stochastic MC Dropout passes (Gal & Ghahramani)."""

    mean_confidence: float
    confidence_std: float
    answer_agreement: float
    entropy: float


def _set_dropout_mode(model: nn.Module, train_mode: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train(train_mode)


def predict_qa_with_mc_dropout(
    qa_model,
    example: QAExample,
    retrieved: Sequence[RetrievedRegion],
    image_width: int,
    image_height: int,
    n_passes: int = 5,
    seed: int = 42,
) -> tuple[QAPrediction, MCDropoutQAUncertainty]:
    """Run deterministic QA prediction paired with T stochastic MC Dropout forward passes."""
    qa_model.model.eval()
    base_pred = qa_model.predict(example, retrieved, image_width, image_height)

    if n_passes <= 0:
        p = float(np.clip(base_pred.confidence, 1e-6, 1.0 - 1e-6))
        ent = float(-p * np.log(p) - (1.0 - p) * np.log(1.0 - p))
        return base_pred, MCDropoutQAUncertainty(
            mean_confidence=base_pred.confidence,
            confidence_std=0.0,
            answer_agreement=1.0,
            entropy=ent / np.log(2.0),
        )

    torch.manual_seed(seed)
    _set_dropout_mode(qa_model.model, True)
    pass_confs: list[float] = []
    pass_answers: list[str] = []
    try:
        for _ in range(n_passes):
            p_mc = qa_model.predict(example, retrieved, image_width, image_height)
            pass_confs.append(float(p_mc.confidence))
            pass_answers.append(normalize_qa_answer(p_mc.predicted_answer))
    finally:
        _set_dropout_mode(qa_model.model, False)

    mean_conf = float(np.mean(pass_confs))
    std_conf = float(np.std(pass_confs))
    base_norm = normalize_qa_answer(base_pred.predicted_answer)
    if pass_answers:
        most_common_count = Counter(pass_answers).most_common(1)[0][1]
        agree = float(sum(1 for a in pass_answers if a == base_norm) / len(pass_answers))
        agree = max(agree, float(most_common_count / len(pass_answers))) if not base_norm else agree
    else:
        agree = 1.0

    p_clip = float(np.clip(mean_conf, 1e-6, 1.0 - 1e-6))
    entropy = float((-p_clip * np.log(p_clip) - (1.0 - p_clip) * np.log(1.0 - p_clip)) / np.log(2.0))
    return base_pred, MCDropoutQAUncertainty(
        mean_confidence=mean_conf,
        confidence_std=std_conf,
        answer_agreement=agree,
        entropy=entropy,
    )


class NeuralReliabilityMLP(nn.Module):
    """Residual neural verifier fusion gate mapping 14 signals -> reliability logit."""

    def __init__(self, in_features: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.linear_skip = nn.Linear(in_features, 1)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.linear_skip(x) + 0.5 * torch.tanh(self.net(x))).squeeze(-1)


class NeuralReliabilityEstimator:
    """Calibrated PyTorch MLP / Deep Ensemble over multi-signal verification features."""

    def __init__(
        self,
        feature_columns: Sequence[str] = ALL_SIGNAL_COLUMNS,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        lr: float = 5e-3,
        weight_decay: float = 1e-2,
        epochs: int = 120,
        ensemble_size: int = 1,
        label_smoothing: float = 0.03,
        seed: int = 42,
    ):
        self.feature_columns = list(feature_columns)
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.ensemble_size = max(1, ensemble_size)
        self.label_smoothing = float(np.clip(label_smoothing, 0.0, 0.25))
        self.seed = seed
        self.scaler = StandardScaler()
        self.models: list[NeuralReliabilityMLP] = []
        self.temp_scaler: TemperatureScaler | None = None

    def fit(self, df: pd.DataFrame, targets: np.ndarray) -> "NeuralReliabilityEstimator":
        x = df[self.feature_columns].to_numpy(dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        x_scaled = self.scaler.fit_transform(x).astype(np.float32)

        # Hold out 20% internally for early stopping & temperature calibration (never sharpen in-sample)
        if len(y) >= 40 and len(np.unique(y)) > 1:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=self.seed)
            tr_idx, cal_idx = next(splitter.split(x_scaled, y.astype(np.int64)))
        else:
            tr_idx = np.arange(len(y))
            cal_idx = np.arange(len(y))

        x_tr = torch.from_numpy(x_scaled[tr_idx])
        eps = self.label_smoothing
        y_smooth = y[tr_idx] * (1.0 - 2.0 * eps) + eps
        y_tr = torch.from_numpy(y_smooth.astype(np.float32))
        criterion = nn.BCEWithLogitsLoss()

        self.models = []
        for m_idx in range(self.ensemble_size):
            torch.manual_seed(self.seed + m_idx * 101)
            model = NeuralReliabilityMLP(
                in_features=len(self.feature_columns),
                hidden_dim=self.hidden_dim,
                dropout=self.dropout,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.lr, weight_decay=max(self.weight_decay, 5e-2)
            )
            model.train()
            for _ in range(min(self.epochs, 80)):
                optimizer.zero_grad()
                logits = model(x_tr)
                loss = criterion(logits, y_tr)
                loss.backward()
                optimizer.step()
            model.eval()
            self.models.append(model)

        cal_probs = self._predict_raw_ensemble(x_scaled[cal_idx])[0]
        logits_2d = probabilities_to_logits(np.column_stack([1.0 - cal_probs, cal_probs]))
        scaler = TemperatureScaler().fit(logits_2d, y[cal_idx].astype(np.int64))
        # Guard against aggressive sharpening under small holdouts
        scaler.temperature = max(1.0, float(scaler.temperature))
        self.temp_scaler = scaler
        return self

    @torch.no_grad()
    def _predict_raw_ensemble(self, x_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_t = torch.from_numpy(x_scaled.astype(np.float32))
        member_probs = []
        for model in self.models:
            model.eval()
            probs = torch.sigmoid(model(x_t)).cpu().numpy()
            member_probs.append(probs)
        stacked = np.stack(member_probs, axis=0)
        return np.mean(stacked, axis=0), np.std(stacked, axis=0)

    def predict_proba_and_std(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = df[self.feature_columns].to_numpy(dtype=np.float32)
        x_scaled = self.scaler.transform(x).astype(np.float32)
        mean_probs, std_probs = self._predict_raw_ensemble(x_scaled)
        if self.temp_scaler is not None:
            logits_2d = probabilities_to_logits(np.column_stack([1.0 - mean_probs, mean_probs]))
            cal_probs = self.temp_scaler.predict_proba(logits_2d)[:, 1]
            return cal_probs, std_probs
        return mean_probs, std_probs

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs, _ = self.predict_proba_and_std(df)
        return probs
