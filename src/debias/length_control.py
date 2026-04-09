from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from config import DebiasConfig, PairRecord, PredictionRecord


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _log_optimizer_progress(
    *,
    label: str,
    evaluation: int,
    loss: float,
    start_time: float,
    interval: int = 250,
) -> None:
    if evaluation == 1 or evaluation % interval == 0:
        elapsed = time.perf_counter() - start_time
        print(
            f"[{label}] eval={evaluation} loss={loss:.6f} elapsed_s={elapsed:.1f}",
            flush=True,
        )


@dataclass(frozen=True)
class BradleyTerryModel:
    system_weights: dict[str, float]
    anchor_system_id: str

    def predict_pair(self, pair: PairRecord) -> float:
        score = self.system_weights.get(pair.candidate_system_id, 0.0)
        score -= self.system_weights.get(pair.baseline_system_id, 0.0)
        return float(_sigmoid(np.array([score]))[0])

    def to_dict(self) -> dict:
        return {
            "system_weights": self.system_weights,
            "anchor_system_id": self.anchor_system_id,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "BradleyTerryModel":
        return cls(
            system_weights={
                str(k): float(v) for k, v in payload.get("system_weights", {}).items()
            },
            anchor_system_id=str(payload["anchor_system_id"]),
        )


@dataclass(frozen=True)
class LengthControlModel:
    intercept: float
    system_weights: dict[str, float]
    instruction_weights: dict[str, float]
    delta_len: float
    delta_abs_len: float = 0.0
    delta_list: float = 0.0

    def predict_pair(self, pair: PairRecord, *, length_controlled: bool) -> float:
        observed_z = pair.z_len_token
        z_len = 0.0 if length_controlled else observed_z
        observed_abs_len = abs(observed_z)
        z_abs_len = 0.0 if length_controlled else observed_abs_len
        score = self.intercept
        score += self.system_weights.get(pair.candidate_system_id, 0.0)
        score += self.instruction_weights.get(pair.instruction_id, 0.0)
        score += self.delta_len * z_len
        score += self.delta_abs_len * z_abs_len
        score += self.delta_list * pair.z_list
        return float(_sigmoid(np.array([score]))[0])

    def to_dict(self) -> dict:
        return {
            "intercept": self.intercept,
            "system_weights": self.system_weights,
            "instruction_weights": self.instruction_weights,
            "delta_len": self.delta_len,
            "delta_abs_len": self.delta_abs_len,
            "delta_list": self.delta_list,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LengthControlModel":
        return cls(
            intercept=float(payload["intercept"]),
            system_weights={
                str(k): float(v) for k, v in payload["system_weights"].items()
            },
            instruction_weights={
                str(k): float(v)
                for k, v in payload.get("instruction_weights", {}).items()
            },
            delta_len=float(payload["delta_len"]),
            delta_abs_len=float(payload.get("delta_abs_len", 0.0)),
            delta_list=float(payload.get("delta_list", 0.0)),
        )


@dataclass(frozen=True)
class ComparisonModelBundle:
    raw_model: BradleyTerryModel
    length_control_model: LengthControlModel

    def to_dict(self) -> dict:
        return {
            "raw_model_type": "bradley_terry",
            "raw_model": self.raw_model.to_dict(),
            "length_control_model": self.length_control_model.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ComparisonModelBundle":
        return cls(
            raw_model=BradleyTerryModel.from_dict(payload["raw_model"]),
            length_control_model=LengthControlModel.from_dict(
                payload["length_control_model"]
            ),
        )


def fit_bradley_terry(pairs: list[PairRecord], cfg: DebiasConfig) -> BradleyTerryModel:
    system_ids = sorted(
        {pair.candidate_system_id for pair in pairs}
        | {pair.baseline_system_id for pair in pairs}
    )
    if not system_ids:
        raise RuntimeError("cannot fit Bradley-Terry model on an empty pair set")

    anchor_system_id = system_ids[0]
    free_system_ids = [
        system_id for system_id in system_ids if system_id != anchor_system_id
    ]
    system_index = {system_id: idx for idx, system_id in enumerate(free_system_ids)}

    if not free_system_ids:
        return BradleyTerryModel(
            system_weights={anchor_system_id: 0.0},
            anchor_system_id=anchor_system_id,
        )

    start_time = time.perf_counter()
    eval_count = 0

    def _ability(system_id: str, params: np.ndarray) -> float:
        if system_id == anchor_system_id:
            return 0.0
        return float(params[system_index[system_id]])

    def _loss(params: np.ndarray) -> float:
        nonlocal eval_count
        logits = []
        ys = []
        weights = []
        for pair in pairs:
            score = _ability(pair.candidate_system_id, params)
            score -= _ability(pair.baseline_system_id, params)
            logits.append(score)
            ys.append(pair.y_pos_balanced)
            weights.append(pair.judge_weight)

        logits_arr = np.array(logits)
        y_arr = np.array(ys)
        weight_arr = np.array(weights)
        preds = np.clip(_sigmoid(logits_arr), 1e-6, 1 - 1e-6)
        nll = -(
            weight_arr * (y_arr * np.log(preds) + (1 - y_arr) * np.log(1 - preds))
        ).sum()
        reg = cfg.l2_lambda * float(np.square(params).sum())
        loss = float(nll + reg)
        eval_count += 1
        _log_optimizer_progress(
            label="bradley-terry",
            evaluation=eval_count,
            loss=loss,
            start_time=start_time,
        )
        return loss

    init = np.zeros(len(free_system_ids))
    print(
        f"[bradley-terry] fitting {len(init)} free system parameters on {len(pairs)} pairs",
        flush=True,
    )
    result = minimize(
        _loss,
        init,
        method="L-BFGS-B",
        options={
            "maxiter": max(20000, 200 * len(init)),
            "maxfun": max(20000, 200 * len(init)),
        },
    )
    if not result.success:
        raise RuntimeError(f"unable to fit Bradley-Terry model: {result.message}")
    print(
        "[bradley-terry] converged "
        f"evals={eval_count} nit={result.nit} final_loss={result.fun:.6f}",
        flush=True,
    )

    system_weights = {anchor_system_id: 0.0}
    for system_id, idx in system_index.items():
        system_weights[system_id] = float(result.x[idx])
    return BradleyTerryModel(
        system_weights=system_weights,
        anchor_system_id=anchor_system_id,
    )


def fit_length_control(
    pairs: list[PairRecord], cfg: DebiasConfig
) -> LengthControlModel:
    system_ids = sorted({pair.candidate_system_id for pair in pairs})
    system_index = {system_id: idx for idx, system_id in enumerate(system_ids)}
    n_systems = len(system_ids)
    instruction_ids = sorted({pair.instruction_id for pair in pairs})
    instruction_index = {
        instruction_id: idx for idx, instruction_id in enumerate(instruction_ids)
    }
    n_instructions = len(instruction_ids)
    start_time = time.perf_counter()
    eval_count = 0

    def _loss(params: np.ndarray) -> float:
        nonlocal eval_count
        intercept = params[0]
        system_params = params[1 : 1 + n_systems]
        cursor = 1 + n_systems
        instruction_params = params[cursor : cursor + n_instructions]
        cursor += n_instructions
        delta_len = params[cursor]
        cursor += 1
        delta_abs_len = params[cursor]
        cursor += 1
        delta_list = params[cursor]

        logits = []
        ys = []
        weights = []
        for pair in pairs:
            z_len = pair.z_len_token
            z_abs_len = abs(z_len)
            score = (
                intercept
                + system_params[system_index[pair.candidate_system_id]]
                + instruction_params[instruction_index[pair.instruction_id]]
                + delta_len * z_len
                + delta_abs_len * z_abs_len
                + delta_list * pair.z_list
            )
            logits.append(score)
            ys.append(pair.y_pos_balanced)
            weights.append(pair.judge_weight)

        logits_arr = np.array(logits)
        y_arr = np.array(ys)
        weight_arr = np.array(weights)
        preds = np.clip(_sigmoid(logits_arr), 1e-6, 1 - 1e-6)
        nll = -(
            weight_arr * (y_arr * np.log(preds) + (1 - y_arr) * np.log(1 - preds))
        ).sum()
        reg = cfg.l2_lambda * float(np.square(params).sum())
        loss = float(nll + reg)
        eval_count += 1
        _log_optimizer_progress(
            label="length-control",
            evaluation=eval_count,
            loss=loss,
            start_time=start_time,
        )
        return loss

    init = np.zeros(4 + n_systems + n_instructions)
    print(
        "[length-control] fitting "
        f"{len(init)} parameters on {len(pairs)} pairs "
        "(instruction_effects=True, absolute_length=True, "
        "list_feature=True, length_feature=token)",
        flush=True,
    )
    result = minimize(
        _loss,
        init,
        method="L-BFGS-B",
        options={
            "maxiter": max(50000, 250 * len(init)),
            "maxfun": max(50000, 250 * len(init)),
        },
    )
    if not result.success:
        raise RuntimeError(f"unable to fit length control model: {result.message}")
    print(
        "[length-control] converged "
        f"evals={eval_count} nit={result.nit} final_loss={result.fun:.6f}",
        flush=True,
    )

    params = result.x
    intercept = float(params[0])
    system_weights = {
        system_id: float(params[1 + idx]) for system_id, idx in system_index.items()
    }
    cursor = 1 + n_systems
    instruction_weights = {
        instruction_id: float(params[cursor + idx])
        for instruction_id, idx in instruction_index.items()
    }
    cursor += n_instructions
    delta_len = float(params[cursor])
    cursor += 1
    delta_abs_len = float(params[cursor])
    cursor += 1
    delta_list = float(params[cursor])
    return LengthControlModel(
        intercept=intercept,
        system_weights=system_weights,
        instruction_weights=instruction_weights,
        delta_len=delta_len,
        delta_abs_len=delta_abs_len,
        delta_list=delta_list,
    )


def predict_all(
    raw_model: BradleyTerryModel,
    length_control_model: LengthControlModel,
    pairs: list[PairRecord],
) -> list[PredictionRecord]:
    preds: list[PredictionRecord] = []
    for pair in pairs:
        p_raw = raw_model.predict_pair(pair)
        p_lc = length_control_model.predict_pair(pair, length_controlled=True)
        preds.append(
            PredictionRecord(
                instruction_id=pair.instruction_id,
                candidate_system_id=pair.candidate_system_id,
                baseline_system_id=pair.baseline_system_id,
                judge_model=pair.judge_model,
                p_raw=p_raw,
                p_lc=p_lc,
                judge_weight=pair.judge_weight,
                extras={
                    "bt_margin": raw_model.system_weights.get(
                        pair.candidate_system_id, 0.0
                    )
                    - raw_model.system_weights.get(pair.baseline_system_id, 0.0),
                    "instruction_effect": length_control_model.instruction_weights.get(
                        pair.instruction_id, 0.0
                    ),
                    "raw_minus_lc": p_raw - p_lc,
                },
            )
        )
    return preds


def save_model(path: Path, model: ComparisonModelBundle | LengthControlModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), sort_keys=True), encoding="utf-8")


def load_model(path: Path) -> ComparisonModelBundle | LengthControlModel:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "raw_model" in payload and "length_control_model" in payload:
        return ComparisonModelBundle.from_dict(payload)
    return LengthControlModel.from_dict(payload)
