"""The trained reuse models of mechanical compaction: loading them and asking them.

A reuse model file is a joblib dictionary with the keys ``model`` (a classifier with
``predict_proba`` whose second column is the probability that the model reads the output or line
again once it is hidden), ``names`` (its input names, in order), ``fixed`` (inputs set at
prediction time), ``output_calibration`` (an object with ``predict`` that turns the highest line
probability into the probability that a hidden run is gone back for) and ``returns_per_back``.
Loading needs scikit-learn, joblib and numpy, which the project does not depend on; a stand-in
object with the same keys works for everything else.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

from . import _mechanical_compaction_text_features as features_module

SHIPPED_MODEL_DIRECTORY = Path(__file__).resolve().parent / "models" / "mechanical_compaction"
MODEL_FILE_NAMES = {"output": "output.joblib", "line": "line.joblib"}
REQUIRED_KEYS = ("model", "names", "output_calibration")
OPTIONAL_DEPENDENCIES = ("scikit-learn", "joblib", "numpy")
_IMPORT_NAMES = {"scikit-learn": "sklearn", "joblib": "joblib", "numpy": "numpy"}


class ReuseModelUnavailable(RuntimeError):
    """The reuse models cannot be used; the message says what to do about it."""


class ReuseModels(NamedTuple):
    output: dict
    """Scores a whole tool output."""

    line: dict
    """Scores one line of a file view."""


def check_model_libraries() -> None:
    """Raise ReuseModelUnavailable when scikit-learn, joblib or numpy cannot be imported."""
    missing = []
    for distribution in OPTIONAL_DEPENDENCIES:
        try:
            importlib.import_module(_IMPORT_NAMES[distribution])
        except ImportError:
            missing.append(distribution)
    if missing:
        raise ReuseModelUnavailable(
            f"mechanical compaction loads its trained reuse models with {', '.join(OPTIONAL_DEPENDENCIES)}, "
            f"which are optional dependencies; not importable: {', '.join(missing)}. Install "
            f"them with `pip install {' '.join(OPTIONAL_DEPENDENCIES)}`, or pass reuse_models "
            "in the plugin options to supply models that do not need them."
        )


def check_reuse_model(name: str, entry: dict) -> None:
    if not isinstance(entry, dict):
        raise ReuseModelUnavailable(
            f"the {name} reuse model is a {type(entry).__name__}, not a dictionary"
        )
    missing = [key for key in REQUIRED_KEYS if key not in entry]
    if missing:
        raise ReuseModelUnavailable(
            f"the {name} reuse model lacks the keys {missing}: it is not a reuse model of "
            "mechanical compaction"
        )
    if "fixed" not in entry:
        raise ReuseModelUnavailable(
            f"the {name} reuse model has no 'fixed' inputs: only models trained with the "
            "compaction-time inputs are supported"
        )
    if not callable(getattr(entry["model"], "predict_proba", None)):
        raise ReuseModelUnavailable(f"the {name} reuse model has no predict_proba")


def load_reuse_models(directory: "str | Path | None" = None) -> ReuseModels:
    """The shipped reuse models (or those in *directory*), loaded with joblib."""
    check_model_libraries()
    import joblib

    folder = Path(directory) if directory is not None else SHIPPED_MODEL_DIRECTORY
    loaded = {}
    for name, file_name in MODEL_FILE_NAMES.items():
        path = folder / file_name
        if not path.is_file():
            raise ReuseModelUnavailable(
                f"the {name} reuse model file {path} does not exist; the plugin ships it in "
                f"{SHIPPED_MODEL_DIRECTORY}"
            )
        try:
            loaded[name] = joblib.load(path)
        except Exception as error:  # noqa: BLE001 - any failure to unpickle means unusable models
            raise ReuseModelUnavailable(
                f"the {name} reuse model {path} could not be loaded ({type(error).__name__}: "
                f"{error}); it was trained with scikit-learn 1.9.1, numpy 2.5.4 and joblib 1.6.0, "
                "so install versions that read it"
            ) from error
        check_reuse_model(name, loaded[name])
    return ReuseModels(loaded["output"], loaded["line"])


def check_reuse_models(models: ReuseModels) -> None:
    check_reuse_model("output", models.output)
    check_reuse_model("line", models.line)


def positive_probabilities(entry: dict, feature_rows: "list[dict]") -> "list[float]":
    """The probability of the positive class for each feature dictionary, one prediction for all."""
    if not feature_rows:
        return []
    vectors = [
        features_module.model_input_vector({**row, **entry.get("fixed", {})}, entry["names"])
        for row in feature_rows
    ]
    return [float(row[1]) for row in entry["model"].predict_proba(vectors)]


def return_probability(entry: dict, probability: float) -> float:
    """The calibrated probability that a hidden run is gone back for, from *probability*."""
    return float(entry["output_calibration"].predict([probability])[0])


@dataclass
class LineScores:
    """The answer of a line scorer for one block of text: what the model reports for each line, and
    the calibration for the highest probability among the lines a decision removes."""

    probabilities: "list[float]"
    return_probability: "Callable[[float], float]"
    returns_per_back: float = 1.0


def score_lines_as_file_view(
    models: ReuseModels,
    lines: "list[str]",
    file_name: str,
    task_text: str,
    turns: int,
    remaining_calls: float,
) -> LineScores:
    """Score *lines* as the output of a read of *file_name* with numbered lines, as the first call
    of a run (turn 0, no model text, nothing hidden), at a decision when *turns* turns exist."""
    call = features_module.ToolCallRecord(
        turn=0,
        call_id="scored_text",
        tool_name="read",
        arguments={"file_path": file_name},
        output="\n".join(f"{index + 1}\t{line}" for index, line in enumerate(lines)),
    )
    rows = features_module.window_line_features([call], 0, turns, task_text, remaining_calls) or []
    probabilities = [1.0] * len(lines)
    scores = positive_probabilities(models.line, [row.features for row in rows])
    for row, probability in zip(rows, scores):
        if row.output_line_index < len(probabilities):
            probabilities[row.output_line_index] = probability
    return LineScores(
        probabilities,
        lambda probability: return_probability(models.line, probability),
        float(models.line.get("returns_per_back", 1.0)),
    )
