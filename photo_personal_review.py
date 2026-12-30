"""Optional scoring of existing photo candidates with a selected local model."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from meteor_detection import ML_FEATURE_NAMES, predict_gradient_boosting


def _finite_number(value):
    return type(value) in (float, int) and -1e12 <= value <= 1e12


def _valid_tree(tree):
    fields = ("left", "right", "feature", "threshold", "value")
    if not isinstance(tree, dict) or any(not isinstance(tree.get(key), list) for key in fields):
        return False
    size = len(tree["left"])
    if size == 0 or any(len(tree[key]) != size for key in fields):
        return False
    for index, (left, right, feature, threshold, value) in enumerate(zip(*(tree[key] for key in fields))):
        if any(type(item) is not int for item in (left, right, feature)):
            return False
        if not _finite_number(value) or not _finite_number(threshold):
            return False
        if left == right == -1:
            continue
        if not (index < left < size and index < right < size and 0 <= feature < len(ML_FEATURE_NAMES)):
            return False
    return True


@dataclass(frozen=True)
class PhotoReviewRanker:
    name: str
    sha256: str
    _model: dict

    def score(self, features) -> float | None:
        if (not isinstance(features, (tuple, list)) or len(features) != len(ML_FEATURE_NAMES)
                or not all(_finite_number(value) for value in features)):
            return None
        vector = np.asarray(features, dtype=np.float32)
        return 100 * predict_gradient_boosting(vector, self._model)

    def rank(self, feature_rows):
        """Return the original candidate indices and optional scores in review order."""
        scored = [(index, self.score(features)) for index, features in enumerate(feature_rows)]
        return sorted(scored, key=lambda item: -1 if item[1] is None else item[1], reverse=True)


def load_photo_review_ranker(path: Path) -> PhotoReviewRanker:
    with path.open("rb") as stream:
        data = stream.read((8 << 20) + 1)
    if len(data) > 8 << 20:
        raise ValueError("个人模型文件过大。")
    model = json.loads(data.decode("utf-8-sig"))
    if (not isinstance(model, dict) or model.get("format") != "meteor-gradient-boosting-v1"
            or model.get("feature_names") != ML_FEATURE_NAMES):
        raise ValueError("请选择 MeteorStudio 照片个人模型 JSON。")
    trees = model.get("trees")
    if (not _finite_number(model.get("base_raw")) or not _finite_number(model.get("learning_rate"))
            or not 0 < model["learning_rate"] <= 1 or not isinstance(trees, list)
            or not trees or not all(_valid_tree(tree) for tree in trees)):
        raise ValueError("个人模型参数无效。")
    return PhotoReviewRanker(path.name, hashlib.sha256(data).hexdigest(), model)
