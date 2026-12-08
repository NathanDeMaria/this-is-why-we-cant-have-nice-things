"""
The two fitted models, both gradient boosting, both cross-fit by season.

- **Win probability**, from the offense's side, on `WP_FEATURES` -- with no
  timeouts in it. Fit with them, the model learned that a team with fewer
  timeouts left loses more than its score and line say, and read that as
  what a timeout is worth: a first-quarter timeout came out worth more than
  a fourth-quarter one. Teams with timeouts in hand are different teams in
  different games, and no feature removes that. So timeouts are valued
  through the one thing they do -- stop the clock -- and the clock is priced
  by a model that never saw them.
- **Timeout value**, a regression on `TEAM_FEATURES`; see `value`.

Cross-fit: seasons are split into `FOLDS` groups by `season % FOLDS`, and a
row is scored by the model fit on the other groups, so nothing is valued by
a model that saw its game.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

FOLDS = 3


def fold_of(season: np.ndarray) -> np.ndarray:
    return season % FOLDS


def _params(features: Sequence[str], monotone: Mapping[str, int]) -> dict:
    return {
        "learning_rate": 0.08,
        "max_iter": 600,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 400,
        "l2_regularization": 1.0,
        "monotonic_cst": [monotone.get(name, 0) for name in features],
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 25,
        "random_state": 0,
    }


class CrossFit(NamedTuple):
    models: dict[int, HistGradientBoostingClassifier | HistGradientBoostingRegressor]
    """Fold -> the model fit on every *other* fold."""

    def predict(self, X: np.ndarray, season: np.ndarray) -> np.ndarray:
        """A probability (classifier) or a value (regressor) per row, from
        the model that didn't see the row's season."""
        out = np.empty(len(X))
        folds = fold_of(season)
        for fold, model in self.models.items():
            mask = folds == fold
            if not mask.any():
                continue
            if isinstance(model, HistGradientBoostingClassifier):
                out[mask] = model.predict_proba(X[mask])[:, 1]
            else:
                out[mask] = model.predict(X[mask])
        return out


def fit(
    X: np.ndarray,
    y: np.ndarray,
    season: np.ndarray,
    features: Sequence[str],
    monotone: Mapping[str, int],
    *,
    regression: bool = False,
) -> CrossFit:
    folds = fold_of(season)
    models = {}
    for fold in sorted(set(folds.tolist())):
        train = folds != fold
        params = _params(features, monotone)
        model = (
            HistGradientBoostingRegressor(**params)
            if regression
            else HistGradientBoostingClassifier(**params)
        )
        model.fit(X[train], y[train])
        models[fold] = model
    return CrossFit(models)


# The win probability that prices the clock, in four pieces, each monotone
# in time the way football is. Without that, a tree's steps in the time
# features came out as pure noise when differenced: on running-clock snaps a
# *leading* team "gained" half a point or more from a stopped clock as often
# as a trailing one did -- 20-30% of the time, in every window of the half.
# The snap clock is coarse enough (40-70% of consecutive plays share a
# reading before 2024) that the model can't learn fine time effects on its
# own. With the direction fixed, only the size is left to learn.
#
# - First half: more time before the half never hurts the team with the
#   ball -- it can always kneel. (Time left in the game is dropped here; it's
#   the half's clock that matters.)
# - Second half, offense trailing: more time never hurts it.
# - Second half, offense leading: more time never helps it.
# - Second half, tied: more time never hurts the team with the ball, for the
#   kneel's reason.
#
# A shifted clock never moves a row between pieces: the margin doesn't
# change, and a shift that crosses halftime is priced as the half's end.
_DROP_FIRST = {"game_left", "margin_per_root", "second_half"}
_DROP_SECOND = {"half_left", "second_half", "receives_second_half"}
PIECES: dict[str, tuple[set[str], dict[str, int]]] = {
    "first_half": (_DROP_FIRST, {"half_left": 1}),
    "trailing": (_DROP_SECOND, {"game_left": 1}),
    "tied": (_DROP_SECOND | {"margin", "margin_per_root"}, {"game_left": 1}),
    "leading": (_DROP_SECOND, {"game_left": -1}),
}


def _piece(X: np.ndarray, features: Sequence[str]) -> np.ndarray:
    second = X[:, features.index("second_half")] == 1
    margin = X[:, features.index("margin")]
    return np.select(
        [~second, margin < 0, margin == 0],
        ["first_half", "trailing", "tied"],
        default="leading",
    )


class ClockWinProbability(NamedTuple):
    features: tuple[str, ...]
    pieces: dict[str, tuple[list[int], CrossFit]]

    def predict(self, X: np.ndarray, season: np.ndarray) -> np.ndarray:
        out = np.empty(len(X))
        which = _piece(X, self.features)
        for name, (columns, model) in self.pieces.items():
            mask = which == name
            if mask.any():
                out[mask] = model.predict(X[mask][:, columns], season[mask])
        return out


def fit_clock(
    X: np.ndarray,
    y: np.ndarray,
    season: np.ndarray,
    features: Sequence[str],
    monotone: Mapping[str, int],
) -> ClockWinProbability:
    which = _piece(X, features)
    pieces = {}
    for name, (drop, time_monotone) in PIECES.items():
        kept = [f for f in features if f not in drop]
        columns = [features.index(f) for f in kept]
        mask = which == name
        pieces[name] = (
            columns,
            fit(
                X[mask][:, columns],
                y[mask],
                season[mask],
                kept,
                {**monotone, **time_monotone},
            ),
        )
    return ClockWinProbability(tuple(features), pieces)
