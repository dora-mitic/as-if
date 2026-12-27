"""Learns one person's taste from their swipes, helped at first by the pins they confirmed.

Pins are never training examples next to shop photos: a classifier would only learn to tell
Pinterest photos from product photos. They give a starting guess, which fades as swipes come in.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

# What they would think in a shop, and how much of an "ooh" it is. Walking past it is a no.
CHOICES = {"home": 1.0, "try": 0.8, "dream": 0.9, "pass": 0.0, "no": 0.0}
LOVED = ("home", "try", "dream")


FADE = 30        # after this many swipes, the swipes and the pins count equally
PINS_KEEP = 0.4  # the pins never count less than this: they are the clearest "ooh" there is


def pin_guess(items, pins, seasons=None, k=5):
    """How close each item is to its nearest pins, as a rank from 0 to 1.

    Ranked inside each season, so a board full of winter clothes does not push summer clothes down.
    """
    if seasons is not None:
        out, seasons = np.full(len(items), 0.5), np.asarray(seasons, dtype=object)
        for s in set(seasons.tolist()):
            here = np.array([x == s for x in seasons])
            out[here] = pin_guess(items[here], pins)
        return out
    if len(pins) == 0 or len(items) == 0:
        return np.full(len(items), 0.5)
    near = np.sort(items @ pins.T, axis=1)[:, -k:].mean(axis=1)
    if len(items) == 1:
        return np.array([0.5])
    return near.argsort().argsort() / (len(items) - 1)


def fit(x, y):
    """y runs from 0 to 1. An answer in between counts partly as a yes and partly as a no."""
    y = np.asarray(y, float)
    if len(y) == 0 or y.max() < 0.5 or y.min() > 0.5 or y.max() == y.min():
        return None
    model = LogisticRegression(alpha=1 / 3, max_iter=2000, class_weight="balanced")
    keep_yes, keep_no = y > 0, y < 1
    model.fit(np.concatenate([x[keep_yes], x[keep_no]]),
              np.r_[np.ones(keep_yes.sum()), np.zeros(keep_no.sum())],
              sample_weight=np.r_[y[keep_yes], 1 - y[keep_no]])
    return model


def score(items, pins, rated_x, rated_y, seasons=None):
    guess = pin_guess(items, pins, seasons)
    model = fit(rated_x, rated_y)
    if model is None or len(items) == 0:
        return guess
    learned = model.predict_proba(items)[:, 1]
    weight = 1.0 if len(pins) == 0 else min(1 - PINS_KEEP, len(rated_y) / (len(rated_y) + FADE))
    return weight * learned + (1 - weight) * guess


def occasion(items, rated_x, choices, fancy, wanted):
    """Among the things they love: is this one for every day, for feeling fancy, or beyond them?"""
    kinds = ["dream" if c == "dream" else "fancy" if f else "everyday" for c, f in zip(choices, fancy)]
    loved = [i for i, c in enumerate(choices) if c in LOVED]
    if not loved:
        return np.full(len(items), 0.5)
    model = fit(rated_x[loved], [float(kinds[i] == wanted) for i in loved])
    return np.full(len(items), 0.5) if model is None else model.predict_proba(items)[:, 1]


def held_out(x, y, folds=5):
    """Honest check: how often a liked item beats a disliked one, on swipes the model did not see."""
    y = np.asarray(y, float)
    clear = y != 0.5
    x, y = x[clear], (y[clear] > 0.5).astype(float)
    if min((y == 1).sum(), (y == 0).sum()) < folds:
        return None
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    got = np.zeros(len(y))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=0).split(x, y):
        got[test] = fit(x[train], y[train]).decision_function(x[test])
    return float(roc_auc_score(y, got))


def style_words(x, y, word_vectors, words, top=8):
    """Words whose match differs most between yes and no. Shown as hints, not as facts."""
    y = (np.asarray(y, float) > 0.5).astype(float)
    if (y == 1).sum() < 5 or (y == 0).sum() < 5:
        return None
    match = x @ word_vectors.T
    gap = (match[y == 1].mean(0) - match[y == 0].mean(0)) / (match.std(0) + 1e-6)
    order = gap.argsort()
    return {"more": [words[i] for i in order[::-1][:top] if gap[i] > 0.2],
            "less": [words[i] for i in order[:top] if gap[i] < -0.2]}
