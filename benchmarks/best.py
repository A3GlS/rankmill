"""Rankmill scorer. Pass score as the second argument to Index.search."""
import numpy as np


def score(features, size):
    ids, body, title, idf, length, count = features
    tf = body + 4 * title
    norm = (1 - 0.5) + 0.5 * length
    k1 = 1.2
    frequency = (k1 + 1) * tf / (tf + k1 * norm)
    value = (idf) ** 1 * frequency
    scores = np.bincount(ids, value, minlength=size) + np.sqrt(np.bincount(ids, value ** 2, minlength=size))
    return scores
