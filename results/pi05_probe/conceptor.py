import numpy as np

CLIP = 1e-5


def normalised(r):
    r = np.asarray(r, dtype=np.float64)
    r = (r + r.T) / 2
    return r / (np.trace(r) / len(r))


def eig(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return values, vectors


def conceptor(r, aperture):
    values, vectors = eig(normalised(r))
    values = np.maximum(values, 0.0)
    gain = values / (values + aperture ** -2)
    return (vectors * gain) @ vectors.T


def negate(c):
    return np.eye(len(c)) - c


def inverse(c):
    values, vectors = eig(c)
    return (vectors / np.clip(values, CLIP, None)) @ vectors.T


def both(a, b):
    return inverse(inverse(a) + inverse(b) - np.eye(len(a)))


def overlap(a, b):
    return float(np.trace(a @ b) / np.sqrt(np.trace(a @ a) * np.trace(b @ b)))


def quota(c):
    return float(np.trace(c) / len(c))


def kept(m, r):
    r = np.asarray(r, dtype=np.float64)
    return float(np.trace(m @ r @ m.T) / np.trace(r))
