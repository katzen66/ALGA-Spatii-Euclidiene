import numpy as np


def parse_vec(text: str, fallback: list[float]) -> np.ndarray:
    try:
        vals = [float(x.strip()) for x in text.split(",")]
        if len(vals) == len(fallback):
            return np.array(vals, dtype=float)
    except ValueError:
        pass
    return np.array(fallback, dtype=float)


def orthonormal_basis(vecs: list[np.ndarray]) -> list[np.ndarray]:
    basis: list[np.ndarray] = []
    for w in vecs:
        u = w.copy()
        for e in basis:
            u = u - np.dot(u, e) * e
        n = np.linalg.norm(u)
        if n > 1e-9:
            basis.append(u / n)
    return basis


def project_onto_basis(v: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    if not basis:
        return np.zeros_like(v)
    return sum((np.dot(v, e) * e for e in basis), start=np.zeros_like(v))
