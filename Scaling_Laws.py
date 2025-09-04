import numpy as np
from scipy.odr import odr_error


def assignment_matrix(n, m, d):
    """
    Return an (n x m) binary array with each row summing to d.
    Assumes 1 <= d <= m.
    """
    if not (1 <= d <= m):
        raise ValueError("Require 1 <= d <= m.")

    rng = np.random.default_rng()
    # Generate random scores per row/column and pick the top-d columns per row
    scores = rng.random((n, m))
    cols = np.argpartition(scores, -d, axis=1)[:, -d:]  # indices of top-d per row

    A = np.zeros((n, m), dtype=np.uint8)
    row_idx = np.repeat(np.arange(n), d)
    A[row_idx, cols.reshape(-1)] = 1
    return A

def parallel_model(n, m, d, lambdas, T=1):
    pjs = np.asarray([1 - np.exp(-lj * T) for lj in lambdas])
    assert(np.shape(pjs) == np.shape([0 for _ in range(m)]))
    A = assignment_matrix(n, m, d)

    bernoullis = np.random.binomial(1, pjs, size=A.shape)
    return np.multiply(A, bernoullis), np.asarray([1/(d*p) for p in pjs])

def serial_model(n, m, d, lambdas, T=1):
    A = assignment_matrix(n, m, d)
    ljs = A.sum(axis=0)
    Kjs = np.asarray([min(l, np.random.poisson(lam * T)) for l, lam in zip(ljs, lambdas)])
    means = np.asarray([0. for _ in range(m)]); trials=1000
    for _ in range(trials):
        Kj_ = np.asarray([min(l, np.random.poisson(lam * T)) for l, lam in zip(ljs, lambdas)])
        means += Kj_
    means /= trials

    A_mod = np.zeros_like(A, dtype=np.uint8)
    for j in range(m):
        ones_idx = np.flatnonzero(A[:, j])  # rows where column j is 1
        if Kjs[j] == 0 or ones_idx.size == 0:
            continue
        if Kjs[j] > len(ones_idx):
            raise ValueError(f"Kjs[{j}] = {Kjs[j]} exceeds column sum {len(ones_idx)}")

        # choose which ones to keep
        keep_idx = np.random.choice(ones_idx, size=int(Kjs[j]), replace=False)
        A_mod[keep_idx, j] = 1

    return A_mod, means/ ljs

n=100
m=120
d=20

A, estimator = parallel_model(n, m, d, np.asarray([np.random.choice([1,2,3,4,5]) for i in range(m)]))
print(np.linalg.norm(A @ estimator - np.ones(n)))

