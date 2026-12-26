"""Fit the seven-position DFlash2 greedy acceptance curve from target-labeled candidates."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

PRIOR = np.array([0.7, 0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45])


def fit(labels):
    _, pos, q, y, cap = labels.T
    x = np.column_stack([q, np.eye(7)[pos.astype(int)]])

    def loss(w):
        z = x @ w
        pred = np.minimum(expit(z), cap)
        safe = np.clip(pred, 1e-10, 1 - 1e-10)
        nll = -np.sum(y * np.log(safe) + (1 - y) * np.log1p(-safe))
        precision = np.array([50] + [4] * 7)
        grad = x.T @ ((pred - y) * (expit(z) < cap)) + precision * (w - PRIOR)
        return nll + 0.5 * np.dot(precision, (w - PRIOR) ** 2), grad

    r = minimize(
        loss, PRIOR, jac=True, method="L-BFGS-B", bounds=[(0.01, 5)] + [(-8, 8)] * 7
    )
    if not r.success:
        raise RuntimeError(r.message)
    print("labels", len(y), "mean nll", loss(PRIOR)[0] / len(y), r.fun / len(y))
    return r.x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    labels = np.loadtxt(args.labels, ndmin=2)
    # One warmup request of the stock policy precedes the training inputs.
    labels = labels[labels[:, 0] != labels[0, 0]]
    coeff = fit(labels)
    print(coeff)
    with args.out.open("x") as f:
        np.savetxt(f, coeff, fmt="%.7g")
