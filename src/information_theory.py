"""이산 확률분포의 엔트로피, 교차 엔트로피, KL 발산."""

import numpy as np

from ._validation import real_array


def distribution(values, name="distribution"):
    """합이 1인 비음수 1D 확률분포를 검증한다."""
    values = real_array(values, name, 1)
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be nonnegative and sum to one")
    return values


def entropy(p):
    """H(P)=-Σp log p를 계산한다; 0 log 0=0, 로그 단위는 nat."""
    p = distribution(p)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))


def cross_entropy(p, q):
    """H(P,Q)=-Σp log q; p>0,q=0인 항이 있으면 +inf를 반환한다."""
    p, q = distribution(p, "p"), distribution(q, "q")
    if p.shape != q.shape:
        raise ValueError("distribution shapes must match")
    positive = p > 0
    if np.any(q[positive] == 0):
        return float("inf")
    return float(-np.sum(p[positive] * np.log(q[positive])))


def kl_divergence(p, q):
    """KL(P||Q)=Σp log(p/q)를 0확률 규칙에 맞춰 계산한다."""
    return cross_entropy(p, q) - entropy(p)
