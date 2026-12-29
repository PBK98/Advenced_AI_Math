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
    """KL(P||Q)를 직접 합산하고 부동소수점 반올림의 음수는 0으로 보정한다.

    H(P,Q)-H(P)의 상쇄를 피한다. 검증된 확률분포의 KL은 수학적으로
    비음수이지만 직접 합산해도 극미한 음수가 나올 수 있다.
    """
    p, q = distribution(p, "p"), distribution(q, "q")
    if p.shape != q.shape:
        raise ValueError("distribution shapes must match")
    positive = p > 0
    if np.any(q[positive] == 0):
        return float("inf")
    value = float(np.sum(p[positive] * (np.log(p[positive]) - np.log(q[positive]))))
    return max(0.0, value)
