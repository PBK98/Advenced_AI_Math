"""수학 모듈의 공통 입력 검증."""

import numpy as np


def real_array(value, name, ndim=None):
    """유한 실수 배열을 반환하고 차원이 지정되면 확인한다."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be nonempty and finite")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    return array


def positive(value, name):
    """유한 양의 스칼라를 반환한다."""
    array = real_array(value, name, ndim=0)
    if array <= 0:
        raise ValueError(f"{name} must be positive")
    return float(array)


def integer(value, name, minimum=1):
    """bool을 제외한 정수 하한을 검증한다."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)
