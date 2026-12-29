"""2→2→1 Sigmoid 신경망의 순전파와 수동 역전파."""

import numpy as np

from ._validation import real_array
from .probability import bce_with_logits, sigmoid


def fixed_example():
    """과제의 고정 입력과 매개변수, 예시 7쪽의 정답 1을 반환한다."""
    return (np.array([1.0, 0.0]),
            {"W1": np.array([[0.1, 0.2], [0.3, 0.4]]),
             "b1": np.zeros(2), "W2": np.array([0.5, 0.6]), "b2": np.array(0.0)},
            1.0)


def validate_parameters(parameters):
    """2→2→1 신경망의 모든 매개변수 shape와 유한성을 확인한다."""
    expected = {"W1": (2, 2), "b1": (2,), "W2": (2,), "b2": ()}
    if set(parameters) != set(expected):
        raise ValueError("expected W1, b1, W2, b2 parameters")
    result = {name: real_array(parameters[name], name) for name in expected}
    if any(result[name].shape != shape for name, shape in expected.items()):
        raise ValueError(f"parameter shapes must match {expected}")
    return result


def forward(x, parameters):
    """z1=W1@x+b1, a1=σ(z1), z2=W2@a1+b2, p=σ(z2)를 계산한다."""
    x = real_array(x, "x", 1)
    if x.shape != (2,):
        raise ValueError("x must have shape (2,)")
    parameters = validate_parameters(parameters)
    z1 = parameters["W1"] @ x + parameters["b1"]
    a1 = sigmoid(z1)
    z2 = parameters["W2"] @ a1 + parameters["b2"]
    return {"x": x.copy(), "z1": z1, "a1": a1, "z2": z2, "y_pred": sigmoid(z2)}


def backward(x, parameters, target):
    """BCE+Sigmoid의 δ2=p-y에서 시작해 모든 매개변수의 기울기를 유도한다.

    실제 학습용 기울기는 logit 기반 손실과 일치한다. dL/dp는 설명용이며
    극단적인 포화 확률에서는 무한대가 될 수 있으나 δ2는 안정적으로 계산된다.
    """
    target = float(real_array(target, "target", 0))
    if target not in (0.0, 1.0):
        raise ValueError("target must be 0 or 1")
    parameters = validate_parameters(parameters)
    cache = forward(x, parameters)
    p, a1 = cache["y_pred"], cache["a1"]
    if target == 1:
        d_pred = -1.0 / float(p) if p > 0 else -float("inf")
    else:
        d_pred = 1.0 / float(1 - p) if p < 1 else float("inf")
    delta2 = p - target
    d_a1 = delta2 * parameters["W2"]
    delta1 = d_a1 * a1 * (1 - a1)
    gradients = {"W1": np.outer(delta1, cache["x"]), "b1": delta1.copy(),
                 "W2": delta2 * a1, "b2": np.asarray(delta2)}
    intermediates = {"dL_dy_pred": np.asarray(d_pred), "dL_dz2": np.asarray(delta2),
                     "dL_da1": d_a1, "dL_dz1": delta1}
    loss = bce_with_logits(cache["z2"], np.asarray(target))
    return loss, gradients, intermediates


def gradient_check(x, parameters, target, h=1e-5):
    """모든 가중치와 편향을 중심차분으로 독립 검증해 최대 절대오차를 반환한다."""
    from ._validation import positive

    h = positive(h, "h")
    parameters = validate_parameters(parameters)
    _, analytical, _ = backward(x, parameters, target)
    errors = {}
    for name, values in parameters.items():
        numerical = np.zeros_like(values)
        for index in np.ndindex(values.shape):
            right = {key: value.copy() for key, value in parameters.items()}
            left = {key: value.copy() for key, value in parameters.items()}
            right[name][index] += h
            left[name][index] -= h
            right_loss = bce_with_logits(forward(x, right)["z2"], np.asarray(float(target)))
            left_loss = bce_with_logits(forward(x, left)["z2"], np.asarray(float(target)))
            numerical[index] = (right_loss - left_loss) / (2 * h)
        errors[name] = float(np.max(np.abs(numerical - analytical[name])))
    return errors
