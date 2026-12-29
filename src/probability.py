"""확률분포, 안정적인 활성화 함수, 음의 로그우도 기반 손실."""

import numpy as np

from ._validation import positive, real_array


def sigmoid(logits):
    """exp(-|z|)를 사용해 overflow 없이 Sigmoid를 계산한다."""
    logits = real_array(logits, "logits")
    exp_negative_abs = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1 / (1 + exp_negative_abs), exp_negative_abs / (1 + exp_negative_abs))


def softmax(logits):
    """마지막 축에 대해 최댓값을 빼서 안정적인 Softmax를 계산한다."""
    logits = real_array(logits, "logits")
    if logits.ndim == 0:
        raise ValueError("softmax requires at least one dimension")
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def normal_pdf(x, mean=0.0, variance=1.0):
    """N(mean,variance)의 밀도함수를 계산한다; 두 번째 모수는 분산이다."""
    x = real_array(x, "x")
    mean = float(real_array(mean, "mean", 0))
    variance = positive(variance, "variance")
    return np.exp(-((x - mean) ** 2) / (2 * variance)) / np.sqrt(2 * np.pi * variance)


def bernoulli_pmf(values, p):
    """0/1 결과의 베르누이 확률질량함수를 계산한다."""
    values = real_array(values, "values")
    p = float(real_array(p, "p", 0))
    if not 0 <= p <= 1 or not np.all((values == 0) | (values == 1)):
        raise ValueError("p must be in [0,1] and outcomes must be 0 or 1")
    return np.where(values == 1, p, 1 - p)


def mse(predictions, targets):
    """동일 shape 예측·정답의 평균제곱오차를 반환한다."""
    predictions = real_array(predictions, "predictions")
    targets = real_array(targets, "targets")
    if predictions.shape != targets.shape:
        raise ValueError("prediction and target shapes must match")
    return float(np.mean((predictions - targets) ** 2))


def bce_with_logits(logits, targets):
    """logaddexp(0,z)-y*z의 평균으로 안정적인 BCE를 계산한다."""
    logits = real_array(logits, "logits")
    targets = real_array(targets, "targets")
    if logits.shape != targets.shape or np.any((targets < 0) | (targets > 1)):
        raise ValueError("targets must have matching shape and values in [0,1]")
    return float(np.mean(np.logaddexp(0, logits) - targets * logits))


def categorical_cross_entropy(logits, targets):
    """마지막 축의 확률분포 정답에 대한 평균 카테고리 CE를 계산한다."""
    logits = real_array(logits, "logits")
    targets = real_array(targets, "targets")
    if logits.ndim == 0 or logits.shape != targets.shape:
        raise ValueError("logits and targets must have equal nonscalar shapes")
    if np.any(targets < 0) or not np.allclose(targets.sum(axis=-1), 1):
        raise ValueError("targets must be probability distributions on the last axis")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return float(-np.mean(np.sum(targets * log_probabilities, axis=-1)))


def plot_distributions():
    """정규 PDF 2종과 베르누이 PMF 2종을 각각 같은 축에 비교한다."""
    import matplotlib.pyplot as plt

    x = np.linspace(-4, 5, 600)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for mean, variance in [(0, 1), (2, 0.5)]:
        axes[0].plot(x, normal_pdf(x, mean, variance), label=f"N({mean}, {variance})")
    axes[0].set(title="Normal PDF (second parameter = variance)", xlabel="x", ylabel="Density")
    for offset, p in [(-0.18, 0.3), (0.18, 0.7)]:
        axes[1].bar(np.array([0, 1]) + offset, bernoulli_pmf([0, 1], p), width=0.34, label=f"B({p})")
    axes[1].set(title="Bernoulli PMF", xlabel="Outcome", ylabel="Probability", xticks=[0, 1], ylim=(0, 1))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    return fig, axes
