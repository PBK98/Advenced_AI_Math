"""GD, Momentum, Adam, Newton 방법과 2차원 수렴 경로 시각화."""

import numpy as np

from ._validation import integer, positive, real_array


class VanillaGD:
    """θ←θ-lr*g인 기본 경사하강법."""

    def __init__(self, lr=0.1):
        """유한 양의 학습률을 저장한다."""
        self.lr = positive(lr, "lr")

    def reset(self):
        """상태 없는 GD의 공통 옵티마이저 인터페이스."""

    def step(self, parameters, gradient):
        """동일 shape의 매개변수와 기울기로 새 배열을 반환한다."""
        parameters = real_array(parameters, "parameters")
        gradient = real_array(gradient, "gradient")
        if parameters.shape != gradient.shape:
            raise ValueError("parameter and gradient shapes must match")
        return parameters - self.lr * gradient


class Momentum(VanillaGD):
    """v←βv+g, θ←θ-lr*v인 heavy-ball Momentum."""

    def __init__(self, lr=0.1, beta=0.9):
        """Momentum 계수와 초기 속도(None)를 설정한다."""
        super().__init__(lr)
        self.beta = float(real_array(beta, "beta", 0))
        if not 0 <= self.beta < 1:
            raise ValueError("beta must be in [0,1)")
        self.velocity = None

    def reset(self):
        """다음 독립 실험을 위해 누적 속도를 초기화한다."""
        self.velocity = None

    def step(self, parameters, gradient):
        """기울기 방향을 누적해 새 매개변수 배열을 반환한다."""
        parameters = real_array(parameters, "parameters")
        gradient = real_array(gradient, "gradient")
        if parameters.shape != gradient.shape:
            raise ValueError("parameter and gradient shapes must match")
        if self.velocity is None:
            self.velocity = np.zeros_like(parameters)
        if self.velocity.shape != parameters.shape:
            raise ValueError("reset optimizer before changing parameter shape")
        self.velocity = self.beta * self.velocity + gradient
        return parameters - self.lr * self.velocity


class Adam(VanillaGD):
    """편향 보정한 1·2차 모멘트로 좌표별 이동량을 조절하는 Adam."""

    def __init__(self, lr=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """학습률과 모멘트 계수, 양의 안정화 상수를 설정한다."""
        super().__init__(lr)
        self.beta1 = float(real_array(beta1, "beta1", 0))
        self.beta2 = float(real_array(beta2, "beta2", 0))
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("betas must be in [0,1)")
        self.epsilon = positive(epsilon, "epsilon")
        self.reset()

    def reset(self):
        """누적 평균과 반복 횟수를 초기화한다."""
        self.first = self.second = None
        self.t = 0

    def step(self, parameters, gradient):
        """m̂/(√v̂+ε)를 사용해 새 매개변수 배열을 반환한다."""
        parameters = real_array(parameters, "parameters")
        gradient = real_array(gradient, "gradient")
        if parameters.shape != gradient.shape:
            raise ValueError("parameter and gradient shapes must match")
        if self.first is None:
            self.first, self.second = np.zeros_like(parameters), np.zeros_like(parameters)
        if self.first.shape != parameters.shape:
            raise ValueError("reset optimizer before changing parameter shape")
        self.t += 1
        self.first = self.beta1 * self.first + (1 - self.beta1) * gradient
        self.second = self.beta2 * self.second + (1 - self.beta2) * gradient ** 2
        first_hat = self.first / (1 - self.beta1 ** self.t)
        second_hat = self.second / (1 - self.beta2 ** self.t)
        return parameters - self.lr * first_hat / (np.sqrt(second_hat) + self.epsilon)


def optimize(gradient_function, initial, optimizer, steps=100):
    """초기점을 포함하는 (steps+1,d) 경로를 반환하고 실험 전 상태를 reset한다."""
    parameters = real_array(initial, "initial", 1).copy()
    steps = integer(steps, "steps", 0)
    optimizer.reset()
    path = [parameters.copy()]
    for _ in range(steps):
        parameters = optimizer.step(parameters, gradient_function(parameters))
        if not np.all(np.isfinite(parameters)):
            raise FloatingPointError("optimizer trajectory became nonfinite")
        path.append(parameters.copy())
    return np.asarray(path)


def newton_optimize(gradient_function, hessian_function, initial, steps=5, damping=1.0):
    """HΔ=g를 풀어 θ←θ-damping*Δ로 이동한다; Hessian은 양의 정부호를 요구한다."""
    parameters = real_array(initial, "initial", 1).copy()
    steps = integer(steps, "steps", 0)
    damping = positive(damping, "damping")
    path = [parameters.copy()]
    for _ in range(steps):
        hessian = real_array(hessian_function(parameters), "hessian", 2)
        gradient = real_array(gradient_function(parameters), "gradient", 1)
        if hessian.shape != (len(parameters), len(parameters)) or gradient.shape != parameters.shape:
            raise ValueError("Hessian or gradient shape mismatch")
        if not np.allclose(hessian, hessian.T):
            raise ValueError("Hessian must be symmetric")
        try:
            np.linalg.cholesky(hessian)
        except np.linalg.LinAlgError as error:
            raise ValueError("Hessian must be positive definite") from error
        parameters = parameters - damping * np.linalg.solve(hessian, gradient)
        if not np.all(np.isfinite(parameters)):
            raise FloatingPointError("Newton trajectory became nonfinite")
        path.append(parameters.copy())
    return np.asarray(path)


def plot_paths(function, paths, title="Optimization paths"):
    """동일 등고선 위에 명명된 2D 경로들을 점선으로 겹쳐 표시한다."""
    import matplotlib.pyplot as plt

    if not paths:
        raise ValueError("at least one path is required")
    arrays = {name: real_array(path, name, 2) for name, path in paths.items()}
    if any(path.shape[1] != 2 for path in arrays.values()):
        raise ValueError("paths must have shape (n,2)")
    bound = max(1.0, max(float(np.max(np.abs(path))) for path in arrays.values()) * 1.1)
    grid = np.linspace(-bound, bound, 130)
    x, y = np.meshgrid(grid, grid)
    z = np.array([function(point) for point in np.column_stack((x.ravel(), y.ravel()))]).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.contour(x, y, z, levels=15, cmap="Greys", alpha=0.5)
    for name, path in arrays.items():
        ax.plot(*path.T, "--", marker=".", markersize=3, linewidth=1, label=name)
        ax.scatter(*path[-1], marker="x", s=35)
    ax.scatter(0, 0, marker="*", s=80, color="black", label="Minimum")
    ax.set(title=title, xlabel="x", ylabel="y", xlim=(-bound, bound), ylim=(-bound, bound))
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    return fig, ax
