"""행렬 변환, Power Iteration, SVD 기반 저랭크 이미지 근사."""

from dataclasses import dataclass

import numpy as np

from ._validation import integer, positive, real_array


def rotation(theta):
    """라디안 theta만큼 반시계 회전하는 2×2 행렬을 반환한다."""
    theta = float(real_array(theta, "theta", ndim=0))
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def scaling(sx=2.0, sy=0.5):
    """축별 배율을 대각선에 둔 스케일링 행렬을 반환한다."""
    return np.diag([float(real_array(sx, "sx", 0)), float(real_array(sy, "sy", 0))])


def shear(k=1.0):
    """(x,y)→(x+ky,y)인 x방향 전단 행렬을 반환한다."""
    return np.array([[1.0, float(real_array(k, "k", 0))], [0.0, 1.0]])


def unit_circle(n=400):
    """중복 끝점 없이 반시계 순서의 단위 원 점들을 (n,2)로 반환한다."""
    n = integer(n, "n", 3)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack((np.cos(theta), np.sin(theta)))


def transform(points, matrix):
    """행에 쌓인 2D 점에 열벡터 변환 A를 적용한다: points @ A.T."""
    points = real_array(points, "points", 2)
    matrix = real_array(matrix, "matrix", 2)
    if points.shape[1] != 2 or matrix.shape != (2, 2):
        raise ValueError("expected points (n,2) and matrix (2,2)")
    return points @ matrix.T


def polygon_area(points):
    """순서대로 주어진 다각형 경계의 면적을 신발끈 공식으로 계산한다."""
    points = real_array(points, "points", 2)
    if points.shape[1] != 2 or len(points) < 3:
        raise ValueError("expected at least three 2D boundary points")
    x, y = points.T
    return float(abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2)


def area_check(matrix, n=400):
    """변환 전후 면적비와 |det(A)|를 비교한다; 특이행렬은 절대오차 사용."""
    points = unit_circle(n)
    before = polygon_area(points)
    after = polygon_area(transform(points, matrix))
    determinant = float(np.linalg.det(real_array(matrix, "matrix", 2)))
    ratio = after / before
    absolute_error = abs(ratio - abs(determinant))
    relative_error = absolute_error / abs(determinant) if determinant != 0 else None
    return {"determinant": determinant, "area_ratio": ratio,
            "absolute_error": absolute_error, "relative_error": relative_error}


def plot_transformations():
    """원과 변환 결과를 겹쳐 그린 Figure, Axes를 반환한다."""
    import matplotlib.pyplot as plt

    points = unit_circle()
    matrices = [rotation(np.pi / 4), scaling(), shear()]
    titles = ["Rotation: 45 degrees", "Scaling: (2, 0.5)", "Shear: k=1"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, matrix, title in zip(axes, matrices, titles):
        changed = transform(points, matrix)
        ax.plot(*np.vstack([points, points[0]]).T, label="Original", color="tab:blue")
        ax.plot(*np.vstack([changed, changed[0]]).T, "--", label="Transformed", color="tab:red")
        # 원은 회전 전후 겹치므로 동일한 기준점의 이동도 표시한다.
        ax.scatter(*points[0], color="tab:blue", s=45)
        ax.scatter(*changed[0], color="tab:red", marker="x", s=60)
        ax.set(title=f"{title}\ndet={np.linalg.det(matrix):.2f}", xlabel="x", ylabel="y")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    return fig, axes


@dataclass(frozen=True)
class PowerResult:
    """지배 고유쌍의 추정값과 수렴 진단값."""

    eigenvalue: float
    eigenvector: np.ndarray
    iterations: int
    residual: float
    converged: bool


def power_iteration(matrix, initial=None, tol=1e-10, max_iter=2000, seed=42):
    """실수 대칭행렬의 절댓값 최대 고유값을 반복 계산한다.

    고유값 계산 라이브러리는 사용하지 않는다. 유일한 지배 고유값과
    초기벡터의 해당 방향 성분이 필요하다. 수렴하지 않으면 converged=False.
    잔차가 작아도 초기벡터가 지배 방향에 직교하면 다른 고유쌍일 수 있다.
    """
    matrix = real_array(matrix, "matrix", 2)
    if matrix.shape[0] != matrix.shape[1] or not np.allclose(matrix, matrix.T):
        raise ValueError("power_iteration expects a real symmetric square matrix")
    tol = positive(tol, "tol")
    max_iter = integer(max_iter, "max_iter")
    vector = np.random.default_rng(seed).normal(size=len(matrix)) if initial is None else real_array(initial, "initial", 1).copy()
    if vector.shape != (len(matrix),) or np.linalg.norm(vector) == 0:
        raise ValueError("initial must be a nonzero vector of matching size")
    vector /= np.linalg.norm(vector)
    for count in range(1, max_iter + 1):
        product = matrix @ vector
        norm = np.linalg.norm(product)
        if norm == 0:
            raise ValueError("iteration reached the nullspace; choose another initial vector")
        vector = product / norm
        value = float(vector @ matrix @ vector)
        residual = float(np.linalg.norm(matrix @ vector - value * vector))
        if residual <= tol * max(1.0, abs(value)):
            return PowerResult(value, vector, count, residual, True)
    return PowerResult(value, vector, count, residual, False)


def synthetic_image(size=128, seed=42):
    """외부 데이터 없이 재현 가능한 [0,1] 흑백 이미지를 NumPy로 만든다."""
    size = integer(size, "size", 2)
    y, x = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size), indexing="ij")
    rng = np.random.default_rng(seed)
    image = (0.4 * np.exp(-4 * ((x + 0.3) ** 2 + (y + 0.2) ** 2))
             + 0.3 * ((x - 0.3) ** 2 + (y - 0.2) ** 2 < 0.22)
             + 0.15 * np.sin(16 * (x + y)) ** 2 + 0.1 * (x + 1)
             + 0.03 * rng.random((size, size)))
    return (image - image.min()) / (image.max() - image.min())


def compress_image(image, k):
    """축소형 SVD의 상위 k개 U,s,Vt를 반환한다; k 범위는 엄격히 검증한다."""
    image = real_array(image, "image", 2)
    k = integer(k, "k")
    if k > min(image.shape):
        raise ValueError("k must not exceed min(image.shape)")
    u, s, vt = np.linalg.svd(image, full_matrices=False)
    return u[:, :k], s[:k], vt[:k, :]


def restore_image(u, s, vt):
    """SVD 성분을 (U*s)@Vt로 복원한다; 수치 검증을 위해 clip하지 않는다."""
    u, s, vt = real_array(u, "u", 2), real_array(s, "s", 1), real_array(vt, "vt", 2)
    if u.shape[1] != len(s) or vt.shape[0] != len(s):
        raise ValueError("SVD factor shapes do not match")
    return (u * s) @ vt


def plot_svd_compression(image, ranks=(10, 50, 100)):
    """원본과 각 rank 복원 그림 및 실제 오차/저장량 지표를 반환한다."""
    import matplotlib.pyplot as plt

    image = real_array(image, "image", 2)
    if not ranks:
        raise ValueError("at least one rank is required")
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(3.6 * (len(ranks) + 1), 4), constrained_layout=True)
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    metrics = []
    for ax, k in zip(axes[1:], ranks):
        u, s, vt = compress_image(image, k)
        restored = restore_image(u, s, vt)
        mse = float(np.mean((image - restored) ** 2))
        storage = int(u.size + s.size + vt.size)
        metrics.append({"k": int(k), "mse": mse, "stored_values": storage,
                        "original_values": int(image.size)})
        ax.imshow(np.clip(restored, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"k={k}\nMSE={mse:.2e}\nstorage={storage / image.size:.1%}")
    for ax in axes:
        ax.axis("off")
    return fig, metrics
