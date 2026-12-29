"""중심차분, 다변수 Gradient 및 등고선 시각화."""

import numpy as np

from ._validation import positive, real_array


def central_difference(function, x, h=1e-5):
    """f'(x)≈[f(x+h)-f(x-h)]/(2h)로 스칼라 도함수를 근사한다."""
    x = float(real_array(x, "x", 0))
    h = positive(h, "h")
    right = float(real_array(function(x + h), "f(x+h)", 0))
    left = float(real_array(function(x - h), "f(x-h)", 0))
    return (right - left) / (2 * h)


def numerical_gradient(function, point, h=1e-5):
    """각 좌표만 ±h로 변화시켜 스칼라 함수의 Gradient를 계산한다."""
    point = real_array(point, "point", 1)
    h = positive(h, "h")
    result = np.empty_like(point)
    for index in range(len(point)):
        right, left = point.copy(), point.copy()
        right[index] += h
        left[index] -= h
        result[index] = (float(real_array(function(right), "f(right)", 0))
                         - float(real_array(function(left), "f(left)", 0))) / (2 * h)
    return result


def quadratic(point):
    """f(x,y)=x²+y²를 계산한다."""
    point = real_array(point, "point", 1)
    if point.shape != (2,):
        raise ValueError("point must have shape (2,)")
    return float(point @ point)


def quadratic_gradient(point):
    """∇f=(2x,2y)를 반환한다."""
    point = real_array(point, "point", 1)
    if point.shape != (2,):
        raise ValueError("point must have shape (2,)")
    return 2 * point


def elliptical(point):
    """f(x,y)=x²+10y²를 계산한다."""
    point = real_array(point, "point", 1)
    if point.shape != (2,):
        raise ValueError("point must have shape (2,)")
    return float(point[0] ** 2 + 10 * point[1] ** 2)


def elliptical_gradient(point):
    """∇f=(2x,20y)를 반환한다."""
    point = real_array(point, "point", 1)
    if point.shape != (2,):
        raise ValueError("point must have shape (2,)")
    return np.array([2 * point[0], 20 * point[1]])


def plot_gradient():
    """x²+y²의 등고선과 증가 방향 Gradient 화살표를 그린다."""
    import matplotlib.pyplot as plt

    grid = np.linspace(-3, 3, 200)
    x, y = np.meshgrid(grid, grid)
    arrows = np.linspace(-2, 2, 5)
    ax_x, ax_y = np.meshgrid(arrows, arrows)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    contours = ax.contour(x, y, x ** 2 + y ** 2, levels=[1, 2, 4, 6, 8, 12], colors=plt.get_cmap("Blues")(np.linspace(0.45, 0.95, 6)))
    ax.clabel(contours, fontsize=8)
    points = np.column_stack((ax_x.ravel(), ax_y.ravel()))
    vectors = np.array([quadratic_gradient(point) for point in points])
    ax.quiver(ax_x, ax_y, vectors[:, 0].reshape(ax_x.shape), vectors[:, 1].reshape(ax_y.shape),
              color="tab:red", angles="xy", scale_units="xy", scale=7)
    ax.set(title="Gradient of x²+y² (increasing direction)", xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    return fig, ax
