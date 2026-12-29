"""과제의 필수·보너스 실험을 실행하고 PNG와 검증 지표를 저장한다."""

import json
from pathlib import Path

import numpy as np

from .calculus import (central_difference, elliptical, elliptical_gradient,
                       plot_gradient, quadratic, quadratic_gradient)
from .information_theory import cross_entropy, entropy, kl_divergence
from .linear_algebra import (area_check, plot_svd_compression, plot_transformations,
                             power_iteration, rotation, scaling, shear, synthetic_image, compress_image)
from .neural_network import backward, fixed_example, forward, gradient_check
from .optimizer import Adam, Momentum, VanillaGD, newton_optimize, optimize, plot_paths
from .probability import plot_distributions, softmax


def check(condition, message):
    """Python -O에서도 유지되는 실험 검증이며 실패 원인을 명시한다."""
    if not condition:
        raise RuntimeError(f"Numerical check failed: {message}")


def run_all(output_dir):
    """모든 실험을 seed=42로 재현하고 수치 허용오차를 검증한다."""
    import matplotlib.pyplot as plt

    np.random.seed(42)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assets = output_dir / "assets"
    assets.mkdir(exist_ok=True)
    result = {"seed": 42, "conventions": {
        "normal_second_parameter": "variance", "image_shape": [128, 128],
        "target": 1, "momentum": "v=beta*v+g; theta=theta-lr*v"}}

    def save(fig, filename):
        """Figure를 저장하고 닫아 반복 실행의 메모리 사용을 제한한다."""
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)

    fig, _ = plot_transformations()
    save(fig, "linear_transformations.png")
    result["area_checks"] = {name: area_check(matrix) for name, matrix in {
        "rotation": rotation(np.pi / 4), "scaling": scaling(), "shear": shear(),
        "scaling_area3": scaling(2.0, 1.5)}.items()}
    check(all(item["relative_error"] <= 0.01 for item in result["area_checks"].values()),
          "area-ratio relative error must be <= 1%")

    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    power = power_iteration(matrix)
    # eig는 이 검증 블록에서만 사용하며 Power Iteration 구현에는 사용하지 않는다.
    values, _ = np.linalg.eig(matrix)
    reference = float(values[np.argmax(np.abs(values))].real)
    relative_error = abs(power.eigenvalue - reference) / abs(reference)
    check(power.converged and relative_error <= 0.05, "Power Iteration must converge within 5% of eig")
    result["power_iteration"] = {
        "eigenvalue": power.eigenvalue, "eigenvector": power.eigenvector.tolist(),
        "reference": reference, "relative_error": relative_error,
        "iterations": power.iterations, "residual": power.residual}

    image = synthetic_image()
    np.save(assets / "synthetic_grayscale.npy", image)
    plt.imsave(assets / "synthetic_grayscale.png", image, cmap="gray", vmin=0, vmax=1)
    fig, result["svd"] = plot_svd_compression(image)
    save(fig, "svd_compression.png")
    for k in (10, 50, 100):
        u, s, vt = compress_image(image, k)
        np.savez_compressed(assets / f"svd_k{k}.npz", u=u, s=s, vt=vt)
    check(all(right["mse"] <= left["mse"] + 1e-15 for left, right in zip(result["svd"], result["svd"][1:])),
          "SVD reconstruction error must not increase with rank")

    derivative = central_difference(lambda x: x ** 2, 3.0)
    result["derivative"] = {"value": derivative, "absolute_error": abs(derivative - 6)}
    check(abs(derivative - 6) <= 1e-4, "central-difference absolute error must be <= 1e-4")
    fig, _ = plot_gradient()
    save(fig, "gradient.png")

    x, parameters, target = fixed_example()
    cache = forward(x, parameters)
    loss, gradients, intermediate = backward(x, parameters, target)
    errors = gradient_check(x, parameters, target)
    check(max(errors.values()) < 1e-7, "backprop gradient-check error must be < 1e-7")
    result["backprop"] = {
        "forward": {key: np.asarray(value).tolist() for key, value in cache.items()},
        "loss": loss, "gradients": {key: np.asarray(value).tolist() for key, value in gradients.items()},
        "intermediates": {key: np.asarray(value).tolist() for key, value in intermediate.items()},
        "gradient_check_max_errors": errors}

    initial = np.array([5.0, 5.0])
    canonical = optimize(quadratic_gradient, initial, VanillaGD(lr=0.1), steps=100)
    radius = float(np.linalg.norm(canonical[-1]))
    check(radius < 0.1, "GD must reach radius < 0.1 after 100 steps")
    result["gd_required"] = {"lr": 0.1, "steps": 100, "final": canonical[-1].tolist(), "radius": radius}
    fig, _ = plot_paths(quadratic, {"GD lr=0.1": canonical}, "Required GD convergence: x²+y²")
    save(fig, "gd_convergence.png")

    learning_rates = [0.1, 0.5, 0.75, 1.0, 1.1]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    rate_results = {}
    for lr in learning_rates:
        path = optimize(quadratic_gradient, initial, VanillaGD(lr=lr), steps=100)
        radii = np.linalg.norm(path, axis=1)
        ax.semilogy(np.maximum(radii, 1e-16), label=f"lr={lr}")
        rate_results[str(lr)] = float(radii[-1])
    ax.set(title="Learning rate: radius vs iteration (display floor 1e-16)", xlabel="Iteration", ylabel="Distance to origin")
    ax.legend()
    ax.grid(alpha=0.25)
    save(fig, "learning_rates.png")
    divergent = optimize(quadratic_gradient, initial, VanillaGD(lr=1.1), steps=12)
    fig, _ = plot_paths(quadratic, {"GD lr=1.1": divergent}, "Divergence: x²+y², lr=1.1 (12 steps)")
    save(fig, "gd_divergence.png")
    result["learning_rates_final_radius"] = rate_results
    check(rate_results["0.5"] == 0 and rate_results["1.1"] > np.linalg.norm(initial),
          "learning-rate convergence and divergence must match the quadratic recurrence")

    comparisons = {}
    histories = {}
    for name, function, gradient in [("circular", quadratic, quadratic_gradient),
                                       ("elliptical", elliptical, elliptical_gradient)]:
        paths = {"Vanilla GD lr=0.01": optimize(gradient, initial, VanillaGD(lr=0.01)),
                 "Momentum lr=0.01 beta=0.9": optimize(gradient, initial, Momentum(lr=0.01, beta=0.9))}
        fig, _ = plot_paths(function, paths, f"{name}: same lr and initial point")
        save(fig, f"optimizer_{name}.png")
        comparisons[name] = {label: {"final": path[-1].tolist(), "loss": function(path[-1]),
                                    "radius": float(np.linalg.norm(path[-1]))} for label, path in paths.items()}
        if name == "elliptical":
            histories = paths
    result["optimizer_comparison"] = comparisons

    # lr=.01은 GD 지그재그가 없다. 별도 lr=.09 실험에서 y배율 -0.8을 관찰한다.
    zigzag_paths = {
        "Vanilla GD lr=0.09": optimize(elliptical_gradient, initial, VanillaGD(lr=0.09)),
        "Momentum lr=0.09 beta=0.9": optimize(elliptical_gradient, initial, Momentum(lr=0.09, beta=0.9))}
    fig, _ = plot_paths(elliptical, zigzag_paths, "Elliptical zigzag: lr=0.09 (both methods)")
    save(fig, "optimizer_elliptical_zigzag.png")
    result["elliptical_zigzag"] = {
        "lr": 0.09, "beta": 0.9,
        "gd_y_sign_changes": int(np.count_nonzero(np.diff(np.sign(zigzag_paths["Vanilla GD lr=0.09"][:, 1])))),
        "final_losses": {label: elliptical(path[-1]) for label, path in zigzag_paths.items()}}

    histories["Adam lr=0.1"] = optimize(elliptical_gradient, initial, Adam(lr=0.1))
    histories["Newton damping=1"] = newton_optimize(elliptical_gradient, lambda _: np.diag([2., 20.]), initial, steps=1)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for label, path in histories.items():
        ax.semilogy(np.maximum([elliptical(point) for point in path], 1e-20), label=label)
    ax.set(title="Bonus: objective convergence (display floor 1e-20)", xlabel="Iteration", ylabel="x²+10y²")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save(fig, "bonus_optimizers.png")
    result["bonus_final_losses"] = {label: elliptical(path[-1]) for label, path in histories.items()}

    fig, _ = plot_distributions()
    save(fig, "probability_distributions.png")
    probabilities = softmax(np.array([1000., 1001., 1002.]))
    sum_error = abs(float(probabilities.sum()) - 1)
    check(sum_error <= 1e-6, "Softmax probability-sum error must be <= 1e-6")
    result["softmax"] = {"probabilities": probabilities.tolist(), "sum_error": sum_error}
    p, q = np.array([0.5, 0.5]), np.array([0.8, 0.2])
    result["information_theory"] = {"entropy": entropy(p), "cross_entropy": cross_entropy(p, q), "kl": kl_divergence(p, q)}
    result["generated_figures"] = [
        "linear_transformations.png", "svd_compression.png", "gradient.png", "gd_convergence.png",
        "learning_rates.png", "gd_divergence.png", "optimizer_circular.png", "optimizer_elliptical.png",
        "optimizer_elliptical_zigzag.png", "bonus_optimizers.png", "probability_distributions.png"]
    (output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = ["# 실험 결과", "", "`python -m src`로 생성한 결과입니다.", "",
               f"- Power Iteration: λ={power.eigenvalue:.10f}, 상대오차={relative_error:.2e}",
               f"- 중심차분: {derivative:.10f}, 절대오차={abs(derivative - 6):.2e}",
               f"- 역전파 중심차분 최대오차: {max(errors.values()):.2e}",
               f"- GD(lr=0.1,100회) 최종 반경: {radius:.3e}",
               f"- Softmax 확률합 오차: {sum_error:.2e}", "",
               "- 추가 면적 실험 S(2,1.5): det=3, 면적비=3 (세부 오차는 JSON 참고).", "",
               "수치 세부사항과 설정은 [results.json](results.json)을 참고하세요.", "",
               "## 같은 학습률 0.01, 초기점 (5,5), 100회 비교", "",
               "| 함수 | 방법 | 최종 손실 | 최종 반경 |", "|---|---|---|---|"]
    for name, comparison in comparisons.items():
        for label, metrics in comparison.items():
            summary.append(f"| {name} | {label} | {metrics['loss']:.6g} | {metrics['radius']:.6g} |")
    summary += ["", "lr=0.01에서 GD는 지그재그 없이 단조 수렴합니다. 별도 lr=0.09 타원형 실험에서는 GD의 y부호가 매회 바뀝니다.",
                "이 추가 설정에서 Momentum이 진동을 줄이거나 더 빠르다는 보장은 없습니다. 실제 경로와 최종 손실은 그림 및 JSON을 참고하세요.",
                "Momentum의 우위는 설정에 따라 달라집니다. Adam은 별도 lr=0.1이며, Newton은 정확한 Hessian을 쓰는 이차함수에서의 비교입니다.", ""]
    for filename in result["generated_figures"]:
        summary.extend([f"![{filename.removesuffix('.png')}]({filename})", ""])
    (output_dir / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    return result
