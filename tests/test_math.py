"""수식의 독립 기준값, 수치 미분, 수렴 경계를 검증하는 unittest 테스트."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.calculus import central_difference, elliptical, elliptical_gradient, numerical_gradient, quadratic, quadratic_gradient
from src.information_theory import cross_entropy, entropy, kl_divergence
from src.linear_algebra import (area_check, compress_image, polygon_area, power_iteration,
                                restore_image, rotation, scaling, shear, transform, unit_circle)
from src.neural_network import backward, fixed_example, forward, gradient_check
from src.optimizer import Adam, Momentum, VanillaGD, newton_optimize, optimize
from src.probability import (bce_with_logits, bernoulli_pmf, categorical_cross_entropy,
                             mse, normal_pdf, sigmoid, softmax)


class LinearAlgebraTests(unittest.TestCase):
    """기하·고유쌍·SVD 요구사항과 주요 경계 조건."""

    def test_rotation_and_scaling(self):
        """90도 회전 기준점과 스케일링 후 좌표가 기하학적 정의와 일치한다."""
        np.testing.assert_allclose(transform([[1, 0]], rotation(np.pi / 2)), [[0, 1]], atol=1e-14)
        np.testing.assert_allclose(transform([[1, 2]], scaling()), [[2, 1]])
        np.testing.assert_allclose(transform([[1, 3]], shear(2)), [[7, 3]])

    def test_area_ratio_and_orientation(self):
        """면적비는 행렬식의 절댓값이며 반사·특이행렬도 처리한다."""
        for matrix in [rotation(0.7), scaling(), shear(), scaling(-2, 3)]:
            self.assertLess(area_check(matrix)["relative_error"], 0.01)
        self.assertEqual(area_check(scaling(1, 0))["relative_error"], None)
        self.assertEqual(polygon_area(transform(unit_circle(), scaling(1, 0))), 0)

    def test_power_against_eig(self):
        """직접 반복한 고유값이 검증 전용 eig의 지배 고유값과 5% 이내이다."""
        matrix = np.array([[4., 1.], [1., 3.]])
        result = power_iteration(matrix)
        values, _ = np.linalg.eig(matrix)
        reference = values[np.argmax(np.abs(values))]
        self.assertTrue(result.converged)
        self.assertLess(abs(result.eigenvalue - reference) / abs(reference), 0.05)
        self.assertLess(result.residual, 1e-8)

    def test_negative_dominant_eigenvalue(self):
        """대수적 최대가 아닌 절댓값 최대 고유값의 음수 부호를 보존한다."""
        result = power_iteration(np.diag([-5., 2.]), initial=[1., 1.])
        self.assertAlmostEqual(result.eigenvalue, -5, places=8)
        self.assertTrue(result.converged)

    def test_power_nonconvergence_and_invalid_inputs(self):
        """반복 한도와 영벡터·비대칭 입력을 명확히 처리한다."""
        result = power_iteration(np.diag([4., 3.]), initial=[1., 1.], max_iter=1)
        self.assertFalse(result.converged)
        for matrix, initial in [(np.eye(2), [0., 0.]), (np.array([[1, 2], [0, 1]]), None)]:
            with self.assertRaises(ValueError):
                power_iteration(matrix, initial=initial)

    def test_svd_full_rank_and_error_identity(self):
        """복원 오차 제곱은 버린 특이값 제곱합과 일치한다."""
        image = np.random.default_rng(42).random((9, 7))
        np.testing.assert_allclose(restore_image(*compress_image(image, 7)), image, atol=1e-13)
        restored = restore_image(*compress_image(image, 3))
        singular_values = np.linalg.svd(image, compute_uv=False)
        self.assertAlmostEqual(np.linalg.norm(image - restored, "fro") ** 2,
                               float(np.sum(singular_values[3:] ** 2)), places=12)

    def test_svd_rank_bounds(self):
        """64×64에 k=100을 조용히 적용하지 않고 오류로 알린다."""
        for k in [0, 100, 1.5, True]:
            with self.assertRaises(ValueError):
                compress_image(np.ones((64, 64)), k)


class CalculusAndBackpropTests(unittest.TestCase):
    """수치 미분과 수동 연쇄 법칙의 교차 검증."""

    def test_central_difference(self):
        """과제의 x=3 미분 오차가 1e-4 이하이다."""
        self.assertLess(abs(central_difference(lambda x: x ** 2, 3) - 6), 1e-4)
        self.assertAlmostEqual(central_difference(np.sin, 0.3), np.cos(0.3), places=8)

    def test_multivariable_gradient(self):
        """독립적인 수치 편미분이 분석적 Gradient와 일치한다."""
        np.testing.assert_allclose(numerical_gradient(lambda p: p[0] ** 2 + 10 * p[1] ** 2, [2., -3.]),
                                   [4., -60.], atol=1e-8)
        for point in [np.array([2., -3.]), np.array([-.4, .7]), np.array([1., 0.])]:
            for function, gradient, tangent in [
                    (quadratic, quadratic_gradient, np.array([-point[1], point[0]])),
                    (elliptical, elliptical_gradient, np.array([-10 * point[1], point[0]]))]:
                np.testing.assert_allclose(numerical_gradient(function, point), gradient(point), atol=1e-8)
                # 접선은 원/타원의 매개화에서 구하며 기울기 함수로부터 만들지 않는다.
                self.assertAlmostEqual(float(gradient(point) @ tangent), 0., places=12)

    def test_forward_checkpoints(self):
        """고정 예제의 순전파 중간값과 shape를 검증한다."""
        x, parameters, target = fixed_example()
        cache = forward(x, parameters)
        np.testing.assert_allclose(cache["z1"], [.1, .3])
        np.testing.assert_allclose(cache["a1"], [.52497918747894, .574442516811659])
        self.assertAlmostEqual(float(cache["z2"]), .6071551038264654, places=12)
        self.assertAlmostEqual(float(cache["y_pred"]), .6472915699946178, places=12)
        loss, gradients, intermediate = backward(x, parameters, target)
        self.assertAlmostEqual(loss, .4349584368514606, places=12)
        np.testing.assert_allclose(intermediate["dL_dz1"], [-.04397851580869701, -.051733504390925604])
        np.testing.assert_array_equal(gradients["W1"][:, 1], [0, 0])
        for name in parameters:
            self.assertEqual(gradients[name].shape, parameters[name].shape)

    def test_all_parameters_against_finite_differences(self):
        """고정 샘플과 두 입력이 모두 비영인 샘플에서 양쪽 정답을 검사한다."""
        fixed_x, parameters, _ = fixed_example()
        for x in [fixed_x, np.array([.7, -.4])]:
            for target in [0., 1.]:
                self.assertLess(max(gradient_check(x, parameters, target).values()), 1e-7)


class ProbabilityTests(unittest.TestCase):
    """확률분포 정규화와 안정적 손실, MLE 연결 검증."""

    def test_stable_sigmoid_and_softmax(self):
        """큰 logit에서 overflow 없이 계산하고 합과 평행이동 불변성을 확인한다."""
        with np.errstate(over="raise", invalid="raise"):
            np.testing.assert_allclose(sigmoid([-1000., 0., 1000.]), [0., .5, 1.])
            probabilities = softmax([1000., 1001., 1002.])
        self.assertLess(abs(probabilities.sum() - 1), 1e-6)
        np.testing.assert_allclose(probabilities, softmax([0., 1., 2.]))
        np.testing.assert_allclose(softmax([[0., 1.], [2., 3.]]).sum(axis=-1), [1., 1.])

    def test_distributions(self):
        """정규 PDF의 구간 적분과 베르누이 PMF 합을 확인한다."""
        self.assertAlmostEqual(float(normal_pdf(0., 0., 1.)), 1 / np.sqrt(2 * np.pi), places=12)
        self.assertAlmostEqual(float(normal_pdf(2., 2., .5)), 1 / np.sqrt(np.pi), places=12)
        x = np.linspace(-12, 12, 10001)
        for mean, variance in [(0, 1), (2, .5)]:
            self.assertAlmostEqual(float(np.trapezoid(normal_pdf(x, mean, variance), x)), 1., places=8)
        for p in [0., .3, .7, 1.]:
            self.assertAlmostEqual(float(bernoulli_pmf([0, 1], p).sum()), 1.)

    def test_bce_equals_bernoulli_nll(self):
        """독립적인 확률식에서 계산한 베르누이 NLL과 BCE가 같다."""
        logits = np.array([-.8, .2, 1.3])
        target = np.array([0., 1., 1.])
        p = sigmoid(logits)
        expected = -np.mean(target * np.log(p) + (1 - target) * np.log(1 - p))
        self.assertAlmostEqual(bce_with_logits(logits, target), float(expected), places=12)
        self.assertTrue(np.isfinite(bce_with_logits(np.array([-1000., 1000.]), np.array([1., 0.]))))

    def test_gaussian_nll_equals_scaled_mse_plus_constant(self):
        """고정 동일 분산의 정규 NLL은 MSE의 양의 배수와 상수의 합이다."""
        targets = np.array([1., 2., 4.])
        predictions = np.array([1.2, 2.3, 3.8])
        variance = .5
        # 아래 식은 잔차의 정규 밀도에서 직접 구한 평균 NLL이다.
        nll = -float(np.mean(np.log(normal_pdf(targets - predictions, variance=variance))))
        expected = .5 * np.log(2 * np.pi * variance) + mse(predictions, targets) / (2 * variance)
        self.assertAlmostEqual(nll, float(expected), places=12)

    def test_categorical_ce_and_gradient(self):
        """카테고리 CE의 값과 logit 기울기 p-y를 독립 중심차분으로 확인한다."""
        logits, target = np.array([.2, .7, -.3]), np.array([0., 1., 0.])
        self.assertAlmostEqual(categorical_cross_entropy(logits, target), -np.log(softmax(logits)[1]))
        np.testing.assert_allclose(numerical_gradient(lambda z: categorical_cross_entropy(z, target), logits),
                                   softmax(logits) - target, atol=1e-8)

    def test_invalid_probability_inputs(self):
        """잘못된 분산, shape 및 확률을 조용히 브로드캐스트하지 않는다."""
        for action in [lambda: normal_pdf([0], variance=0), lambda: softmax([np.nan]),
                       lambda: bce_with_logits([1], [0, 1]), lambda: bernoulli_pmf([2], .3)]:
            with self.assertRaises(ValueError):
                action()


class OptimizerTests(unittest.TestCase):
    """닫힌형 해와 알려진 단일 스텝으로 옵티마이저 동작을 검증한다."""

    def test_gd_required_convergence(self):
        """100회 후 반경 조건 및 닫힌형 θ_t=0.8^t θ_0를 확인한다."""
        path = optimize(quadratic_gradient, [5., 5.], VanillaGD(.1), steps=100)
        np.testing.assert_allclose(path[-1], np.array([5., 5.]) * .8 ** 100, rtol=1e-12)
        self.assertLess(np.linalg.norm(path[-1]), .1)
        self.assertEqual(path.shape, (101, 2))

    def test_lr_boundary_and_elliptical_limit(self):
        """lr=.5는 한 스텝 수렴, 1은 진동, 1.1은 발산한다."""
        np.testing.assert_array_equal(optimize(quadratic_gradient, [5, 5], VanillaGD(.5), 1)[-1], [0, 0])
        np.testing.assert_array_equal(optimize(quadratic_gradient, [5, 5], VanillaGD(1), 2)[-1], [5, 5])
        self.assertGreater(np.linalg.norm(optimize(quadratic_gradient, [5, 5], VanillaGD(1.1), 10)[-1]), 8)
        self.assertEqual(optimize(elliptical_gradient, [5, 5], VanillaGD(.05), 1)[-1, 1], 0)

    def test_momentum_hand_steps_and_reset(self):
        """정의 v=βv+g를 손계산 값과 비교하고 재실행 상태를 확인한다."""
        optimizer = Momentum(.1, .9)
        path = optimize(quadratic_gradient, [5, 5], optimizer, 2)
        np.testing.assert_allclose(path[1], [4, 4])
        np.testing.assert_allclose(path[2], [2.3, 2.3])
        np.testing.assert_allclose(optimize(quadratic_gradient, [5, 5], optimizer, 2), path)

    def test_adam_bias_corrected_first_step(self):
        """첫 스텝은 편향 보정 후 lr*sign(g)에 가까운 이동이다."""
        optimizer = Adam(.1)
        updated = optimizer.step([5., 5.], [2., -4.])
        np.testing.assert_allclose(updated, [4.9, 5.1], atol=1e-8)
        optimizer.reset()
        self.assertEqual(optimizer.t, 0)

    def test_newton_one_step(self):
        """정확한 Hessian을 쓰면 양의 정부호 이차함수는 한 번에 최소점에 도달한다."""
        path = newton_optimize(elliptical_gradient, lambda _: np.diag([2., 20.]), [5, 5], steps=1)
        np.testing.assert_allclose(path[-1], [0, 0], atol=1e-14)
        with self.assertRaisesRegex(ValueError, "Hessian must be positive definite"):
            newton_optimize(elliptical_gradient, lambda _: np.diag([1., -1.]), [5, 5], steps=1)

    def test_optimizers_reject_wrong_shape(self):
        """기울기의 자동 브로드캐스트에 따른 잘못된 업데이트를 방지한다."""
        for optimizer in [VanillaGD(), Momentum(), Adam()]:
            with self.assertRaises(ValueError):
                optimizer.step([1, 2], 1)

    def test_momentum_elliptical_comparison(self):
        """README의 lr=.01 최종 손실 우위와 별도 lr=.09 GD 지그재그를 검증한다."""
        gd = optimize(elliptical_gradient, [5., 5.], VanillaGD(.01))
        momentum = optimize(elliptical_gradient, [5., 5.], Momentum(.01, .9))
        self.assertLess(elliptical(momentum[-1]), elliptical(gd[-1]))
        self.assertTrue(np.all(gd[:, 1] > 0))
        zigzag = optimize(elliptical_gradient, [5., 5.], VanillaGD(.09))
        self.assertTrue(np.all(zigzag[:-1, 1] * zigzag[1:, 1] < 0))


class InformationTheoryTests(unittest.TestCase):
    """확률 0의 극한 규칙과 CE=H+KL 관계."""

    def test_entropy_identity_and_zero_support(self):
        """0log0=0과 불가능 사건의 무한 손실을 구분한다."""
        p, q = [.5, .5], [.8, .2]
        self.assertAlmostEqual(cross_entropy(p, q), entropy(p) + kl_divergence(p, q))
        self.assertAlmostEqual(entropy(p), np.log(2))
        self.assertEqual(entropy([1., 0.]), 0.)
        self.assertEqual(kl_divergence(p, p), 0.)
        self.assertTrue(np.isinf(cross_entropy([1., 0.], [0., 1.])))

    def test_near_equal_distributions(self):
        """상쇄로 음수였던 근접 분포와 0확률의 KL 규칙을 회귀 검증한다."""
        p = [0.01562034243984966, 0.2415078638869101, 0.3839486673421817,
             0.08579992227088257, 0.27312320406017593]
        q = [0.015620342354890281, 0.2415078639387804, 0.3839486672701328,
             0.08579992236405493, 0.2731232040721415]
        self.assertGreaterEqual(kl_divergence(p, q), 0.)
        self.assertLess(kl_divergence(p, q), 1e-12)
        self.assertAlmostEqual(kl_divergence([1., 0.], [.5, .5]), np.log(2))
        self.assertEqual(kl_divergence([1., 0.], [1., 0.]), 0.)
        self.assertTrue(np.isinf(kl_divergence([1., 0.], [0., 1.])))

    def test_invalid_distributions(self):
        """합·shape·음수·비유한값이 잘못된 확률분포를 거부한다."""
        for p in [[.2, .2], [-.1, 1.1], [np.nan, 1.], []]:
            with self.subTest(p=p), self.assertRaises(ValueError):
                entropy(p)
        for function in [cross_entropy, kl_divergence]:
            with self.assertRaises(ValueError):
                function([.5, .5], [1.])
            with self.assertRaises(ValueError):
                function([.5, .5], [.2, .2])


class ExperimentTests(unittest.TestCase):
    """실제 CLI와 산출물 연결, -O에서도 살아 있는 검증의 통합 테스트."""

    def test_cli_smoke_optimized_mode(self):
        """임시 경로로 전체 실험을 실행해 PNG 11개와 필수 지표를 확인한다."""
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run(
                [sys.executable, "-O", "-m", "src", "--output", directory],
                cwd=root, env={**os.environ, "MPLBACKEND": "Agg"},
                capture_output=True, text=True, timeout=120)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn("numerical checks passed", process.stdout)
            output = Path(directory)
            results = json.loads((output / "results.json").read_text())
            self.assertEqual(len(results["generated_figures"]), 11)
            for filename in results["generated_figures"]:
                self.assertTrue((output / filename).is_file(), filename)
                self.assertEqual((output / filename).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            for key in ["power_iteration", "backprop", "gd_required", "softmax", "elliptical_zigzag"]:
                self.assertIn(key, results)
            self.assertEqual(results["elliptical_zigzag"]["gd_y_sign_changes"], 100)
            self.assertAlmostEqual(results["area_checks"]["scaling_area3"]["area_ratio"], 3.)
            for k in [10, 50, 100]:
                self.assertTrue((output / "assets" / f"svd_k{k}.npz").is_file())
            self.assertTrue((output / "SUMMARY.md").is_file())

    def test_check_failure_survives_optimization(self):
        """-O 실행에서도 실패 조건이 정상 종료나 성공 출력으로 바뀌지 않는다."""
        process = subprocess.run(
            [sys.executable, "-O", "-c", "from src.experiments import check; check(False, 'forced failure')"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=30)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("Numerical check failed: forced failure", process.stderr)


if __name__ == "__main__":
    unittest.main()
