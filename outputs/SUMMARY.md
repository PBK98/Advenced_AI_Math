# 실험 결과

`python -m src`로 생성한 결과입니다.

- Power Iteration: λ=4.6180339887, 상대오차=0.00e+00
- 중심차분: 6.0000000000, 절대오차=3.93e-11
- 역전파 중심차분 최대오차: 3.70e-12
- GD(lr=0.1,100회) 최종 반경: 1.440e-09
- Softmax 확률합 오차: 1.11e-16

- 추가 면적 실험 S(2,1.5): det=3, 면적비=3 (세부 오차는 JSON 참고).

수치 세부사항과 설정은 [results.json](results.json)을 참고하세요.

## 같은 학습률 0.01, 초기점 (5,5), 100회 비교

| 함수 | 방법 | 최종 손실 | 최종 반경 |
|---|---|---|---|
| circular | Vanilla GD lr=0.01 | 0.879397 | 0.937762 |
| circular | Momentum lr=0.01 beta=0.9 | 0.000893847 | 0.0298973 |
| elliptical | Vanilla GD lr=0.01 | 0.439699 | 0.663098 |
| elliptical | Momentum lr=0.01 beta=0.9 | 0.00247956 | 0.0254988 |

lr=0.01에서 GD는 지그재그 없이 단조 수렴합니다. 별도 lr=0.09 타원형 실험에서는 GD의 y부호가 매회 바뀝니다.
이 추가 설정에서 Momentum이 진동을 줄이거나 더 빠르다는 보장은 없습니다. 실제 경로와 최종 손실은 그림 및 JSON을 참고하세요.
Momentum의 우위는 설정에 따라 달라집니다. Adam은 별도 lr=0.1이며, Newton은 정확한 Hessian을 쓰는 이차함수에서의 비교입니다.

![linear_transformations](linear_transformations.png)

![svd_compression](svd_compression.png)

![gradient](gradient.png)

![gd_convergence](gd_convergence.png)

![learning_rates](learning_rates.png)

![gd_divergence](gd_divergence.png)

![optimizer_circular](optimizer_circular.png)

![optimizer_elliptical](optimizer_elliptical.png)

![optimizer_elliptical_zigzag](optimizer_elliptical_zigzag.png)

![bonus_optimizers](bonus_optimizers.png)

![probability_distributions](probability_distributions.png)
