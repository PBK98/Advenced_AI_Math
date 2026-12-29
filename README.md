# NumPy로 직접 풀어보는 AI 수학

「미션 - AI 심화 학습」의 선형대수, 미적분, 역전파, 최적화, 확률·통계를 직접 구현한 학습 프로젝트입니다. 수학 계산에는 **NumPy**, 시각화에는 **Matplotlib**을 사용합니다. 자동 미분·딥러닝 프레임워크·scikit-learn은 사용하지 않습니다.

수학을 처음 복습한다면 [개념별 학습 목차](doc/README.md)부터 읽고, 아래 실행 결과와 코드를 함께 살펴보세요.

## 교육장 iMac에서 실행 (sudo 불필요)

프로젝트를 내려받은 뒤 아래 명령을 실행합니다. 최초 설치용 `python3`(venv·pip 지원)와 인터넷 연결이 필요합니다.

```bash
bash scripts/setup_imac.sh
```

설치 순서는 **설치용 venv 진입 → uv 설치 → Python 3.14.7 설치 → 실행용 .venv 진입·의존성 설치 → 전체 실험 실행**입니다.

- `.tools/uv-venv/`: 기존 python3로 만든 설치용 venv입니다. 검증한 uv 0.14.0을 이 환경 안에 pip로 설치합니다.
- `.tools/python/`: uv로 내려받은 프로젝트용 Python입니다. 시스템 Python·전역 PATH·셸 설정은 변경하지 않습니다.
- `.venv/`: 프로젝트용 Python으로 만든 실행 환경입니다. `requirements-dev.txt`를 설치하며, 이 파일은 기본 `requirements.txt`도 포함합니다. 노트북 의존성까지 준비됩니다.

설치용 환경과 실행용 환경을 나누어 uv가 실행 중인 Python을 교체하는 문제를 피합니다. 기존 `.venv`가 같은 버전의 프로젝트 전용 Python을 기반으로 하면 재사용하고, 기반 Python·버전·경로가 다르거나 실행할 수 없으면 `.venv-backup.*`에 보관한 뒤 만듭니다. `.tools/`와 `.venv/`는 각 iMac에서 생성되므로 다른 컴퓨터에서 복사하지 마세요. Apple Silicon과 Intel에서 다운로드 대상은 uv가 선택합니다. 교육장 iMac의 실제 하드웨어·네트워크 환경에서는 별도 확인이 필요합니다.

```bash
# 설치만 하고 종료
bash scripts/setup_imac.sh --setup-only

# 결과 저장 경로를 지정해 실행
bash scripts/setup_imac.sh -- --output outputs/imac

# 설치 후 수동 실행
source .venv/bin/activate
python -m src
```

스크립트는 `source` 대신 `bash`로 실행합니다. 자식 셸에서 활성화하므로 종료 후 현재 터미널까지 활성화되지는 않습니다. 다음에 실행할 때도 같은 스크립트를 사용할 수 있으며, 설치된 Python과 호환 venv를 재사용하고 의존성을 확인합니다. 프로젝트 폴더 전체를 옮기면 실행용 venv의 경로가 달라질 수 있으므로 환경을 새로 만드는 편이 좋습니다.

[설치 검증과 Claude 리뷰 판정](doc/imac_setup_review.md)을 확인할 수 있습니다.

uv의 [pip 설치 방법](https://docs.astral.sh/uv/getting-started/installation/)과 [Python 설치 경로 설정](https://docs.astral.sh/uv/reference/environment/#uv_python_install_dir)은 공식 문서를 따릅니다.

## 빠른 실행

Python **3.12 이상**이 필요합니다. Python 3.14.7에서 실행을 검증했습니다. 과제의 최소 조건은 3.8이지만, 이 프로젝트에서 고정한 NumPy 2.6.0은 Python 3.12 이상을 요구합니다.

프로젝트 루트에서 실행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src
```

Windows CMD에서는 활성화 명령을 `.venv\Scripts\activate.bat`으로 바꾸세요. 설치 시 `python3` 명령이 없다면 `python`을 사용합니다.

실행하면 `outputs/`에 그래프 11개, 수치 결과 `results.json`, 결과 모음 `SUMMARY.md`, 예제 이미지와 SVD 성분 파일을 생성합니다. 데이터 다운로드나 API 키는 필요하지 않습니다. 난수 seed는 42입니다.

```bash
# 다른 폴더에 결과 저장
python -m src --output outputs/my_run

# 자동 테스트 (표준 라이브러리 unittest)
python -m unittest discover -s tests -v
```

모듈의 상태를 변경하는 Momentum/Adam은 한 경로에 대해 사용합니다. `optimize()`는 독립 실험마다 상태를 reset합니다. 모든 함수와 클래스에는 Docstring이 있습니다.

## 노트북 읽기와 실행

두 노트북은 실행 결과를 포함하므로 바로 열어서 읽을 수 있습니다. VS Code의 Python·Jupyter 확장을 사용할 경우 커널로 이 프로젝트의 `.venv`를 선택하세요.

- [역전파 수식·손계산·shape 검증](notebooks/backprop_derivation.ipynb)
- [확률분포·MLE·손실 함수 유도](notebooks/probability_loss.ipynb)

노트북을 다시 실행하려면:

```bash
python -m pip install -r requirements-dev.txt
python scripts/execute_notebooks.py
```

스크립트는 현재 Python 인터프리터의 실제 Jupyter 커널에서 각 셀을 실행한 뒤 출력을 노트북에 저장합니다. 수식 계산은 NumPy로 수행하며 nbformat·nbclient·ipykernel은 노트북 입출력과 실행에만 사용합니다. 로컬 커널 통신이 차단된 샌드박스에서는 해당 실행 권한이 필요합니다. 노트북은 그래프를 셀 출력에 표시하며 CLI의 PNG 파일을 덮어쓰지 않습니다.

## 프로젝트 구조

```text
src/
  linear_algebra.py       회전·스케일링·전단, 행렬식, Power Iteration, SVD
  calculus.py             중심차분, Gradient, 원형·타원형 함수
  neural_network.py       2→2→1 순전파와 수동 역전파, 기울기 검사
  optimizer.py            VanillaGD, Momentum, Adam, Newton, 경로 시각화
  probability.py          정규 PDF, 베르누이 PMF, Softmax, MSE, BCE, CE
  information_theory.py   엔트로피, 교차 엔트로피, KL 발산
  experiments.py          전체 실험과 정량 검증
  __main__.py             python -m src 진입점
notebooks/                수식 유도와 실행 결과가 담긴 노트북 2개
scripts/                  iMac 설치·실행, 노트북 실행, Claude 리뷰
tests/                   독립 수치·기하·수렴 검증
outputs/                  PNG, 지표 JSON, 결과 요약, 예제 데이터
doc/                     기초부터 읽는 개념 문서
```

`src`는 프로젝트 내부 패키지 이름입니다. 직접 `python src/experiments.py`를 실행하기보다 루트에서 `python -m src`를 사용하세요.

## 과제 요구사항과 구현 위치

| 요구사항 | 구현·검증 위치 | 결과 |
|---|---|---|
| 단위 원 회전·스케일링·전단, 면적비 오차 1% 이하 | `src/linear_algebra.py` | `linear_transformations.png`, `results.json` (det=3 추가 실험 포함) |
| Power Iteration 직접 구현, eig 대비 오차 5% 이하 | 같은 모듈, 검증은 `src/experiments.py`와 테스트 | 지배 고유값·잔차·반복 수 |
| SVD k=10/50/100 비교 | `compress_image`, `restore_image` | `svd_compression.png`, `assets/svd_k*.npz` |
| 중심차분 x²의 x=3 미분, 오차 1e-4 이하 | `src/calculus.py` | 미분값과 오차 |
| 등고선과 Gradient 수직성 | 같은 모듈 | `gradient.png` |
| 고정 신경망 순전파·역전파·shape·4자리 비교 | 역전파 노트북, `src/neural_network.py` | 셀 출력과 중심차분 검증 |
| GD lr=0.1, 100회, 반경 0.1 이내 | `src/optimizer.py` | `gd_convergence.png` |
| 학습률별 수렴·발산 | `src/experiments.py` | `learning_rates.png`, `gd_divergence.png` |
| Momentum β=0.9와 GD 경로 비교 | 같은 모듈 | `optimizer_circular.png`, `optimizer_elliptical.png`, `optimizer_elliptical_zigzag.png` |
| 정규 PDF 2종, 베르누이 PMF 2종 | 확률 노트북, `src/probability.py` | `probability_distributions.png` |
| Softmax 합 오차 1e-6 이하 | 같은 모듈 | 노트북 출력과 JSON |
| MSE-MLE, BCE/CE-MLE 유도 | 확률 노트북 | 가정·수식·수치 검증 |
| 보너스 Adam·Newton·정보 이론 | 해당 모듈과 확률 노트북 | `bonus_optimizers.png`, JSON |

`np.linalg.eig`는 Power Iteration의 결과를 비교하는 검증 블록과 테스트에서만 사용합니다. SVD는 과제에서 허용한 `np.linalg.svd`로 계산합니다.

## 주요 결과

[전체 그래프와 결과 보기](outputs/SUMMARY.md) · [수치 원본](outputs/results.json)

- `A=[[4,1],[1,3]]`의 지배 고유값: 약 **4.6180339887**, eig 대비 상대오차 5% 이내.
- `f(x)=x²`, x=3 중심차분: 약 **6.0000000000**, 절대오차 1e-4 이내.
- 고정 신경망 예측: 약 **0.6472915700**, BCE: 약 **0.4349584369**. 가중치·편향을 모두 중심차분으로 검사합니다.
- GD lr=0.1, 초기점 (5,5), 100회 후 반경: 약 **1.44×10⁻⁹**.
- SVD는 k가 커질수록 복원 MSE가 감소합니다. 저장할 성분 수는 k=10에서 원본의 약 15.7%, k=100에서는 약 156.9%입니다. **큰 k는 복원 품질을 높여도 저장량을 줄이지 못할 수 있습니다.**

![행렬 변환 비교](outputs/linear_transformations.png)

## 과제 원문의 충돌 조건과 적용 기준

1. **학습률:** `f=x²+y²`의 GD는 좌표별로 `(1-2lr)`를 곱합니다. 원점이 아닌 초기점에서 `0<lr<1`이면 수렴, lr=0.5면 한 번에 원점, lr=1이면 진동, lr>1이면 발산합니다. 따라서 “lr=0.5 이상 발산”을 그대로 재현하지 않고 0.1/0.5/0.75/1.0/1.1을 비교합니다. 발산 경로는 lr=1.1로 별도 표시합니다.
2. **이미지 크기:** 64×64 이하 조건과 k=100은 양립하지 않습니다. 독립적인 k=10/50/100 비교를 위해 **128×128 합성 흑백 이미지**를 생성합니다. 직접 촬영·공개 이미지 대신 재현 가능한 NumPy 생성 데이터를 택했습니다. 원본과 성분 파일은 `outputs/assets/`에 저장됩니다. 실제 촬영 이미지가 별도 제출 요건이라면 교체가 필요합니다. k>min(shape)는 오류를 발생시킵니다.
3. **정답과 체크포인트:** 원문 3쪽의 y_true는 비어 있으므로 7쪽의 y=1을 사용합니다. 올바른 반올림값은 z2=0.6072, dL/dz1의 두 번째 성분=-0.0517입니다. z2=0.6071은 a1을 먼저 반올림해서 사용하면 재현되는 차이입니다. 반면 dL/dz1의 -0.0513은 단순 반올림만으로 재현되지 않습니다. 중간 반올림 없이 계산한 값을 검증 기준으로 합니다.
4. **정규분포:** `N(μ,σ²)`로 표기하여 N(2,0.5)의 분산을 0.5로 사용합니다.
5. **Momentum 비교:** `v=βv+g; θ=θ-lr*v` 정의를 사용합니다. 필수 GD 실험은 lr=0.1이고, 두 방법의 비교 실험은 공통 lr=0.01, β=0.9, 초기점 (5,5), 100회입니다. 타원형 함수의 이 설정에서 Momentum의 최종 손실이 더 작지만, lr=0.01에서는 GD에 지그재그가 나타나지 않습니다. 별도 lr=0.09 실험(`optimizer_elliptical_zigzag.png`)에서 y배율 -0.8에 따른 지그재그를 비교합니다. 이 추가 설정에서 Momentum이 더 빠르거나 진동이 적다는 보장은 없습니다. 원문의 lr=0.05에서는 GD의 y좌표가 한 번에 0이 되므로 지속적 지그재그를 기대할 수 없습니다. Momentum이 항상 빠르다는 주장은 하지 않습니다.
6. **보너스 비교:** Adam은 lr=0.1, GD/Momentum은 lr=0.01을 사용하므로 모든 방법의 동일 학습률 비교는 아닙니다. Newton은 양의 정부호 Hessian을 가진 이차함수에 정확한 Hessian을 적용합니다. 이 경우 한 스텝 수렴하지만 일반 함수에서의 보장은 아닙니다.

이 선택들은 원문의 모순을 수학적으로 설명한 구현 기준입니다. 제출 전에 이미지 크기·출처 및 발산 요구의 해석을 담당자에게 확인하는 것이 좋습니다.

## 수학적 가정과 API 범위

- Power Iteration은 **실수 대칭행렬**을 지원하며, 절댓값이 유일하게 가장 큰 고유값과 그 방향 성분이 있는 초기벡터가 필요합니다. 잔차 수렴만으로 지배성까지 증명하지는 않습니다. 고유벡터의 부호는 반대여도 같은 해입니다.
- SVD 저장량은 U·특이값·Vt의 숫자 개수 기준입니다. PNG 파일 크기와 같은 뜻이 아닙니다. `.npz`에 성분들을 저장하고 `restore_image`로 복원할 수 있습니다.
- MSE-MLE 동치는 독립적이고 동일한 고정 분산의 정규 오차 가정에 대한 매개변수 최적점의 동치입니다. 두 손실의 수치가 같다는 뜻은 아닙니다.
- 신경망 API는 단일 샘플 2→2→1 구조입니다. 일반 배치·임의 층 신경망 API가 아닙니다. 안정적인 logit BCE로 계산하고, dL/dp는 설명용 체크포인트입니다.
- 정보 이론은 자연로그(nat)를 사용하며 0log0=0, 정답 양수·예측 0인 경우 손실 무한대를 처리합니다.

## 검증과 리뷰

29개 테스트에서 기하학적 기준값, SVD 오차 항등식, 모든 신경망 매개변수의 중심차분, NLL 연결, 학습률 경계, 옵티마이저 손계산을 확인합니다. 두 노트북도 실제 커널로 실행해 검증합니다. 추가 테스트는 최적화 모드 CLI 실행·그림 생성·JSON 저장·면적비 3·정보 이론의 잘못된 입력과 근접 분포를 확인합니다. 허용오차 검증은 `assert`가 아닌 명시적 예외로 처리해 `python -O -m src`에서도 유지합니다.

프로젝트의 `AGENTS.md`에 따라 코드 변경 작업당 `bash scripts/claude_review.sh`를 정확히 한 번 실행합니다. 이 명령은 인증된 Claude CLI와 네트워크가 필요하고, 리뷰 본문은 Git에서 제외된 `.review/`에 저장합니다. 수학 실험 실행에는 Claude가 필요하지 않습니다.

Claude 리뷰의 9개 개선 지적을 검증해 반영했습니다. [항목별 판정과 검증 결과](doc/implementation_review.md)를 참고하세요.

라이선스는 [LICENSE.txt](LICENSE.txt)를 따릅니다.
