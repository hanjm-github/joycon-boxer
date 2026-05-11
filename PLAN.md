# 복싱 AI 봇 기획서

나는 닌텐도 조이콘과 파이썬을 이용해서 복싱 동작을 기록하고 그것을 인공지능으로 학습한 후 복싱 동작을 구분하는 프로그램을 제작하고 싶어.

## 0. 최종 목표를 작게 정의하기

**1차 목표**

동작 5개만 구분:

`대기/가드`, `왼손 잽`, `오른손 스트레이트`, `훅`, `어퍼컷`

입력:

양손에 조이콘 2개, 또는 처음에는 한 손 조이콘 1개

출력:

실시간으로 화면에 `jab`, `cross`, `hook`, `uppercut`, `idle` 표시

조이콘은 Python에서 Bluetooth/HID 방식으로 접근하는 라이브러리를 쓰는 편이 현실적입니다. `joycon-python`은 Bluetooth/HID 연결에 `cython-hidapi`가 필요하고, 조이콘을 못 찾는 경우 `hid`를 대안으로 쓸 수 있다고 안내합니다. Linux에서는 udev 규칙이 필요할 수 있습니다. ([GitHub][1])

---

## 1. 전체 시스템 구조

프로그램은 5개 모듈로 나누면 관리하기 쉽습니다.

```text
Joy-Con 센서
   ↓
1. sensor_reader.py
   - 조이콘 연결
   - 가속도, 자이로, 버튼, 시간 기록

   ↓
2. data_collector.py
   - 동작 라벨 입력
   - CSV로 저장
   - 세션별 데이터 관리

   ↓
3. preprocess.py
   - 노이즈 제거
   - 정규화
   - 0.8~1.2초 단위 window 생성
   - 특징 추출

   ↓
4. train_model.py
   - RandomForest / SVM / 1D CNN 학습
   - 정확도, confusion matrix 확인
   - 모델 저장

   ↓
5. realtime_classifier.py
   - 실시간 센서 읽기
   - sliding window로 예측
   - 화면에 동작 표시
```

추천 폴더 구조는 이렇습니다.

```text
boxing-joycon-ai/
├─ data/
│  ├─ raw/
│  ├─ processed/
│  └─ labels.csv
├─ models/
│  ├─ baseline_randomforest.pkl
│  └─ cnn_model.keras
├─ src/
│  ├─ sensor_reader.py
│  ├─ data_collector.py
│  ├─ preprocess.py
│  ├─ train_baseline.py
│  ├─ train_cnn.py
│  └─ realtime_classifier.py
├─ notebooks/
│  └─ data_analysis.ipynb
└─ requirements.txt
```

---

## 2. 개발 환경 준비

처음에는 Python 3.10 또는 3.11 정도로 가상환경을 만들고 시작하는 걸 추천합니다.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

설치 후보:

```bash
pip install numpy pandas scipy scikit-learn matplotlib joblib
pip install joycon-python hidapi
```

`hidapi`는 Python에서 HID 장치와 통신하기 위한 Cython 인터페이스이고, PyPI 설명상 Linux, Windows, macOS에서 동작한다고 안내되어 있습니다. ([PyPI][2])
다만 `joycon-python`은 PyPI 기준 마지막 릴리스가 2020년이라 최신 Python/OS에서 문제가 생길 수 있습니다. 그래서 처음에는 쉽게 시도하되, 안 되면 `hidapi` 기반으로 직접 읽거나 다른 Joy-Con HID 예제를 참고하는 대안 플랜을 두는 게 좋습니다. ([PyPI][3])

---

## 3. 조이콘 센서 연결 계획

### 3-1. 먼저 할 일

1. 조이콘을 Nintendo Switch에서 분리하거나 연결 해제합니다.
2. PC의 Bluetooth 설정에서 조이콘을 페어링합니다.
3. Python에서 조이콘 ID를 찾습니다.
4. 가속도, 자이로, 버튼 입력이 잘 들어오는지 확인합니다.

`joycon-python` 문서에는 `GyroTrackingJoyCon` 클래스로 조이콘의 회전 관련 상태를 추적하는 예시가 있습니다. 이 프로젝트에서는 회전값뿐 아니라 가능하면 원시 가속도·자이로 값을 함께 저장하는 쪽이 더 좋습니다. ([GitHub][1])

### 3-2. 기록할 센서값

한 손 기준으로 다음 값을 저장하세요.

```text
timestamp
hand
acc_x
acc_y
acc_z
gyro_x
gyro_y
gyro_z
button_state
label
session_id
```

양손 조이콘을 쓰면 다음처럼 됩니다.

```text
timestamp
L_acc_x, L_acc_y, L_acc_z
L_gyro_x, L_gyro_y, L_gyro_z
R_acc_x, R_acc_y, R_acc_z
R_gyro_x, R_gyro_y, R_gyro_z
label
session_id
```

중요한 점은 **샘플링 간격을 믿지 말고 timestamp를 반드시 저장하는 것**입니다. Bluetooth는 순간적으로 지연될 수 있으므로 나중에 보간하거나 일정한 간격으로 다시 샘플링하려면 timestamp가 필요합니다.

---

## 4. 데이터 수집 설계

AI 성능은 모델보다 데이터 품질에 더 크게 좌우됩니다. 이 프로젝트의 핵심은 “좋은 동작 데이터셋”을 만드는 것입니다.

### 4-1. 라벨 종류

처음에는 너무 많이 하지 말고 이렇게 시작하세요.

```text
idle
jab_left
cross_right
hook_left
hook_right
uppercut_left
uppercut_right
```

더 단순하게 시작하려면:

```text
idle
jab
cross
hook
uppercut
```

처음 모델이 잘 되면 나중에 `block`, `slip_left`, `slip_right`, `combo_1_2` 같은 동작을 추가하면 됩니다.

### 4-2. 데이터 수집 방식

가장 쉬운 방식은 **버튼 기반 녹화**입니다.

예시:

```text
1. 화면에 "jab_left 준비" 표시
2. 3초 카운트다운
3. beep 소리
4. 사용자가 동작 1회 수행
5. 1.5초 동안 센서값 저장
6. 자동으로 다음 샘플로 이동
```

또는 조이콘 버튼으로:

```text
A 버튼: 녹화 시작
B 버튼: 녹화 종료
X/Y 버튼: 라벨 변경
```

### 4-3. 샘플 개수 목표

처음 테스트:

```text
동작당 30~50개
```

제대로 학습:

```text
동작당 100~200개 이상
```

좋은 데이터셋:

```text
동작당 300개 이상
여러 날에 걸쳐 수집
속도 느림/보통/빠름 포함
방향과 자세 약간씩 다르게 포함
```

중요한 점은 **한 번에 같은 자세로 100개 찍는 것보다, 여러 날에 나눠 조금씩 다르게 찍는 게 더 좋다**는 것입니다. 그래야 모델이 “그날의 특정 움직임”이 아니라 “동작의 공통 패턴”을 배웁니다.

안전하게 하려면 넓은 공간에서 손목 스트랩을 착용하고, 주변 사람이나 물건이 없는 상태에서 섀도복싱처럼 기록하세요. 통증이 있거나 어지러우면 중단하는 게 좋습니다.

---

## 5. 전처리 계획

조이콘에서 들어온 원시값을 바로 AI에 넣기보다는 정리해야 합니다.

### 5-1. 필터링

센서값에는 작은 흔들림과 Bluetooth 지연이 섞입니다.

추천 전처리:

```text
1. timestamp 기준으로 정렬
2. 결측값 제거 또는 보간
3. 일정한 주기로 resampling
4. 이동평균 또는 low-pass filter 적용
5. 각 세션 시작 시 idle 기준값으로 보정
```

### 5-2. 정규화

사람마다 힘, 속도, 조이콘 잡는 방향이 다릅니다. 그래서 정규화가 필요합니다.

예시:

```text
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z 각각에 대해
평균 0, 표준편차 1로 standardization
```

scikit-learn 문서에서도 많은 머신러닝 알고리즘은 입력 특징이 표준 정규분포에 가까운 형태일 때 도움이 된다고 설명합니다. ([Scikit-learn][4])

### 5-3. Window 자르기

복싱 동작은 순간적인 시계열 데이터입니다. 따라서 한 줄씩 분류하지 말고, 일정 시간 구간을 하나의 샘플로 만들어야 합니다.

추천:

```text
window 길이: 0.8초 ~ 1.2초
overlap: 50%
```

예를 들어 1초 동안 센서값을 모아서 그 1초 구간이 `jab`인지 `hook`인지 예측합니다.

### 5-4. 추가 특징 만들기

원시값 6개만 써도 되지만, 초반에는 아래 특징을 추가하면 성능이 좋아질 수 있습니다.

```text
acc_magnitude = sqrt(acc_x^2 + acc_y^2 + acc_z^2)
gyro_magnitude = sqrt(gyro_x^2 + gyro_y^2 + gyro_z^2)

각 축의:
- 평균
- 표준편차
- 최댓값
- 최솟값
- 최대-최소 차이
- 에너지
- peak 개수
```

처음에는 이런 특징을 뽑아서 RandomForest에 넣는 방식이 가장 쉽습니다.

---

## 6. 모델 학습 계획

모델은 2단계로 가는 걸 추천합니다.

## 6-1. 1단계: RandomForest baseline

처음에는 딥러닝보다 RandomForest가 좋습니다.

이유:

```text
데이터가 적어도 비교적 잘 작동함
학습이 빠름
결과 해석이 쉬움
실시간 실행이 가벼움
```

scikit-learn의 RandomForestClassifier는 여러 결정트리를 학습하고 평균화해서 예측 정확도를 높이고 과적합을 줄이는 방식의 분류기입니다. ([Scikit-learn][5])

입력 형태:

```text
한 window에서 뽑은 특징 벡터
```

예시:

```text
[
  acc_x_mean,
  acc_x_std,
  acc_x_max,
  acc_y_mean,
  ...
  gyro_mag_max,
  gyro_mag_std
]
```

출력:

```text
idle / jab / cross / hook / uppercut
```

저장:

```python
joblib.dump(model, "models/baseline_randomforest.pkl")
```

## 6-2. 2단계: 1D CNN 또는 LSTM

데이터가 충분히 쌓이면 원시 시계열을 직접 넣는 모델로 넘어갑니다.

입력 형태:

```text
(samples, timesteps, channels)
```

예시:

```text
(1000, 60, 12)
```

의미:

```text
1000개 동작 샘플
각 샘플은 60개 시점
각 시점은 양손 acc/gyro 12채널
```

Keras에는 raw CSV 시계열 데이터를 이용해 timeseries classifier를 학습하는 예제가 있고, ConvNet을 사용한 시계열 분류 흐름을 보여줍니다. ([Keras][6])
또한 `tslearn`은 시계열 데이터용 전처리, 특징 추출, 분류·클러스터링 도구를 제공하는 Python 라이브러리입니다. ([JMLR][7]) `tslearn`은 시계열 데이터를 보통 `(시계열 개수, 길이, 차원)` 형태의 3D numpy 배열로 다룹니다. ([GitHub][8])

추천 순서:

```text
1. RandomForest
2. 1D CNN
3. LSTM 또는 GRU
4. Transformer 계열은 마지막에 실험
```

이 프로젝트에서는 **1D CNN이 LSTM보다 먼저**입니다. 이유는 복싱 동작처럼 짧고 강한 패턴을 잡는 데 CNN이 빠르고 구현도 상대적으로 쉽기 때문입니다.

---

## 7. 평가 방법

단순히 accuracy만 보면 안 됩니다. 특히 `idle` 데이터가 많으면 모델이 대부분 `idle`이라고만 해도 정확도가 높아 보일 수 있습니다.

확인할 지표:

```text
accuracy
precision
recall
F1-score
confusion matrix
실시간 반응 속도
오탐지 횟수
```

특히 confusion matrix를 보면 어떤 동작끼리 헷갈리는지 알 수 있습니다.

예상되는 헷갈림:

```text
jab ↔ cross
hook_left ↔ hook_right
uppercut ↔ hook
빠른 idle 움직임 ↔ 실제 punch
```

데이터를 나눌 때는 주의해야 합니다.

나쁜 방법:

```text
한 녹화 파일에서 window를 랜덤으로 섞어 train/test split
```

좋은 방법:

```text
session 단위로 train/test 분리
예: 월요일 데이터는 train, 화요일 데이터는 test
```

이렇게 해야 모델이 진짜 새로운 상황에서도 동작하는지 알 수 있습니다.

---

## 8. 실시간 분류 계획

실시간 프로그램은 이렇게 동작하면 됩니다.

```text
1. 조이콘 센서값 계속 읽기
2. 최근 1초 데이터를 buffer에 저장
3. 0.1초 또는 0.2초마다 window 생성
4. 학습 때와 같은 전처리 적용
5. 모델로 predict_proba 실행
6. 확률이 threshold보다 높으면 동작 출력
7. 최근 예측 3~5개를 majority vote로 안정화
```

예시 규칙:

```text
예측 확률 0.75 이상일 때만 동작 인정
같은 동작은 0.4초 안에 중복 카운트하지 않기
idle은 확률이 높아도 점수 카운트하지 않기
```

실시간 출력 예시:

```text
현재 동작: jab_left
확률: 0.86
카운트:
jab_left: 12
cross_right: 9
hook_left: 4
uppercut_right: 3
```

UI는 처음에는 콘솔로 충분합니다.

그다음 단계:

```text
Tkinter: 간단한 창
Pygame: 게임처럼 표현
Streamlit: 웹 대시보드
```

---

## 9. 개발 일정 예시

## 1주차: 센서 연결

목표:

```text
조이콘 1개 연결
가속도/자이로 값 출력
CSV 저장
```

완료 기준:

```text
1분 동안 센서값을 끊기지 않고 저장할 수 있음
timestamp가 정상적으로 기록됨
```

## 2주차: 데이터 수집기 제작

목표:

```text
라벨 선택
카운트다운
동작 1회 기록
CSV 자동 저장
```

완료 기준:

```text
idle, jab, cross, hook, uppercut 각각 30개 이상 수집
```

## 3주차: 전처리와 시각화

목표:

```text
센서 그래프 그리기
window 생성
특징 추출
```

완료 기준:

```text
jab과 hook의 그래프 패턴 차이를 눈으로 확인 가능
각 동작 샘플이 동일한 길이로 변환됨
```

## 4주차: baseline 모델 학습

목표:

```text
RandomForest 학습
confusion matrix 확인
틀린 데이터 분석
```

완료 기준:

```text
테스트 세션에서 70~80% 이상 분류
어떤 동작을 헷갈리는지 파악
```

## 5주차: 실시간 분류

목표:

```text
realtime_classifier.py 제작
sliding window 예측
동작 이름 화면 출력
```

완료 기준:

```text
실시간으로 jab/hook/uppercut이 어느 정도 구분됨
오탐지가 너무 많지 않음
```

## 6주차 이후: 성능 개선

목표:

```text
양손 조이콘 사용
1D CNN 모델 실험
여러 날 데이터 추가
UI 개선
점수/카운트 기능 추가
```

---

## 10. 중요한 문제와 해결책

| 문제                     | 원인                     | 해결책                                    |
| ---------------------- | ---------------------- | -------------------------------------- |
| 조이콘 연결이 자주 끊김          | Bluetooth 불안정          | 가까운 거리에서 테스트, 배터리 확인, OS Bluetooth 재연결 |
| 같은 동작인데 데이터가 다름        | 조이콘 잡는 방향이 매번 다름       | 시작할 때 calibration 자세 2초 기록             |
| jab와 cross가 헷갈림        | 양손 정보 부족               | 왼손/오른손 조이콘을 따로 기록                      |
| idle인데 punch로 인식       | 작은 손 움직임도 peak로 잡힘     | threshold, majority vote, idle 데이터 추가  |
| 학습 정확도는 높은데 실시간 성능이 낮음 | train/test 데이터가 너무 비슷함 | 날짜/세션 단위로 test 분리                      |
| 특정 사람에게만 잘 됨           | 데이터가 한 사람에게 치우침        | 다른 사람 데이터 추가 또는 개인별 모델 사용              |

---

## 11. 처음 만들 버전의 구체적인 목표

가장 현실적인 첫 버전은 이겁니다.

```text
입력:
오른손 조이콘 1개

분류:
idle
jab_or_straight
hook
uppercut

데이터:
각 클래스 50개씩, 총 200개

모델:
RandomForestClassifier

출력:
콘솔에 동작 이름 표시
```

그다음 버전:

```text
입력:
왼손 + 오른손 조이콘 2개

분류:
idle
jab_left
cross_right
hook_left
hook_right
uppercut_left
uppercut_right

모델:
RandomForest → 1D CNN

출력:
간단한 GUI + 동작 카운트
```

---

## 12. 추천 결론

가장 좋은 개발 순서는 다음입니다.

```text
1. 조이콘 1개 센서값 읽기
2. CSV 저장
3. idle/jab/hook/uppercut 데이터 수집
4. window + 특징 추출
5. RandomForest로 첫 모델 만들기
6. 실시간 예측 붙이기
7. 양손 조이콘으로 확장
8. 1D CNN으로 성능 개선
```

처음부터 딥러닝으로 시작하지 말고, **RandomForest baseline을 먼저 만든 뒤 데이터 수집 방식이 맞는지 확인하는 것**이 가장 중요합니다. 이 프로젝트는 AI 모델보다도 **라벨링, window 자르기, 실시간 안정화**가 성공의 핵심입니다.

[1]: https://github.com/tocoteron/joycon-python "GitHub - tocoteron/joycon-python: driver for Joy-Con (Nintendo Switch) · GitHub"
[2]: https://pypi.org/project/hidapi/ "hidapi · PyPI"
[3]: https://pypi.org/project/joycon-python/ "joycon-python · PyPI"
[4]: https://scikit-learn.org/stable/modules/preprocessing.html "7.3. Preprocessing data — scikit-learn 1.8.0 documentation"
[5]: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html "RandomForestClassifier — scikit-learn 1.8.0 documentation"
[6]: https://keras.io/examples/timeseries/timeseries_classification_from_scratch/ "Timeseries classification from scratch"
[7]: https://jmlr.org/papers/v21/20-091.html "Tslearn, A Machine Learning Toolkit for Time Series Data"
[8]: https://github.com/tslearn-team/tslearn "GitHub - tslearn-team/tslearn: The machine learning toolkit for time series analysis in Python · GitHub"
