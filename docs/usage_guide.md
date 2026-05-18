# Joy-Con Boxing AI 사용 가이드

Nintendo Switch Joy-Con 센서값으로 복싱 동작 데이터를 수집하고, 전처리한 뒤 RandomForest, SVM, optional 1D CNN 모델로 분류하는 프로젝트입니다.

현재 기본 흐름은 한 손 Joy-Con 기준입니다. 예시는 실제 수집 데이터에 맞춰 `--side L`을 기본으로 설명합니다.

## 1. 프로젝트 구조

```text
joycon-boxer/
├─ src/
│  ├─ sensor_reader.py
│  ├─ data_collector.py
│  ├─ preprocess.py
│  ├─ train_model.py
│  ├─ evaluate_raw.py
│  └─ realtime_classifier.py
├─ data/
│  ├─ raw/
│  └─ processed/
├─ models/
├─ docs/
│  └─ usage_guide.md
├─ PLAN.md
├─ requirements.txt
└─ requirements-cnn.txt
```

`data/`와 `models/`는 로컬 산출물입니다. GitHub에는 보통 올리지 않습니다.

## 2. 환경 준비

Windows에서는 Python 3.10 또는 3.11 가상환경을 권장합니다. `joycon-python`과 TensorFlow는 최신 Python에서 호환성 문제가 날 수 있습니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

1D CNN까지 사용하려면 TensorFlow가 설치되는 Python 환경에서 추가로 설치합니다.

```powershell
python -m pip install -r requirements-cnn.txt
```

## 3. Joy-Con 연결 확인

1. Joy-Con을 Nintendo Switch에서 분리하거나 본체 연결을 끊습니다.
2. Windows Bluetooth 설정에서 Joy-Con을 페어링합니다.
3. 먼저 mock 모드로 Python 실행을 확인합니다.

```powershell
.\.venv\Scripts\python.exe src\sensor_reader.py --mock --duration 1 --rate 5
```

실제 왼손 Joy-Con 테스트:

```powershell
.\.venv\Scripts\python.exe src\sensor_reader.py --side L --duration 10 --rate 30
```

오른손 Joy-Con은 `--side R`을 사용합니다.

## 4. 데이터 수집

라벨별로 정해진 개수만 수집:

```powershell
.\.venv\Scripts\python.exe src\data_collector.py --side L --labels idle,jab,uppercut --samples-per-label 25
```

사용자가 `Ctrl+C`로 멈출 때까지 다양한 동작을 계속 수집:

```powershell
.\.venv\Scripts\python.exe src\data_collector.py --continuous --side L --labels idle,jab,uppercut
```

하드웨어 없이 수집 흐름만 확인:

```powershell
.\.venv\Scripts\python.exe src\data_collector.py --mock --labels idle --samples-per-label 1 --countdown 0 --sample-duration 0.3 --rate 5 --yes
```

수집 CSV는 기본적으로 `data/raw/session_<시간>.csv`에 저장됩니다. 버튼 상태는 학습 데이터에 기록하지 않습니다.

## 5. 전처리

raw CSV를 학습용 feature CSV로 변환합니다.

```powershell
.\.venv\Scripts\python.exe src\preprocess.py --input data/raw --output data/processed/features.csv --verbose
```

출력 파일:

```text
data/processed/features.csv
```

전처리는 `session_id + sample_index + label` 단위로 한 동작 구간을 하나의 학습 샘플로 보고, 가속도/자이로 통계 특징을 생성합니다.

## 6. 모델 학습

### RandomForest

```powershell
.\.venv\Scripts\python.exe src\train_model.py --model-type randomforest --features data/processed/features.csv
```

출력:

```text
models/baseline_randomforest.pkl
models/baseline_randomforest_metadata.json
```

### SVM

```powershell
.\.venv\Scripts\python.exe src\train_model.py --model-type svm --features data/processed/features.csv
```

출력:

```text
models/baseline_svm.pkl
models/baseline_svm_metadata.json
```

### 1D CNN

TensorFlow 설치 환경에서 실행합니다.

```powershell
.\.venv\Scripts\python.exe src\train_model.py --model-type cnn --raw-input data/raw --timesteps 60 --epochs 5
```

출력:

```text
models/cnn_model.keras
models/cnn_model_metadata.json
```

CNN은 raw CSV를 `(samples, timesteps, channels)` 텐서로 변환해 학습합니다. 기본 채널은 `acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z`입니다.

## 7. Raw train/test 평가

실시간 분류 전에 raw CSV를 직접 train/test로 나눠서 모델 성능을 확인할 수 있습니다. 이 모드는 raw 데이터를 읽고, 유효한 동작 샘플 단위로 train/test를 나눈 뒤, train 입력으로 모델을 학습하고 test 입력으로 평가합니다.

### RandomForest raw 평가

```powershell
.\.venv\Scripts\python.exe src\evaluate_raw.py --model-type randomforest --raw-input data/raw --verbose
```

### SVM raw 평가

```powershell
.\.venv\Scripts\python.exe src\evaluate_raw.py --model-type svm --raw-input data/raw
```

### 1D CNN raw 평가

TensorFlow 설치 환경에서 실행합니다.

```powershell
.\.venv\Scripts\python.exe src\evaluate_raw.py --model-type cnn --raw-input data/raw --timesteps 60 --epochs 5
```

평가 결과는 accuracy, classification report, confusion matrix로 출력됩니다. metrics JSON과 train/test raw CSV를 저장하려면:

```powershell
.\.venv\Scripts\python.exe src\evaluate_raw.py --model-type randomforest --raw-input data/raw --metrics-out data/processed/raw_eval_randomforest.json --train-raw-out data/processed/raw_train.csv --test-raw-out data/processed/raw_test.csv
```

분할은 가능하면 session 단위로 나누고, test 쪽에 모든 label이 포함되지 않으면 stratified random split으로 fallback합니다.

## 8. 실시간 분류

RandomForest 모델:

```powershell
.\.venv\Scripts\python.exe src\realtime_classifier.py --model models/baseline_randomforest.pkl --side L
```

SVM 모델:

```powershell
.\.venv\Scripts\python.exe src\realtime_classifier.py --model models/baseline_svm.pkl --side L
```

CNN 모델:

```powershell
.\.venv\Scripts\python.exe src\realtime_classifier.py --model models/cnn_model.keras --metadata models/cnn_model_metadata.json --side L
```

30초만 테스트:

```powershell
.\.venv\Scripts\python.exe src\realtime_classifier.py --model models/baseline_randomforest.pkl --side L --duration 30
```

하드웨어 없이 mock 테스트:

```powershell
.\.venv\Scripts\python.exe src\realtime_classifier.py --model models/baseline_randomforest.pkl --mock --duration 3
```

실시간 분류기는 최근 window를 모델 입력으로 변환하고, threshold 이상인 예측만 인정합니다. `idle`은 카운트하지 않습니다.

## 9. 문제 해결

`joycon-python is not installed`가 나오면:

```powershell
python -m pip install -r requirements.txt
```

Joy-Con을 찾지 못하면:

- Windows Bluetooth 설정에서 연결 상태를 확인합니다.
- Joy-Con 배터리를 충전합니다.
- Nintendo Switch나 다른 앱과 연결되어 있으면 해제합니다.
- Bluetooth 장치 목록에서 Joy-Con을 제거한 뒤 다시 페어링합니다.

`tensorflow` 설치 오류가 나면:

- Python 3.10 또는 3.11 가상환경을 새로 만듭니다.
- `python -m pip install -r requirements-cnn.txt`를 다시 실행합니다.
- CNN 없이도 RandomForest/SVM 학습과 실시간 분류는 사용할 수 있습니다.

전역 `python`과 `.venv`가 다를 때는 항상 아래처럼 명시적으로 실행합니다.

```powershell
.\.venv\Scripts\python.exe src\train_model.py --model-type randomforest --features data/processed/features.csv
```
