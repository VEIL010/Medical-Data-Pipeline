# VEIL · Medical Data Pipeline

> **한 줄 소개:** Heart Disease와 Diabetes 의료 데이터를 **유사도 검색에 사용할 숫자 벡터**로 변환하는 Python 전처리 저장소입니다.
>
> 이 저장소는 **평문 전처리**까지만 담당합니다. CKKS 암호화·암호문 유사도 연산은 별도 [`BlindMatchCore`](https://github.com/VEIL010/BlindMatchCore)에서 수행합니다.

## 1. 처음 보는 팀원을 위한 30초 요약

우리 프로젝트의 목적은 **환자가 입력한 의료정보와 비슷한 기록을 검색하되, 검색 서버에서 의료 특징 벡터를 복호화하지 않도록 하는 것**입니다.

이 저장소는 그중 **암호화 전 준비 과정**을 담당합니다.

```text
UCI 의료 데이터 (Heart / Diabetes)
            │
            ▼
      필요한 특징만 선택
      결측값 처리 · 인코딩
            │
            ▼
      DB / Query 분리
            │
            ▼
      같은 전처리 규칙 적용
      0 패딩 · L2 정규화
            │
            ▼
    숫자 벡터 CSV / NPY 생성  ← 현재 저장소의 역할 (평문)
            │
            ├── plaintext_topk.csv : 비교용 정답(기준) 결과
            │
            ▼
      BlindMatchCore (Go)
      CKKS 암호화 → 암호문 유사도 계산 → 복호화·Top-K
            │
            ▼
         Interface- (웹 UI)
```

**핵심:** 전처리 결과를 서버에 그대로 보내는 것이 아니라, 신뢰된 Client에서 CKKS로 암호화한 뒤 평가 서버로 전송해야 합니다. 현재 웹의 CKKS 데모는 로컬 Python 백엔드가 Go Client를 실행하는 구조입니다.

### 저장소별 담당 역할

| 저장소 | 담당 업무 |
| --- | --- |
| **Medical-Data-Pipeline (여기)** | 공개 의료 데이터 로드, 전처리, DB·Query 벡터 생성, 평문 Top-K 기준값 생성 |
| **BlindMatchCore** | CKKS 키 생성, 암호화 DB 등록, 암호문 유사도 계산, Client 복호화 |
| **Medical-Search-API** | 평문 검색 및 비교용 API |
| **Interface-** | 의료 특징 입력, 검색 방식 선택, 결과 시각화 |

## 2. 지원 데이터셋

| 항목 | Heart Disease | Diabetes 130-US Hospitals |
| --- | --- | --- |
| UCI 데이터셋 ID | **45** | **296** |
| 원본 행 수 | **303건** | **101,766건** |
| 검색에 사용하는 원본 특징 | **13개** | **15개** |
| 기본 벡터 차원 | **32D** | **자동 결정** (실험에서 주로 64D) |
| 기본 결과 폴더 | `data/processed/heart/` | `data/processed/diabetes/` |
| ID 예시 | `H00001` | `D00001` |

기본적으로 Query를 **20건** 따로 떼어 두므로, 전체 데이터로 실행했을 때 등록 DB는 Heart **283건**, Diabetes **101,746건**이 됩니다. 여기서 건수는 **행(기록) 수**이며, Diabetes는 *진료 건(encounter)* 단위라 같은 환자의 여러 진료 건이 포함될 수 있습니다.

**13개/15개 입력 특징 수와 최종 32D/64D 벡터 차원은 다릅니다.** 범주형 값을 One-Hot Encoding으로 펼친 뒤, CKKS 실험에 맞춰 2의 거듭제곱 차원으로 0을 채우기 때문입니다. Diabetes의 실제 최종 차원은 매 실행 후 `metadata.json`의 `padded_dimension`을 확인하세요.

### 어떤 의료정보를 사용하나요?

**Heart Disease — 13개**
- 수치형 6개: `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`
- 범주형 7개: `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`
- 예측 레이블인 `num`, `target`은 검색 특징에 포함하지 않습니다.

**Diabetes — 15개**
- 수치형 9개: `age`, `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`
- 범주형 6개: `admission_type_id`, `max_glu_serum`, `A1Cresult`, `insulin`, `change`, `diabetesMed`
- `encounter_id`, `patient_nbr`, `readmitted`, `target`은 제외합니다. **환자 식별자나 정답 레이블이 유사도 계산에 유입되지 않도록** 하는 조치입니다.

**Diabetes 나이 데이터 주의:** 원본의 `age`는 정확한 나이가 아니라 `[50-60)` 같은 구간입니다. 코드는 구간의 중간값인 `55`로 변환합니다. 이 값은 **실제 환자 나이가 아닌 근사값**입니다. 또한 `A1Cresult`와 `max_glu_serum`의 문자열 `None`은 *검사를 하지 않음*을 나타내는 정상 범주입니다. 결측값 `?` 및 빈 문자열과 구분합니다.

## 3. 빠르게 실행하기 (macOS / Linux)

프로젝트 루트에서 실행합니다. 처음 설치하는 팀원은 다음 명령으로 시작하세요.

```bash
# 저장소를 새로 내려받는 경우
# git clone -b feat/diabetes-preprocessing https://github.com/VEIL010/Medical-Data-Pipeline.git
# cd Medical-Data-Pipeline

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pytest
```

이미 `.venv`가 있다면 새로 만들 필요 없이 `source .venv/bin/activate`부터 실행하면 됩니다.

### A. Heart Disease 전체 전처리

```bash
python preprocess.py --dataset heart --pad-to 32 --query-count 20
python check_vectors.py --data-dir data/processed/heart
```

예상 결과: **등록 벡터 `(283, 32)`, Query 벡터 `(20, 32)`**. 기존 명령어 `python preprocess.py --pad-to 32 --query-count 20`도 그대로 지원합니다.

### B. Diabetes 소규모 샘플부터 실행하기 (권장)

```bash
python preprocess.py \
  --dataset diabetes \
  --sample-size 1024 \
  --query-count 20 \
  --output-dir data/processed/diabetes-sample

python check_vectors.py --data-dir data/processed/diabetes-sample
```

예상 결과: **등록 1,004건 + Query 20건**. 최종 벡터 차원은 데이터에 따라 자동으로 정해집니다. `--output-dir`을 분리하여 전체 데이터의 기존 결과가 덮어써지지 않게 했습니다.

### C. Diabetes 전체 전처리

```bash
python preprocess.py --dataset diabetes --query-count 20
python check_vectors.py --data-dir data/processed/diabetes
```

원본 101,766개 행을 모두 사용하는 경우 **등록 101,746건 + Query 20건**입니다. 실제 최종 차원은 실행 로그와 `data/processed/diabetes/metadata.json`에서 확인하세요.

**주의:** Diabetes는 원-핫 인코딩으로 차원이 늘어나므로 `--pad-to 32`를 강제로 주면 오류가 날 수 있습니다. 기본값(자동 패딩)을 사용하는 것을 권장합니다.

인터넷에서 UCI 데이터를 다운로드하기 어려운 경우, 원본 CSV를 준비하여 `--csv /path/to/diabetic_data.csv`를 추가할 수 있습니다.

## 4. 전처리 내부에서 하는 일

1. **데이터 읽기:** `--dataset`에 따라 UCI 다운로드 또는 로컬 CSV를 읽습니다.
2. **특징 선택:** 검색에 사용할 의료 특징만 남기고, 식별자·정답 레이블을 제외합니다.
3. **DB / Query 분리:** 기본 난수 시드 `42`로 Query 20건을 먼저 분리하고 나머지를 DB로 사용합니다.
4. **DB에만 전처리기 학습(fit):** 수치형은 중앙값으로 결측 대체 후 표준화(`StandardScaler`), 범주형은 `OneHotEncoder(handle_unknown="ignore")`를 적용합니다.
5. **Query 변환(transform):** **DB에서 학습한 동일한 전처리기**를 사용합니다. Query 데이터를 다시 학습하지 않아 데이터 누출을 방지합니다.
6. **차원 패딩:** Heart는 기본 32D, Diabetes는 인코딩 결과에 따라 다음 2의 거듭제곱으로 0을 채웁니다. 0 패딩은 새로운 의료정보를 추가하지 않습니다.
7. **L2 정규화:** 각 벡터의 길이를 1로 맞춥니다. 따라서 두 벡터의 **코사인 유사도는 내적 `q · r`**로 계산할 수 있습니다.
8. **평문 기준 결과:** 각 Query의 Top-K 기록 ID와 유사도 점수를 `plaintext_topk.csv`에 저장합니다. 이후 CKKS 결과의 오차·순위 일치 여부를 검증하는 기준입니다.

### 주요 옵션

| 옵션 | 기본값 | 의미 |
| --- | --- | --- |
| `--dataset` | `heart` | `heart` 또는 `diabetes` |
| `--query-count` | `20` | DB에서 분리해 둘 검색 질의 건수 |
| `--sample-size` | `0` | `0`은 전체 데이터, 양수는 해당 건수만 샘플링 |
| `--pad-to` | Heart `32`, Diabetes 자동 | 벡터 최종 차원 (`0`이면 자동, 직접 지정할 땐 2의 거듭제곱) |
| `--top-k` | `5` | 평문 기준 결과에서 보관할 상위 기록 수 |
| `--seed` | `42` | 샘플링·DB/Query 분리의 난수 시드 |
| `--output-dir` | `data/processed/<dataset>/` | 생성 결과를 저장할 폴더 |
| `--csv` | 없음 | UCI 다운로드 대신 읽을 로컬 CSV |

## 5. 생성되는 파일과 쓰임새

```text
data/processed/
├── heart/
│   ├── database_vectors.csv
│   ├── query_vectors.csv
│   ├── database_ids.csv
│   ├── query_ids.csv
│   ├── database.npy
│   ├── queries.npy
│   ├── plaintext_topk.csv
│   ├── preprocessor.joblib
│   └── metadata.json
├── diabetes/
│   └── (위와 같은 파일 이름)
└── diabetes-sample/
    └── (샘플 실행 시 같은 파일 이름)
```

| 파일 | 팀원이 알아둘 내용 |
| --- | --- |
| `database_vectors.csv` | **등록 DB용 평문 벡터**; 헤더 없이 한 줄에 기록 1개 |
| `query_vectors.csv` | **검색용 평문 Query 벡터**; 헤더 없이 한 줄에 Query 1개 |
| `database_ids.csv`, `query_ids.csv` | 생성된 기록/질의 ID 매핑 (`H00001`·`D00001` / `Q00001` 등). 원본 환자 식별자가 아님 |
| `database.npy`, `queries.npy` | Python 분석·실험을 위한 NumPy `float64` 행렬 |
| `plaintext_topk.csv` | `query_id`, `rank`, `record_id`, `cosine_similarity` 형식의 **평문 비교 기준값** |
| `preprocessor.joblib` | DB로 학습한 인코더·스케일러; **새 Query에도 반드시 재사용** |
| `metadata.json` | 데이터셋 이름, UCI ID, 등록 건수, 인코딩·패딩 차원, 사용 특징, 시드 등 |

**주의:** 같은 폴더를 대상으로 재실행하면 결과 파일을 덮어씁니다. 다른 실험은 `--output-dir`로 구분하세요.

## 6. 새로운 의료정보를 Query로 변환하려면?

기존 DB와 **똑같은 전처리 규칙**을 적용해야 유사도 점수가 의미가 있습니다. 이때 `preprocess.py`를 다시 실행하지 말고 `transform_query.py`를 사용합니다.

**Heart 예제**

```bash
python transform_query.py \
  --csv sample_queries/heart_query_example.csv \
  --data-dir data/processed/heart
```

**Diabetes 샘플 예제**

```bash
python transform_query.py \
  --csv sample_queries/diabetes_query_example.csv \
  --data-dir data/processed/diabetes-sample
```

결과는 해당 폴더의 `new_query_vectors.csv`에 저장됩니다. `--out` 옵션으로 다른 출력 경로를 지정할 수도 있습니다.

`transform_query.py`는 `metadata.json`을 읽어 데이터셋을 판별하고, 저장된 `preprocessor.joblib`을 **다시 fit하지 않고 transform만** 합니다. 출처가 확인되지 않은 `joblib` 파일은 로드하지 마세요.

## 7. 테스트 및 정상 동작 확인

```bash
python -m pytest -q
python -m py_compile preprocess.py check_vectors.py transform_query.py
```

`tests/test_diabetes_pipeline.py`에는 네 가지 자동 테스트가 있으며, 공개 데이터 다운로드 없이 **합성 입력**으로 다음 항목을 점검합니다.

- Diabetes의 연령 구간 변환과 결측값 처리
- 환자/진료 식별자 및 결과 레이블 배제
- DB·Query 분리, 패딩, L2 정규화, 평문 Top-K 생성
- 새 Query에 기존 전처리기 적용, 기존 Heart 동작 유지

2026-12-03 로컬 실행에서 해당 테스트 **4개 통과**를 확인했습니다. 표시된 pandas `FutureWarning` 2건은 현재 테스트 실패가 아니라 향후 버전 호환성 경고입니다.

실제 생성 파일 자체는 `check_vectors.py --data-dir ...`로 벡터 차원·유한값·L2 노름·첫 Query Top-K를 확인합니다.

## 8. BlindMatchCore와 연결할 때 주의할 점

**전처리 성공 ≠ Client/Server 암호화 검색 완료**입니다. 데이터 크기와 실행 방식에 따라 지원 범위가 다릅니다.

| 실험 | 현재 범위 |
| --- | --- |
| Heart Disease 283건 / 32D | CKKS Client/Server 및 웹 검색 연결 확인 |
| Diabetes 샘플 1,004건 / 64D | CKKS Client/Server 샘플 검색 확인 |
| Diabetes 전체 101,746건 / 64D | `BlindMatchCore` 단일 프로세스 실험에서 검색 수행 |
| Diabetes 전체 Client/Server 검색 | **아직 미구현**. 현재 네트워크 MVP는 세션당 최대 8,192건 |

`BlindMatchCore/cmd/diabetes-full`은 `database_vectors.csv`, `query_vectors.csv`, `database_ids.csv`를 직접 읽을 수 있습니다. 반면 `ckks-client setup`은 별도 실험 폴더의 `database.csv`, `ids.txt`, 그리고 검색 시 `query.csv` 형식을 요구합니다. **파이프라인 출력 폴더를 `ckks-client`의 `-data-dir`로 그대로 넘기면 파일명 구조가 맞지 않습니다.** 코어 저장소의 가이드에 따라 데이터를 준비하세요.

실험 결과를 비교할 때는 **동일한 DB, 동일한 Query, 동일한 전처리기, 동일한 Top-K**인지 먼저 확인해야 합니다. 데이터셋이나 샘플이 다르면 평문/CKKS 정확도 비교로 해석할 수 없습니다.

## 9. 팀 작업·보안 주의사항

- **GitHub에는 소스 코드·설정 예제·테스트만 업로드합니다.** `data/raw/`, `data/processed/`, `*.joblib`, 개인키(`secret.key`)는 업로드하지 않습니다.
- 원본 행 데이터뿐 아니라 전처리된 벡터도 **평문 의료정보에서 파생된 데이터**이므로 안전하게 다뤄야 합니다.
- CKKS 비밀키는 이 저장소가 아니라 **신뢰된 Client**에 보관합니다. 평가 서버에 전송하지 않습니다.
- 현재 코드는 **연구 및 학습용**입니다. 접근 통제·TLS·키 관리 등의 운영 보안을 갖춘 실제 의료서비스가 아닙니다.
- 코사인 유사도는 **수학적 특징 유사성**일 뿐, 질병 진단이나 의료적 유사성의 타당성을 입증하지 않습니다.

## 참고 자료

- [UCI Heart Disease (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [UCI Diabetes 130-US Hospitals (ID 296)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- [VEIL · BlindMatchCore](https://github.com/VEIL010/BlindMatchCore)
- [VEIL · Interface-](https://github.com/VEIL010/Interface-)
