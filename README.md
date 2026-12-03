# CyperCare · Medical Data Preprocessing

의료 정보를 Blind-Match 기반 동형암호(HE) 유사도 검색에 사용할 **L2 정규화된 숫자 벡터**로 변환하는 파이프라인입니다. **Heart Disease와 Diabetes를 선택해서 실행**할 수 있으며, 두 데이터셋의 결과를 서로 다른 폴더에 저장합니다.

> 이 저장소는 **평문 데이터 전처리**를 담당합니다. CKKS 암호화 자체는 별도 `BlindMatchCore`에서 수행하며, 의료적으로 타당한 환자 유사성이나 진단 정확성을 보장하지 않습니다.

## 1. 지원 데이터셋

| 데이터셋 | UCI ID | 원본 크기 | 선택한 입력 컬럼 | 최종 차원 기본값 | 결과 경로 |
| --- | ---: | ---: | ---: | --- | --- |
| Heart Disease (Cleveland) | 45 | 303행 | 13개 | 32D | `data/processed/heart/` |
| Diabetes 130-US Hospitals (1999–2008) | 296 | 101,766행 | 15개 | 자동 2의 거듭제곱 패딩 | `data/processed/diabetes/` |

Diabetes는 **진료 건(encounter)** 단위 데이터이므로 같은 환자가 여러 행에 등장할 수 있습니다. `encounter_id`, `patient_nbr`, `readmitted`, `target`은 벡터 특징에서 제외합니다. 이 프로젝트의 검색 목적은 *의료 정보 유사도 검색*이지 재입원 예측이 아닙니다.

**Diabetes 수치형 (9개)**

`age`(구간을 중간값으로 변환), `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`

**Diabetes 범주형 (6개)**

`admission_type_id`, `max_glu_serum`, `A1Cresult`, `insulin`, `change`, `diabetesMed`

`[50-60)`처럼 10년 단위로 제공되는 나이는 55로 근사 변환합니다. 이는 정확한 나이가 아닙니다. `A1Cresult` / `max_glu_serum`의 `None`은 검사를 수행하지 않은 **유효한 범주값**으로 취급합니다. 로컬 CSV를 읽을 때는 `None`을 결측치로 자동 변환하지 않습니다. `?`와 빈 문자열은 결측으로 처리합니다.

## 2. 설치

```bash
cd ~/CyperCare/preprocessing
source .venv/bin/activate
python -m pip install -r requirements.txt
```

아직 가상환경이 없다면 `python3 -m venv .venv`를 먼저 실행합니다. UCI 다운로드 중 macOS SSL 인증서 문제가 발생할 때는 `python -m pip install certifi` 후 `export SSL_CERT_FILE="$(python -m certifi)"`를 사용할 수 있습니다.

## 3. 실행

### Heart Disease (기존 동작 유지)

```bash
python preprocess.py --dataset heart --pad-to 32 --query-count 20
python check_vectors.py --data-dir data/processed/heart
```

기존 `python preprocess.py --pad-to 32 --query-count 20` 명령어도 그대로 지원합니다. 기존 검증에서는 등록 데이터 283 × 32, 질의 20 × 32로 생성되었습니다.

### Diabetes 전체 데이터

```bash
python preprocess.py --dataset diabetes --query-count 20
python check_vectors.py --data-dir data/processed/diabetes
```

UCI ID 296의 전체 데이터를 다운로드해, 20개 질의를 분리한 뒤 나머지를 등록 DB로 사용합니다. 범주형 One-Hot Encoding 결과 차원이 32를 넘을 수 있으므로 **Diabetes에서는 `--pad-to 32`를 사용하지 마세요.** 기본적으로 인코딩 이후 차원을 계산하고 자동으로 가장 가까운 2의 거듭제곱 길이로 0을 채웁니다. 정확한 최종 차원은 출력의 `final dimension` 및 `metadata.json`에서 확인합니다.

### 빠른 개발용 Diabetes 샘플 (권장 최초 실행)

```bash
python preprocess.py --dataset diabetes --sample-size 1024 --query-count 20
python check_vectors.py --data-dir data/processed/diabetes
```

`sample-size 1024`이면 20개 질의와 1004개 등록 데이터로 나뉩니다. **같은 결과 경로에 다시 실행하면 기존 생성 결과를 덮어씁니다.** 샘플과 전체 데이터를 별도로 보관하려면 `--output-dir data/processed/diabetes-sample` 등으로 지정합니다.

### 로컬 CSV로 실행 (오프라인)

```bash
python preprocess.py --dataset diabetes --csv /path/to/diabetic_data.csv --query-count 20
```

CSV에 15개 필수 특징 컬럼이 있어야 합니다. 추가 컬럼(환자 ID, 결과 레이블 등)은 벡터에 사용되지 않습니다.

## 4. 새로운 질의(Query) 변환

**Heart Disease**:

```bash
python transform_query.py \
  --csv sample_queries/heart_query_example.csv \
  --data-dir data/processed/heart
```

**Diabetes**:

```bash
python transform_query.py \
  --csv sample_queries/diabetes_query_example.csv \
  --data-dir data/processed/diabetes
```

데이터셋 정보는 각 결과 폴더의 `metadata.json`에서 자동으로 확인합니다. 별도로 저장된 `preprocessor.joblib`을 사용해 DB와 같은 변환 규칙을 적용하며, **팀이 직접 만든 신뢰할 수 있는 joblib 파일만 로드**해야 합니다.

## 5. 내부 처리 순서

1. 선택한 UCI 데이터 다운로드 또는 로컬 CSV 읽기
2. 의료 특징 컬럼만 선택, 식별자/레이블 제거
3. 난수 시드 `42`로 Query와 DB 분리 (기본 20개 Query)
4. **DB에만 fit**: 수치형 중앙값 대체 + `StandardScaler`; 범주형 `OneHotEncoder(handle_unknown="ignore")`
5. Query에는 DB가 학습한 전처리기로 `transform`만 적용
6. 0 패딩 (`heart` 32D, `diabetes` 자동 2의 거듭제곱 길이)
7. L2 정규화 후 `cosine(q, r) = q · r`로 평문 Top-K 기준값 생성

## 6. 생성 파일

두 데이터셋 모두 동일한 이름의 파일을 각자의 폴더에 생성합니다.

| 파일 | 내용 |
| --- | --- |
| `database.npy`, `queries.npy` | `float64` 벡터 행렬 |
| `database_vectors.csv`, `query_vectors.csv` | 헤더 없는 벡터 CSV |
| `database_ids.csv`, `query_ids.csv` | 등록 기록/질의 ID |
| `plaintext_topk.csv` | 평문 코사인 Top-K 기준값 |
| `preprocessor.joblib` | DB에서 fit한 전처리기 |
| `metadata.json` | 데이터셋 종류, 특징, 변환 차원, 레코드 수 등 |

출력은 **환자 정보에 대한 평문 파생 데이터**이므로 `data/processed/`는 Git에 커밋하지 않습니다. 저장소 `.gitignore`에서 제외되어 있습니다.

## 7. 검증

```bash
python -m pip install pytest
python -m pytest -q
```

`tests/test_diabetes_pipeline.py`는 UCI 다운로드 없이 생성한 합성 Diabetes·Heart 데이터로 범주형 처리, 나이 구간 변환, 식별자·레이블 배제, L2 정규화, 벡터 차원, Query 재변환을 검증합니다. 기존 Heart 테스트도 그대로 실행합니다.

## 8. BlindMatchCore 연동 시 주의사항

기존 `BlindMatchCore/cmd/heart-match`는 32차원 Heart Disease 벡터를 대상으로 작성된 프로토타입입니다. **Diabetes가 64D 이상으로 생성됐다면 그대로 사용할 수 없습니다.** Core의 슬롯 배치와 확장·회전량·DB 배치 크기·결과 압축 규칙을 데이터 차원에 맞춰 일반화한 뒤, 별도로 평문 대비 CKKS 결과를 검증해야 합니다.

## References

- [UCI Heart Disease (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [UCI Diabetes 130-US Hospitals (ID 296)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- [Blind-Match official repository](https://github.com/hm-choi/blind-match)
