# Medical Data Pipeline

Blind-Match 기반 의료 유사도 검색을 위한 데이터 전처리 코드입니다.

현재 **Heart Disease와 Diabetes** 두 데이터셋을 지원하고 있습니다. 의료 데이터를 바로 암호화하는 게 아니라, 암호화 검색에 사용할 수 있도록 숫자 벡터로 변환하는 역할을 합니다.

## 1. 데이터셋

| | Heart Disease | Diabetes |
|---|---|---|
| UCI ID | 45 | 296 |
| 전체 데이터 | 303건 | 101,766건 |
| 사용 특징 | 13개 | 15개 |
| 벡터 차원 | 32D | 자동 결정 (주로 64D) |
| 등록 DB | 283건 | 101,746건 |

기본적으로 20건을 검색용 Query로 따로 분리하고, 나머지를 등록 DB로 사용합니다.

Diabetes의 경우 원본 데이터에 있는 환자 식별자와 재입원 결과는 검색 특징에서 제외했습니다.

## 2. 전처리 과정

전체 흐름은 다음과 같습니다.

```text
UCI 데이터 불러오기
        ↓
필요한 의료 특징 선택
        ↓
DB / Query 분리
        ↓
결측값 처리 및 인코딩
        ↓
벡터 차원 맞추기 (Padding)
        ↓
L2 정규화
        ↓
검색용 벡터 생성
```

수치형 데이터는 결측값 처리 후 표준화하고, 범주형 데이터는 One-Hot Encoding을 사용합니다.

전처리기는 **DB 데이터로만 학습**하고, Query에는 동일한 변환 규칙을 적용합니다. 마지막으로 L2 정규화를 수행해서 코사인 유사도를 내적으로 계산할 수 있도록 했습니다.

## 3. 실행 방법

처음 실행하는 경우:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Heart Disease**

```bash
python preprocess.py --dataset heart --pad-to 32 --query-count 20
```

**Diabetes 전체 데이터**

```bash
python preprocess.py --dataset diabetes --query-count 20
```

**Diabetes 샘플 1,024건**

```bash
python preprocess.py --dataset diabetes \
  --sample-size 1024 \
  --query-count 20 \
  --output-dir data/processed/diabetes-sample
```

Diabetes는 인코딩 후 차원이 달라질 수 있어서 기본적으로 자동 패딩을 사용합니다.

## 4. 결과 파일

전처리 결과는 `data/processed/heart/`, `data/processed/diabetes/`에 각각 저장됩니다.

| 파일 | 설명 |
|---|---|
| `database_vectors.csv` | 등록할 의료 기록 벡터 |
| `query_vectors.csv` | 검색용 Query 벡터 |
| `database_ids.csv` | 기록 ID |
| `plaintext_topk.csv` | 암호화 검색과 비교할 평문 Top-K 결과 |
| `preprocessor.joblib` | 학습된 전처리기 |
| `metadata.json` | 데이터셋 정보 및 벡터 차원 |

새로운 Query를 변환할 때는 `transform_query.py`를 사용하면 됩니다.

```bash
python transform_query.py \
  --csv sample_queries/diabetes_query_example.csv \
  --data-dir data/processed/diabetes
```

## 5. 테스트

```bash
pip install pytest
python -m pytest -q
```

Heart Disease 기존 동작과 Diabetes 전처리 관련 테스트를 포함하고 있습니다.

## 6. 다른 저장소와의 연결

이 저장소는 **전처리까지만 담당**합니다.

- [BlindMatchCore](https://github.com/VEIL010/BlindMatchCore): CKKS 암호화 및 유사도 계산
- [Interface-](https://github.com/VEIL010/Interface-): 의료정보 입력 및 검색 결과 표시

현재 Heart Disease 32D는 웹 검색까지 연결했고, Diabetes는 전처리와 암호화 검색 실험을 진행한 상태입니다. Diabetes 전체 데이터의 Client/Server 및 웹 연동은 추가 작업이 필요합니다.

전처리 결과에는 평문 의료 특징 벡터가 포함되기 때문에 `data/processed/`는 GitHub에 올리지 않습니다.
