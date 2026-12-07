# 채용공고 텍스트 분석을 통한 IT 직군별 요구 역량 비교

2026-2학기 텍스트데이터분석 팀 프로젝트 (4조: 권태현, 이주표)

점핏과 사람인의 IT 채용공고(주요업무·자격요건·우대사항)를 직접 수집해 **백엔드/서버개발·프론트엔드·인프라·데이터엔지니어** 4개 직군의 요구 역량을 비교했다.

- 최종 보고서: [`docs/4조_최종보고서.hwpx`](docs/4조_최종보고서.hwpx) (한글)
- 발표: [`docs/IT 직군별 요구 역량 비교 발표_최종본.pptx`](<docs/IT 직군별 요구 역량 비교 발표_최종본.pptx>), 대본 [`docs/발표대본.txt`](docs/발표대본.txt)
- 기획안: [`docs/기획안_최종.hwpx`](docs/기획안_최종.hwpx) (2026-10-27 수집 데이터 기준. 최종 분석은 2026-11-23에 다시 수집한 데이터로 했고, 달라진 점은 보고서 2장에 정리)

## 분석 질문과 주요 결과

| 분석 질문 | 방법 | 주요 결과 |
|---|---|---|
| 1. 직군별 기술 스택과 우대 조건 | 기술 언급 비율, 자격요건 vs 우대사항, TF-IDF, 가중 log-odds, NPMI 공출현 네트워크 + Louvain, K-means·Ward 군집, 기술 덴드로그램, KWIC | 직군별 기술이 뚜렷하게 갈림 (K-means ARI 0.70). 백엔드 Java·Spring Boot·RDBMS, 프론트엔드 React(78%)·TypeScript, 인프라 네트워크(67%)·보안·Linux, 데이터 ETL(78%)·Python·SQL |
| 2. 경력 구간(신입·주니어 / 미들 / 시니어)별 요구 역량 | 구간별 log-odds, 역량 개념 6개 언급률, 직군 통제 로지스틱 회귀 + Holm 다중검정 보정 | 미들은 설계·대용량, 시니어는 리딩·대용량 언급이 유의하게 많음. CS 기본기·운영은 경력과 무관 |
| 3. 텍스트만으로 직군 분류 | TF-IDF + 로지스틱 회귀·선형 SVM, 층화 GroupKFold 5-fold × 시드 5회, 교차 출처 실험, 오분류 원문 검토 | macro F1 0.93 (기준선 0.13~0.28). 혼동은 주로 백엔드와 다른 직군 사이, 풀스택 공고 75%는 백엔드로 예측 |

## 데이터

- 수집: 2026-11-23, 점핏 348건 + 사람인 241건 = 589건
- 정제 후: 330건 (백엔드/서버개발 94, 인프라 77, 데이터엔지니어 51, 프론트엔드 48 + 풀스택 경계 60)
- 공고 원문은 수업 분석 용도로만 사용한다. 이 저장소는 공개(public)로 운영한다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `crawl.py` | 점핏·사람인 수집 (robots.txt 허용 경로, 요청 간 1~1.5초 대기, 이어받기 지원) |
| `tech_dict.py` | 기술 용어 사전 (표준어 268개, 표기 변형 통합) |
| `preprocess.py` | 본문 점검, 직군 판정, 정제, Kiwi 형태소 분석, 유사 공고 그룹, 경력 구간 |
| `analysis1.py` ~ `analysis3.py` | 분석 질문 1~3 |
| `tools/eda.py` | 보고서용 탐색적 분석 |
| `data/raw/` | 수집 원자료 (`jumpit.jsonl`, `saramin.jsonl`) |
| `data/processed/` | 분석용 데이터 `postings.csv`, 전처리 요약, 사전 점검 결과 |
| `data/manual/` | 규칙으로 판정하기 어려운 공고의 원문 판정(`manual_labels.csv`)과 오분류 유형(`misclassified_review.csv`). 생성형 AI가 만든 초안이며 팀 확인 대상 |
| `results/analysis1~3/`, `results/eda/` | 분석별 표(csv)·그림(png)·요약(`summary.txt`) |
| `docs/` | 최종 보고서, 발표 PPT·대본, 발표 흐름·분석 기술 설명, 기획안 |

## 실행

Python 3.12에서 확인했다. **`requirements.txt`의 버전 그대로 설치해야 보고서 수치가 재현된다.** 형태소 분석기 버전에 따라 토큰이 달라지기 때문이다(예: kiwipiepy 0.24에서는 질문 3의 오분류가 23건에서 18건으로 바뀐다). 가상환경을 권장한다.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python preprocess.py     # 전처리 → data/processed/postings.csv
python analysis1.py      # 결과 → results/analysis1/
python analysis2.py
python analysis3.py
python tools/eda.py      # 결과 → results/eda/
```

- `python crawl.py`는 수집을 다시 한다(약 15분). 공고가 바뀌므로 보고서 수치를 재현하려면 건너뛴다. `data/raw/`에 결과가 있으면 건너뛴다.
- 질문 2의 로지스틱 회귀는 경력 구간 항 12개(개념 6개 × 미들·시니어)에 Holm 보정을 적용한다(`results/analysis2/4_logit_concepts.csv`의 `p_holm`).
- 그림은 Windows의 `Malgun Gothic` 글꼴을 사용한다. 다른 OS에서는 각 분석 코드의 `font.family`를 바꾼다.

## 수집 윤리

- robots.txt에서 허용된 경로만 수집했다(사람인 목록·상세, 점핏 공고 상세 `/position`). 점핏 공고 번호는 웹페이지가 쓰는 공개 목록 API로 받았고, 이 API 도메인의 robots.txt는 확인할 수 없었다.
- 요청 사이에 1~1.5초 대기했다. 개인정보는 수집하지 않았다.
- 두 사이트의 이용약관은 검토하지 못했다. 데이터는 수업 분석에만 쓰고 재배포하지 않는다.

## 생성형 AI 활용

Claude를 수집·전처리·분석·분류 코드 작성과 오류 수정, 직군 판정 규칙·기술 용어 사전 작성, 원문 판정·오분류 유형 분류 초안, 결과 해석 보충, 보고서 초안과 검토에 활용했다.
