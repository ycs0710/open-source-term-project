# 다중 클래스 위성영상 변화 탐지 프레임워크
### 국립공원 위성영상에서 증축(새 건물)과 벌목을 동시에 찾는 학습 데이터 구축 · 모델 · 후처리 파이프라인

| | |
|---|---|
| **작성자** | 유창선 (22100755), 서울과학기술대학교 컴퓨터공학과 |
| **과목** | 오픈소스 소프트웨어 텀 프로젝트 (2026) |
| **바탕** | 2026 국립공원 위성 모니터링 AI 챌린지 – 주제 3 「국립공원 내 시설물 변화 탐지」 참가 작품 |
| **라이선스** | Apache License 2.0 |

![직접 만든 학습 데이터 샘플](docs/images/sample_patches.png)
*그림 1. 이 저장소의 데이터 구축 코드로 직접 만든 학습 데이터 (왼쪽부터 2018 전 영상, 2021 후 영상, 정답, 유효 영역)*

---

## 요약

같은 장소를 두 시점에 촬영한 영상에서 **새로 생긴 건물(증축)** 과 **벌목**을 화소 단위로 찾아 폴리곤으로 출력하는 **변화 탐지 프레임워크**를 만들었다.
대회에서 학습 데이터를 주지 않았고 상업적 이용이 가능한 데이터만 쓸 수 있었기 때문에, 미국 공공데이터(NAIP 항공사진, USGS 토지피복 변화 지도)를 가공해 **약 10만 패치의 학습 데이터를 직접 구축**했다.
모델은 Changer 논문의 **ChangerEx** 구조를 MiT-B2 인코더와 함께 순수 PyTorch 로 다시 구현하고 경계 보정기를 더했다.
대회 채점 방식을 그대로 구현해 후처리를 자동으로 튜닝하고, 4개 모델 앙상블로 검증 점수를 0.3990 → 0.4181 로 높였다. 대회 정식 점수는 단일 모델 0.3298 이었다.
데이터는 **학습(train) / 검증(validation) / 시험(test)** 을 지역 단위로 나눠 썼다.

---

## 목차
1. [서론](#1-서론)
2. [문제 정의와 어려운 점](#2-문제-정의와-어려운-점)
3. [직접 한 것과 가져온 것](#3-직접-한-것과-가져온-것)
4. [학습 데이터 구축](#4-학습-데이터-구축)
5. [모델 설계](#5-모델-설계)
6. [학습 전략과 후처리](#6-학습-전략과-후처리)
7. [실험 결과](#7-실험-결과)
8. [고찰: 한계](#8-고찰-한계)
9. [결론과 향후 계획](#9-결론과-향후-계획)
10. [실행 방법](#10-실행-방법)
11. [사전학습 가중치와 학습된 모델](#11-사전학습-가중치와-학습된-모델)
12. [폴더 구조](#12-폴더-구조)
13. [참고 문헌과 출처](#13-참고-문헌과-출처)
14. [라이선스](#14-라이선스)

---

## 1. 서론

- **동기:** 연구실에서 공모전 수상을 목표로 참가했다. 국립공원 안의 불법 건축과 무단 벌목을 위성영상으로 자동 감시하는 것이 대회의 목적이다.
- **대회:** 2026 국립공원 위성 모니터링 AI 챌린지 (주최 국립공원공단, 운영 인공지능팩토리) 주제 3
- **결과물:** 학습 데이터 구축부터 모델 학습, 후처리 튜닝, 제출 파일 생성까지 한 번에 이어지는 프레임워크

---

## 2. 문제 정의와 어려운 점

### 2-1. 과제
전/후 위성영상 쌍(256×256 RGB, 1화소 0.55~0.7m)을 받아, 두 시점 사이에 생긴 변화를 클래스별 폴리곤으로 출력한다.

| 클래스 | 정답인 것 | 정답이 아닌 것 |
|---|---|---|
| **증축** (new_building) | 전에 없던 건물이 새로 생긴 곳. 지붕 외곽선만, 비닐하우스 포함 | 그림자·벽면, 지붕 색만 바뀐 건물, 같은 자리 재건축, 대형 차량 |
| **벌목** (tree_removal) | 나무(수관)로 덮였던 곳이 맨땅·풀밭으로 바뀐 범위 | 숲 회복, 계절 낙엽 |

### 2-2. 평가 방식
- 클래스 점수 = 0.5 × **F1** + 0.5 × **형상 점수**, 최종 점수 = 증축과 벌목 점수의 평균
- **F1:** 영상 쌍마다 변화가 "있다/없다"를 맞혔는지 (예측 면적 20화소 이상이면 "있다")
- **형상 점수:** 예측과 정답 모양이 얼마나 겹치는지 (경계 1화소 어긋남까지 허용)

### 2-3. 일반적인 변화 탐지보다 어려운 점

보통의 변화 탐지는 "바뀌었다/안 바뀌었다" 하나만 맞히는 **단일(이진) 변화 탐지**다 (예: LEVIR-CD 의 건물 변화).
이 과제는 그보다 훨씬 까다로웠다.

| 어려운 점 | 내용 | 이 프로젝트의 대응 |
|---|---|---|
| **여러 클래스 + 겹침** | 증축과 벌목을 따로 찾아야 하고, 숲을 베고 집을 지으면 두 클래스가 같은 화소에 동시에 정답 | 출력 2채널을 각각 sigmoid 로 독립 예측 |
| **방향이 있는 변화** | "새로 생긴" 건물, "없어진" 나무만 정답. 철거·숲 회복은 오답 | 시점 순서를 고정하고, 순서를 바꾼 쌍은 정답 0 으로 학습 |
| **학습 데이터 없음** | 대회가 학습 데이터를 주지 않음 | 공공데이터로 약 10만 패치 직접 구축 (4장) |
| **데이터 라이선스 제약** | 상업적 이용 가능한 데이터만 허용. 공개 변화탐지 데이터셋 대부분이 학술용이라 사용 불가 | 퍼블릭 도메인인 미국 NAIP + USGS 자료 사용 |
| **극심한 클래스 불균형** | 건물 변화가 있는 패치가 전체의 0.14% (91,204개 중 127개) | 배치마다 건물 변화 패치를 일정 비율 강제 포함 |
| **두 가지 점수의 균형** | 쌍 단위 "있다/없다" 판정(F1)과 화소 단위 모양(형상)을 동시에 맞춰야 함 | 대회 채점을 그대로 구현해 후처리를 자동 튜닝 |
| **시험 영상의 잡음** | 쌍마다 해상도가 다르고(0.55~0.7m), 전/후 밝기가 따로 조정되고, 시차로 수 화소 어긋나고, 검은 무영상 영역이 있음 | 같은 조건을 흉내 낸 증강, 유효 영역 마스크 |
| **폴리곤 출력** | 화소 마스크가 아니라 폴리곤 좌표 CSV 로 제출 | 마스크 → 폴리곤 변환과 제출 노트북 자동 생성 |

---

## 3. 직접 한 것과 가져온 것

| 구분 | 내용 |
|---|---|
| **직접 함** | 학습 데이터 구축 파이프라인 전체: 지역 선정, 영상 짝짓기, 해상도·좌표 맞추기(재투영), 유효 영역 마스크, **변화 코드 → 정답 변환 규칙(v8) 설계**, 품질검사, 패치 목록, 지역 단위 train/val/test 분할 (`data_pipeline/`, `import_final_dataset.py`) |
| **직접 함** | 모델: 논문과 Open-CD 설계를 보고 **ChangerEx + MiT-B2 를 순수 PyTorch 로 다시 구현**, 원본 해상도 경계 보정기(DetailRefiner) 추가, 2채널 독립 sigmoid 출력 (`knps/models.py`) |
| **직접 함** | 학습: 건물 변화 샘플링, 시험 영상을 흉내 낸 증강, 마스크 손실, EMA, 시간 예산 학습 (`train.py`, `knps/data.py`) |
| **직접 함** | 평가·후처리: 대회 채점 방식 재구현, 후처리 자동 튜닝, 4모델 앙상블 + TTA, 제출 노트북 자동 생성, 로컬 채점 (`knps/metric.py`, `tune_postprocess.py`, `export_submission.py`, `run_local_test.py`) |
| **직접 함** | 샘플 데이터 자동 생성 스크립트, 문서 |
| 가져옴 (출처 표기) | 논문: Changer(ChangerEx), SegFormer(MiT) |
| 가져옴 (출처 표기) | 설계 참고: Open-CD(Apache-2.0), MMSegmentation(Apache-2.0), 대회 공식 베이스라인의 입출력 형식 |
| 가져옴 (출처 표기) | 데이터: NAIP 항공사진(USDA), Chesapeake Bay 토지피복 변화 지도(USGS) |
| 가져옴 (출처 표기) | 사전학습 가중치: AIHub 71363 모델의 MiT-B2 인코더 (저장소에 미포함, 11장 참고) |
| 가져옴 (출처 표기) | 라이브러리: PyTorch, timm, rasterio, shapely 등 |

자세한 출처와 라이선스: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

---

## 4. 학습 데이터 구축

### 4-1. 데이터를 직접 만든 이유
- 대회에서 학습 데이터를 주지 않았다.
- 외부 데이터는 **상업적 이용이 가능한 것만** 쓸 수 있었다. 질 좋은 공개 변화탐지 데이터셋(LEVIR-CD, S2Looking, SECOND, HRSCD, 국토위성 건물변화 데이터 등)은 대부분 **학술·비상업 조건**이라 쓸 수 없었다.
- 한국 국립공원 영상으로 된 "전/후 쌍 + 증축·벌목 정답 + 상업 이용 가능" 데이터는 찾지 못했다.
- 그래서 **미국 공공데이터(퍼블릭 도메인)** 를 받아 Python 코드로 정답까지 직접 만들었다. 라이선스 조건을 지키느라 시험 데이터(한국 위성영상)와 가장 비슷한 데이터를 쓰지는 못했다.

### 4-2. 원천 데이터

| 역할 | 데이터 | 해상도 | 내용 |
|---|---|---|---|
| 영상 | **NAIP** (미국 농무부 항공사진) | **0.6m** | 2018년(전) / 2021년(후), 4밴드 |
| 정답 | **Chesapeake Bay LULC/LULCC 2024** (USGS) | **1m** | 2018→2021 토지피복 변화를 **변화 코드**(56개 분류 사이의 전이 1,569종)로 기록한 지도 |

- 대상 지역: 버지니아주 **셰넌도어 국립공원** 주변 카운티 (Page, Rockingham, Madison, Warren 등 18개 카운티 지도)
- 산림과 마을이 섞여 있어 국립공원 환경과 비슷하다.
- 영상(0.6m)과 정답(1m)은 해상도·좌표계·화소 위치가 서로 달라서 아래 과정으로 맞췄다.

### 4-3. 구축 과정

```
NAIP 2018/2021 + 지역 경계 ──> ① 지역 선정·짝짓기 ──> ②③ 2021 격자 기준 재투영 ──> ④ 256 패치 + ⑤ valid_mask
LULCC 변화 코드(1m) ─────────────────────────────> ③ nearest 재투영(0.6m) ──> ⑥ v8 규칙 → 정답
                                                                               └─> ⑦ 품질검사 + 목록 ──> ⑧ train/val/test 분할
```

| 단계 | 내용 | 코드 |
|---|---|---|
| ① 지역 선정·짝짓기 | 지역마다 경계 다각형(GeoJSON)을 만들고, 내려받은 NAIP 묶음 중 지역 중심과 1km 이내인 것만 자동으로 짝지음. 불량 영상은 직접 보고 제외 → **27개 지역** | `build_ALL_NAIP_rgb_valid_256.py` |
| ② 기준 격자 | 대회 정답은 후 영상 위에 놓이므로 **2021 후 영상의 0.6m 격자**를 기준으로 함 (시험 영상 0.55~0.7m 와 비슷해 따로 확대·축소하지 않음) | 〃 |
| ③ 재투영 | 다른 자료를 모두 기준 격자로 재투영. **2018 RGB는 bilinear**, **검은 무영상 판정은 nearest**, **정답 변화 코드(1m→0.6m)는 nearest** (범주 값은 평균을 내면 의미가 없어짐). 여러 카운티 지도가 겹치면 이어 붙이고 충돌 개수를 기록 | 〃, `build_ALL_patch_gt_v8.py` |
| ④ 패치 생성 | RGB 3채널만 써서 256×256 으로 자르고 가장자리는 0으로 채움. 패치마다 지리 좌표 기록 | `build_ALL_NAIP_rgb_valid_256.py` |
| ⑤ 유효 영역 마스크 | 지역 경계 안이면서 전/후 영상이 모두 있는 곳만 1. 검은 무영상·경계 밖·패딩은 0 → 학습에서 제외 | 〃 |
| ⑥ 정답 생성 | 변화 코드를 대회 정의에 맞게 **직접 만든 규칙표(v8)** 로 변환. 증축 0/1, 벌목 0/1/255(판단 불가). 작은 객체를 지우거나 다듬지 않음 | `build_gt_1m_v8_STANDALONE.py`, `build_ALL_patch_gt_v8.py` |
| ⑦ 품질검사·목록 | 5종 파일(전 영상, 후 영상, 증축 정답, 벌목 정답, 유효 영역 마스크)의 짝, 크기, 값 범위를 자동 검사하고 전체 패치 목록(`FINAL_PATCH_INDEX.csv`) 생성 | `validate_final_dataset.py`, `build_final_manifest.py` |
| ⑧ 데이터 분할 | 인접 패치가 섞이지 않게 **지역(AOI) 단위**로 train / validation / test 를 나눔 (4-5) | `import_final_dataset.py` |

**v8 정답 규칙** (8번 고쳐서 확정. 1,569개 전이 전체 표: [`data_pipeline/v8_mapping_table.csv`](data_pipeline/v8_mapping_table.csv))
- **증축 = 1:** 2021 분류가 '건물(Structures)'이고, 2018 분류가 건물·도로·포장지(와 그 위를 덮은 나무)가 아니었던 전이 → 46종
- **벌목 = 1:** 2018 숲(Forest, Forested Other)이 벌채지·나지·잔디·건물·포장지·태양광 부지 등으로 확실히 바뀐 전이 → 23종
- **벌목 = 255 (판단 불가, 학습 제외):** 도로·농지·목초지·습지 변화, 도로·건물 위 수관 손실 등 애매한 전이 → 272종
- 숲 → 자연 천이 초지(Natural Succession Herbaceous) = 0

### 4-4. 구축 결과 (대회 때 만든 전체 데이터)
- 27개 지역, 약 10만 패치, 약 30GB
- 건물 변화 패치가 매우 적다 (학습 127개, 0.14%)

### 4-5. 학습 / 검증 / 시험 분할

| 구분 | 역할 | 대회 때 전체 데이터 | 이 저장소의 샘플 데이터 |
|---|---|---|---|
| **학습 (train)** | 모델 가중치 학습 | 23개 지역, 91,204 패치 (건물 127 / 벌목 5,338) | P52 지역, 46 패치 |
| **검증 (validation)** | 최고 에폭 선택, 후처리 값 튜닝 | 4개 지역(P22·P39·P43·P49), 16,869 패치 (건물 31 / 벌목 972) | P53 지역, 46 패치 |
| **시험 (test)** | 마지막 성능 평가에만 사용 (학습·튜닝에 전혀 쓰지 않음) | **대회 공식 시험셋** (한국 국립공원 위성영상, 정답 비공개, 대회 서버가 채점) | P51 지역, 44 패치 |

- 세 묶음은 **지역 단위**로 완전히 분리했다. 같은 지역의 인접 패치가 학습과 평가에 섞이면 점수가 부풀려지기 때문이다.
- 샘플 데이터 분할 명령: `python import_final_dataset.py --root sample_data/04_patches_256_final --out data/sample --val-aois P53 --test-aois P51`

### 4-6. 저장소에 넣은 샘플 데이터 (`sample_data/`)

**전체 데이터(약 30GB)는 용량 때문에 올리지 않았고, 같은 방법으로 다시 만든 샘플만 넣었다.**

| 지역 | 위치 (Warren County, VA) | 패치 | 건물 양성 | 벌목 양성 | 둘 다 |
|---|---|---|---|---|---|
| P51 | 38.993, -78.193 (주택 단지 조성) | 81 | 2 | 10 | 3 |
| P52 | 38.899, -78.110 (건물 + 벌목) | 81 | 0 | 29 | 4 |
| P53 | 38.891, -78.242 (산림 경계) | 81 | 3 | 23 | 2 |

- **방법은 대회 때와 같다.** ②~⑦ 단계는 대회 때 쓴 스크립트를 그대로 실행했다.
- 다른 점은 두 가지다.
  - 원천 자료 다운로드: 대회 때는 NOAA Data Access Viewer 에서 손으로 받았고, 샘플은 `00_download_sample_sources.py` 가 같은 NAIP 를 Microsoft Planetary Computer 에서 자동으로 받아 그때와 같은 폴더 구조로 놓는다.
  - 정답 규칙표 파일: 대회 때의 원본 파일이 지워져서, 기록해 둔 v8 규칙대로 다시 작성했다.
- 품질검사 결과: 3개 지역 243패치 모두 통과 (`FINAL_DATASET_QC.csv`)

---

## 5. 모델 설계

### 5-1. 왜 ChangerEx 인가

변화탐지 오픈소스 중 널리 쓰이는 **[Open-CD](https://github.com/likyoo/open-cd)** 에 구현된 모델들을 살펴보고 **ChangerEx** 를 골랐다. 근거 논문은 아래와 같다.

> S. Fang, K. Li, Z. Li, **"Changer: Feature Interaction is What You Need for Change Detection,"** *IEEE Transactions on Geoscience and Remote Sensing*, 2023. ([arXiv:2209.08290](https://arxiv.org/abs/2209.08290))

논문을 읽고 아래 이유로 선택했다.
1. **두 시점 특징의 상호작용:** 논문은 변화탐지가 다른 분할 문제와 달리 두 시점 특징을 서로 주고받는 것이 중요하다고 보고, 인코더 중간에서 특징을 **맞바꾸는(exchange)** 단순한 방법만으로 성능이 크게 오른다는 것을 보였다.
2. **파라미터가 늘지 않음:** 교환은 학습할 가중치가 없는 연산이라 모델이 커지지 않는다. GPU 가 GTX 1650(4GB) 한 대뿐이라 중요했다.
3. **성능 경쟁력:** S2Looking, LEVIR-CD 실험에서 구조는 단순하지만 경쟁력 있는 성능을 냈다.
4. **백본 교체가 쉬움:** 여러 백본에 일반화된다고 보여서, 국립공원 위성영상으로 학습된 **MiT-B2 인코더**(AIHub)를 쓸 수 있었다.

### 5-2. 구조

```mermaid
flowchart LR
  A[2018 전 영상] --> E1[MiT-B2 인코더]
  B[2021 후 영상] --> E2[MiT-B2 인코더<br/>가중치 공유]
  E1 <-->|얕은 단계: 공간 교환<br/>깊은 단계: 채널 교환| E2
  E1 --> F[FDAF<br/>두 시점 정렬·융합]
  E2 --> F
  F --> H[MixFFN 헤드<br/>1/4 해상도]
  H --> R[DetailRefiner<br/>원본 해상도 경계 복원]
  R --> O1[증축 sigmoid]
  R --> O2[벌목 sigmoid]
```

| 부분 | 내용 |
|---|---|
| 인코더 | 전/후 영상이 같은 MiT-B2 를 공유하는 샴 구조 |
| 특징 교환 | 얕은 단계는 공간 교환, 깊은 단계는 채널 교환 (ChangerEx) |
| 융합 | FDAF: 두 시점 특징을 정렬하고 합침 |
| 경계 보정 | **DetailRefiner (직접 추가):** 원본·1/2 해상도의 얕은 특징으로 경계를 원본 해상도로 복원 (형상 점수가 1화소 단위라서) |
| 출력 | 2채널, 각각 sigmoid (두 클래스가 겹칠 수 있으므로 softmax 를 쓰지 않음) |
| 초기 가중치 | AIHub 71363 국립공원 변화탐지 모델의 MiT-B2 인코더 (대회 영상과 비슷한 0.5m 위성영상으로 학습됨) |

**논문에서 바꾼 점**
- Changer 논문은 방향이 없는 변화를 다뤄서 두 시점 순서를 무작위로 바꾸는 증강을 쓴다. 이 과제는 **방향이 있는 변화**라서, 순서를 바꾼 쌍은 정답을 0으로 두어 방향을 배우게 했다.
- 채점 서버에서 Open-CD(mmcv) 설치가 어려워, 같은 구조를 **순수 PyTorch 로 다시 구현**했다 (AIHub 가중치 300/300개 정상 로드 확인).

---

## 6. 학습 전략과 후처리

**전처리·증강** (시험 영상의 특징을 흉내 냄)
- ImageNet 평균·표준편차 정규화
- 전 영상 위치를 1~4화소 어긋나게 (시차 흉내)
- 밝기·색을 전/후 따로 변경 (전/후 따로 밝기 조정된 시험 영상 흉내)
- 0.75~1.33배 확대·축소, 뒤집기·회전 (전/후 같이)

**학습**
- 손실: BCE + Dice. 유효 영역 밖(valid=0)은 두 클래스 모두, 벌목 255 는 벌목만 손실에서 제외
- AdamW, 워밍업 후 코사인 스케줄, EMA. 인코더 학습률은 헤드의 0.2배
- 건물 변화 패치가 적어서 **배치의 15~25% 를 건물 변화 패치로** 채움
- 검증(validation) 점수가 가장 좋은 에폭만 저장 (4~8 에폭 이후 과적합)
- 시간 예산(`--max-hours`)을 주면 에폭 수를 자동으로 맞춤. GTX 1650 한 대로 모델당 2~3시간

**후처리** (검증셋에서 대회 점수가 최대가 되는 값을 자동 탐색, `tune_postprocess.py`)
1. 확률 임계값과 이력(hysteresis) 임계값으로 변화 화소 선택
2. 작은 조각 삭제, 면적 기준으로 변화 유무 판정
3. 건물 내부 구멍 메우기
4. 폴리곤 변환, 검은 무영상 영역의 예측 삭제

**앙상블**
- 설정을 다르게 학습한 모델 4개(A~D) 평균 + 좌우·상하 뒤집기 TTA
- 학습 → 튜닝 → 제출 폴더 생성 → 로컬 채점을 밤새 자동으로 실행 (`overnight.py`)

---

## 7. 실험 결과

### 7-1. 검증(validation) 점수 — 직접 만든 검증셋, 대회 채점 방식

| 모델 | 검증 점수 |
|---|---|
| 모델 A | 0.4319 (에폭 8, 학습 중 간이 평가) |
| 모델 B / C / D | 0.4069 / 0.4131 / 0.4266 |
| 단일 모델 → **4모델 앙상블** (후처리 튜닝 기준) | 0.3990 → **0.4181** (+0.019) |

### 7-2. 시험(test) 점수 — 대회 공식 시험셋 (대회 서버 채점)

| 제출 | 점수 |
|---|---|
| 모델 A2 (단일 모델) | 정식 **0.3298** (디버그 0.5421) |
| 4모델 앙상블 (디버그 세트) | 디버그 0.5637 |
| 최종 제출: 4모델 앙상블 + 팀에서 찾은 면적 기준 | 정식 점수 기록 없음 (대회 종료) |
| 참고: 팀 최고 (팀원의 다른 모델) | 정식 0.387 |
| 참고: 공식 베이스라인 / 리더보드 1위 (9/30 기준) | 약 0.27 / 0.673 |

- 디버그 세트는 대회가 제공한 작은 확인용 시험 묶음이고, 정식 점수는 큰 비공개 시험셋으로 채점한다.

### 7-3. 샘플 데이터로 train / validation / test 전체 과정 확인

CPU 에서 아주 짧게(3에폭 × 20스텝) 학습해, 지역 단위로 나눈 세 묶음이 각각 제 역할을 하는지 확인했다.
학습량이 매우 적어 점수 자체보다는 **과정이 끝까지 동작하는지**를 보는 용도다. (실행 기록: [`docs/logs/`](docs/logs))

| 단계 | 사용한 묶음 | 결과 |
|---|---|---|
| 학습 | train (P52, 46 패치) | 3에폭 학습, 손실 2.207 → 2.126 |
| 최고 에폭 선택 | validation (P53, 46 패치) | 2에폭 모델 선택 (검증 0.4338) |
| 후처리 튜닝 | validation (P53) | 기본 0.1660 → 튜닝 0.4290 |
| 최종 평가 | **test (P51, 44 패치)** | **0.2268** (증축 0.2953 / 벌목 0.1583) |

- 검증 점수(0.43)보다 시험 점수(0.23)가 크게 낮다. 후처리 값을 검증셋에 맞춰 고르면 검증 점수가 실제보다 좋게 나온다는 뜻이고, 그래서 **학습·튜닝에 전혀 쓰지 않은 시험셋을 따로 두어야 한다.** 대회에서 디버그 점수와 정식 점수가 크게 달랐던 것과 같은 현상이다.

### 7-4. 예측 예시 (실제 학습 모델, 직접 만든 검증셋)

각 그림은 **[2018 전 | 2021 후 | 정답 | 예측]**. 빨강 = 새 건물, 초록 = 벌목.

| 새 건물 검출 성공 | 새 건물 검출 성공 |
|---|---|
| ![](docs/images/result_building_ok_1.png) | ![](docs/images/result_building_ok_2.png) |
| **일부만 검출** | **벌목 놓침 (실패 사례)** |
| ![](docs/images/result_partial.png) | ![](docs/images/result_tree_miss.png) |

---

## 8. 고찰: 한계

학습 시간을 늘려도 점수가 오르지 않았다 (4~8 에폭 이후 과적합). **한계는 모델이 아니라 데이터**였다.
1. **도메인 차이:** 대회 규정(상업 이용 가능 데이터만) 때문에 미국 항공사진으로 학습했는데, 시험은 한국 국립공원 위성영상이었다. 예를 들어 샘플의 2018 영상은 12월 촬영이라 낙엽이 져 있다.
2. **정답 오차:** 사람이 그린 정답이 아니라 토지피복 지도를 규칙으로 바꾼 정답이고, 1m 정답을 0.6m 로 늘려 경계가 계단처럼 거칠다. 새로 지은 집 일부가 정답에서 빠진 경우도 있다 (그림 1 첫 줄).
3. **건물 예시 부족:** 학습 데이터의 건물 변화 패치가 127개뿐이었다.
4. **검증셋과 시험셋의 차이:** 디버그 점수와 정식 점수 차이가 컸다. 시험 데이터와 비슷한 검증셋이 중요하다는 것을 확인했다.

---

## 9. 결론과 향후 계획

**결론**
- 학습 데이터가 없는 상황에서 상업적 이용이 가능한 공공데이터로 약 10만 패치의 변화탐지 데이터셋을 직접 구축했다.
- 데이터 구축 → 모델 구현 → 학습 → 후처리 튜닝 → 제출까지 이어지는 다중 클래스 변화 탐지 프레임워크를 완성했다.

**향후 계획 (캡스톤)**
- 캡스톤은 학업 목적이라 상업 라이선스 제약에서 비교적 자유롭다. 이번에 쓰지 못한 **연구용 고품질 데이터**를 직접 모아 데이터셋을 다시 만들고, 학습 방법(사전학습, 증강, 샘플링, 앙상블)을 바꿔 가며 성능을 높여 볼 계획이다.

**후보 데이터 (연구·학술용, 이번 대회에서는 라이선스 때문에 못 씀)**

| 데이터 | 내용 | 쓸모 |
|---|---|---|
| 국토위성 건물 변화탐지 데이터셋 | 한국 국토위성(CAS500-1) 0.5m, 건물 변화 쌍 | **한국 위성영상 + 건물 변화.** 시험 데이터와 가장 비슷함 (CC BY-NC, 신청 필요) |
| AIHub 491 항공영상 도시건물 변화탐지 | 서울 항공 비교쌍 약 5만 장, 신축/소멸/갱신 폴리곤 | 한국 건물 신축 예시 (축소해서 사용) |
| AIHub 71363 국립공원 변화탐지 모니터링 | 국립공원 Skysat 0.5m / 드론, 건물·산림·벌목지 라벨 | 국립공원 영상 그 자체. 가짜 변화 쌍 합성에 활용 |
| S2Looking | 위성 0.5~0.8m, 농촌 지역, 5,000쌍, **신축과 철거를 따로 라벨** | 방향이 있는 건물 변화 학습 |
| SECOND | 0.5~3m, 4,662쌍, 나무·저식생·건물 등 **분류별 변화** 라벨 | 건물과 나무 변화를 동시에 학습 |
| LEVIR-CD / WHU-CD | 0.5m / 0.3m, 건물 변화 | 건물 변화 사전학습 |
| Hi-UCD | 0.1m 항공, 9개 분류 변화 (건물, 숲 포함) | 분류별 변화, 고해상도 |
| HRSCD | 프랑스 0.5m 항공, 토지피복 + 변화 지도 (CC BY-NC-SA) | 대규모 토지피복 변화 |

---

## 10. 실행 방법

### 10-1. 설치 (Python 3.11 이상)
```bash
# PyTorch 는 GPU 에 맞는 명령으로 먼저 설치 (https://pytorch.org). CPU 만 있으면:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt        # 학습·추론
pip install -r requirements-data.txt   # 데이터 구축
python check_env.py
```

### 10-2. 학습 데이터 다시 만들기 (선택, 약 5분, 인터넷 필요)
`sample_data/` 에 이미 결과가 들어 있다. 직접 다시 만들려면:
```bash
cd data_pipeline
python 00_download_sample_sources.py --base ../sample_build              # NAIP + 변화 지도 내려받기
python build_ALL_NAIP_rgb_valid_256.py --base ../sample_build --p-start 51 --p-end 53   # 재투영 + 패치 + valid
python build_ALL_patch_gt_v8.py --base ../sample_build                   # v8 규칙으로 정답 생성
python validate_final_dataset.py --base ../sample_build --deep-rgb       # 품질검사
python build_final_manifest.py --base ../sample_build                    # 패치 목록
cd ..
```

### 10-3. 분할 → 학습 → 튜닝 → 제출 폴더 → 시험셋 채점
```bash
python import_final_dataset.py --root sample_data/04_patches_256_final --out data/sample --val-aois P53 --test-aois P51
python train.py --data data/sample --out runs/sample --backbone mit_b2 --no-pretrained --batch 2 --epochs 3 --steps-per-epoch 20 --workers 0
python tune_postprocess.py --data data/sample --ckpt runs/sample/best.pt --out runs/sample/pp.json        # 검증셋으로 튜닝
python export_submission.py --ckpt runs/sample/best.pt --post runs/sample/pp.json --out submit/sample
python run_local_test.py --submission submit/sample --data data/sample --split test                      # 시험셋 채점
python visualize_preds.py --data data/sample --ckpt runs/sample/best.pt --out viz/sample --split test --n 6
```
- AIHub 가중치가 있으면 `--no-pretrained` 대신 `--encoder-init <latest.pth 경로>` 를 쓴다 (대회 때 설정, 11장).
- 대회 때의 실제 명령(GTX 1650, 전체 데이터)은 [docs/대회당시_실행가이드.md](docs/대회당시_실행가이드.md) 에 있다.
- 위 명령을 실제로 실행한 기록: [`docs/logs/`](docs/logs)

---

## 11. 사전학습 가중치와 학습된 모델

### 11-1. AIHub 가중치 (`latest.pth`) — 저장소에 넣지 않은 이유와 받는 법

**넣지 않은 이유:** AIHub 이용약관은 받은 데이터·모델을 **승인 없이 제3자에게 제공하거나 재배포하는 것을 금지**하고, **해외 반출(해외 클라우드 업로드 포함)도 별도 합의가 필요**하다. 공개 GitHub 저장소에 올리면 이를 어기게 된다.

**받는 법**
1. [AIHub](https://aihub.or.kr) 에 회원가입하고 로그인한다.
2. 「AI기반 국립공원 변화탐지 모니터링 플랫폼 구축」 데이터 페이지로 간다: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71363
3. **다운로드 신청**을 하고(활용 목적 작성), 승인되면 파일 목록에서 **AI 모델** 폴더를 받는다. (AIHub 안내에 따라 웹 또는 전용 다운로드 프로그램 사용)
4. 압축을 풀면 위성(Skysat)용 모델이 `AI모델/2.학습모델파일/conf_ss/latest.pth` 에 있다.
5. 학습할 때 경로를 넣는다:
   ```bash
   python train.py --data data/sample --out runs/A --backbone mit_b2 --encoder-init "<경로>/conf_ss/latest.pth"
   ```
   시작할 때 `인코더 텐서 300/300 개 불러옴` 이 나오면 정상이다. 인코더만 따로 뽑으려면 `data_pipeline/extract_aihub_mit_b2_backbone.py --input <latest.pth>` 를 쓴다.

### 11-2. 학습된 모델 가중치 — 넣지 않은 이유
1. **AIHub 가중치에서 출발한 파생 모델**이라 위 약관(재배포 금지)이 그대로 적용될 수 있다.
2. **용량:** 모델 하나가 약 100MB, 앙상블 4개는 약 400MB 로, GitHub 의 파일당 100MB 제한을 넘는다.
3. 학습 코드와 데이터 구축 코드가 모두 있어 **같은 방법으로 다시 만들 수 있다** (10장).

---

## 12. 폴더 구조

```
├── README.md                  이 보고서
├── LICENSE                    Apache-2.0
├── THIRD_PARTY_NOTICES.md     외부 자료 출처·라이선스
├── data_pipeline/             학습 데이터 구축 (직접 작성)
│   ├── 00_download_sample_sources.py      샘플 원천 자료 자동 다운로드
│   ├── build_ALL_NAIP_rgb_valid_256.py    재투영 + 256 패치 + valid_mask
│   ├── build_gt_1m_v8_STANDALONE.py       v8 정답 규칙표
│   ├── build_ALL_patch_gt_v8.py           변화 코드 → 정답 패치
│   ├── validate_final_dataset.py          품질검사
│   ├── build_final_manifest.py            패치 목록·통계
│   ├── extract_aihub_mit_b2_backbone.py   AIHub 가중치에서 인코더만 추출
│   ├── v8_mapping_table.csv               규칙표 전체 (1,569 전이)
│   └── lulcc_visualization_crosswalk-2024-edition.csv   USGS 변화 코드표 (원본)
├── sample_data/04_patches_256_final/      같은 방법으로 만든 샘플 (3지역, 243패치)
├── knps/                      모델·데이터·채점·후처리 모듈
│   ├── models.py              ChangerEx + MiT-B2 (+ DetailRefiner) 재구현
│   ├── data.py                데이터 로더, 샘플링, 증강
│   ├── metric.py              대회 채점 방식 재구현
│   └── postprocess.py, polygons.py, tuning.py, infer.py ...
├── import_final_dataset.py    패치 목록 → train/val/test 분할
├── train.py                   학습
├── tune_postprocess.py        후처리 자동 튜닝 (검증셋)
├── export_submission.py       제출 폴더(노트북 + 가중치) 생성
├── run_local_test.py          제출 노트북을 로컬에서 실행·채점 (검증셋/시험셋)
├── overnight.py               여러 모델 학습 → 앙상블 → 제출까지 자동 실행
├── visualize_preds.py         예측 시각화
└── docs/                      대회 정보, 대회 당시 실행 가이드, 그림, 실행 기록
```

---

## 13. 참고 문헌과 출처

**논문**
1. S. Fang, K. Li, Z. Li, "Changer: Feature Interaction is What You Need for Change Detection," IEEE TGRS, 2023. https://arxiv.org/abs/2209.08290
2. E. Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," NeurIPS, 2021. https://arxiv.org/abs/2105.15203

**코드 (설계 참고)**
3. Open-CD (Apache-2.0): https://github.com/likyoo/open-cd
4. MMSegmentation (Apache-2.0): https://github.com/open-mmlab/mmsegmentation

**데이터**
5. NAIP (USDA, 퍼블릭 도메인): NOAA Data Access Viewer https://coast.noaa.gov/dataviewer/ , Microsoft Planetary Computer https://planetarycomputer.microsoft.com/dataset/naip
6. Chesapeake Bay Program, 2025, Chesapeake Bay Land Use/Land Cover (LULC) Database 2024 Edition: U.S. Geological Survey data release, https://doi.org/10.5066/P14BEBRC

**사전학습 가중치**
7. AIHub 71363 AI기반 국립공원 변화탐지 모니터링: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71363

**대회**
8. 2026 국립공원 위성 모니터링 AI 챌린지: https://aifactory.space/ko/competitions/9306

**향후 계획의 후보 데이터**
9. LEVIR-CD https://justchenhao.github.io/LEVIR/ · S2Looking https://github.com/S2Looking/Dataset · SECOND https://captain-whu.github.io/SCD/ · WHU-CD https://gpcv.whu.edu.cn/data/building_dataset.html · Hi-UCD https://github.com/Daisy-7/Hi-UCD-S · HRSCD https://rcdaudt.github.io/hrscd/ · 국토위성 건물 변화탐지 https://www.gaidas-geodata.org/journal/view.php?doi=10.22761%2FGD.2025.0010 · AIHub 491 https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=491

---

## 14. 라이선스

이 저장소의 코드는 **Apache License 2.0** 으로 공개한다 ([LICENSE](LICENSE)). Copyright 2026 유창선.
외부 데이터·가중치·참고 코드는 각자의 라이선스를 따른다 ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
