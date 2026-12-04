# 나는솔로 가명–캐릭터성 연관성 분석 (문콘자 3조)

나는솔로는 출연자를 실명 대신 고정된 가명(영수, 옥순, 광수 …)으로 부릅니다. 이 프로젝트는 **같은 가명을 쓴 출연자들이 기수가 달라도 시청자에게 비슷하게 평가되는지**를 유튜브 댓글로 검정합니다.

- 대상: 24기, 26~33기(9개 기수)의 공식 유튜브 영상 댓글. 25기는 댓글이 727개뿐이라 제외했습니다.
- 규모: 수집 170,588개 → 전처리 후 163,478개 → 특정 출연자 한 명을 가리키는 분석 대상 69,209개.
- 분석 단위: (가명, 기수) 칸. 기본 가명 12개 × 9개 기수 = 108칸 중 댓글이 부족한 2칸을 뺀 106칸.

| 가설 | 내용 | 방법 | 결과 |
|---|---|---|---|
| 가설 1 | 같은 가명은 긍정/부정 평가가 비슷하다 | 감성 판정기 → 칸별 순감성(NSS) → 가명 ICC + 순열검정 | ICC 0.002, p 0.447 (근거 없음) |
| 가설 2 | 같은 가명은 비슷한 키워드로 묘사된다 | 형태소 분석 → TF-IDF 코사인 유사도 + 순열검정 | p 0.137 (근거 없음) |
| 가설 3 | 같은 가명은 비슷한 성격 태그를 받는다 | 태그 판정기 → 칸별 태그 비율 → 태그별 ICC, 프로필 유사도 | 모든 태그 ICC 0.00~0.02, p ≥ 0.37 (근거 없음) |

보충 분석으로 "옥순은 원래 ~" 같은 **가명 자체를 일반화하는 댓글**을 따로 뽑아 보았습니다(208개, 전체의 0.13%). 가명 고정관념은 일부 댓글에 존재하지만, 실제 평가는 가명이 아니라 그 기수의 사람을 따라간다는 것이 결론입니다.

## 폴더 구조

```
.
├── config/pseudonyms.csv        기수별 가명표와 성별
├── config.example.json          유튜브 API 키 예시 (복사해서 config.json으로 사용)
├── processed/                   전처리 요약 (기수별 단계별 댓글 수, 가명×기수 댓글 수, 분석 대상 댓글의 좋아요 수)
├── labeling/                    사람 라벨링(정답 세트)과 판정기 결과
│   ├── goldset_master.csv       정답 세트 3,000개의 문항 정보 (마스킹된 댓글)
│   ├── goldset_final.csv        확정 정답 2,922개
│   ├── labeler_*.csv, pilot2/, pilot3/, main2/   감성 라벨링 시트 (파일럿 1~3차, 본 라벨링)
│   ├── judge/                   감성 판정기: 학습 분할, 모델별 예측·확률, 평가 리포트, 전체 댓글 라벨
│   ├── llm_test/                LLM 판정기 소규모 시험 결과 (최종 판정기로는 쓰지 않음)
│   └── tags/                    속성 태그: 후보 탐색, 라벨링 시트, 일치도, 태그 판정기 결과
└── analysis/
    ├── h1/                      가설 1 결과 (칸별 NSS, 리포트, 히트맵)
    ├── h2/                      가설 2 결과 (가명별 키워드, 리포트)
    ├── h3/                      가설 3 결과 (칸별 태그 비율, 리포트)
    └── meta/                    가명 일반화·비교 댓글 추출과 코딩
```

## 사용한 데이터

| 데이터 | 이 레포에 포함? | 설명 |
|---|---|---|
| 유튜브 댓글 원본 (`나는솔로{N}기.csv`) | 아니요 | 작성자 닉네임·ID·채널 주소가 들어 있어 공개하지 않습니다. 아래 1단계로 다시 수집할 수 있습니다. |
| 전처리된 전체 댓글 (`processed/comments_clean.csv`, 약 98MB) | 아니요 | 작성자 정보는 없지만 댓글 원문 전체라 공개하지 않습니다. |
| 정답 세트와 라벨링 시트 | 예 | 출연자 가명을 `[출연자]`로 가린 댓글, 라벨러 번호별 판단. 라벨러는 번호(1~6, A/B)로만 표시합니다. |
| 전체 댓글 판정 결과 (`labeling/judge/corpus_labels.csv`, `labeling/tags/judge/corpus_tags.csv`) | 예 | 댓글 본문 없이 댓글 키, 가명, 기수, 라벨과 확률만 담았습니다. |
| 분석 결과 (`analysis/`) | 예 | 리포트, 칸별 집계, 히트맵 |
| 미세조정한 모델 가중치 | 아니요 | 용량(약 2.4GB) 때문에 제외했습니다. 아래 명령으로 다시 학습할 수 있습니다. |

사전학습 모델(Hugging Face):
- `beomi/KcELECTRA-base-v2022` — 한국어 댓글로 사전학습한 인코더
- `searle-j/kote_for_easygoing_people` — 한국어 온라인 댓글 감정 44종 분류 모델(KOTE)

## 환경 설정

Python 3.13에서 실행했습니다. 모델 학습은 Apple Silicon(MPS)에서 했으며, CUDA나 CPU에서도 돌아가지만 CPU는 느립니다.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

사전학습 모델은 `models/` 아래에 받습니다(학습 단계에서만 필요).

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('beomi/KcELECTRA-base-v2022', local_dir='models/KcELECTRA-base-v2022'); d('searle-j/kote_for_easygoing_people', local_dir='models/kote_for_easygoing_people')"
```

## 실행 방법

모든 스크립트는 레포 최상위 폴더에서 실행합니다. 각 스크립트 맨 위 주석에 입력·출력·설계가 자세히 적혀 있습니다.

### A. 이 레포의 데이터만으로 바로 다시 돌려 볼 수 있는 단계

| 단계 | 명령 | 결과 |
|---|---|---|
| 감성 라벨링 일치도 (1차 파일럿) | `.venv/bin/python compute_kappa.py` | `labeling/pilot_report.txt` |
| 감성 라벨링 일치도 (본 라벨링, κ 0.659) | `.venv/bin/python compute_kappa.py --stage 본라벨링` | `labeling/main2/main2_report.txt` |
| 정답 세트 확정 (2,922개) | `.venv/bin/python build_goldset.py` | `labeling/goldset_final.csv` |
| 감성 판정기 평가 (시험 962개, macro-F1 0.692) | `.venv/bin/python eval_judge.py --pred labeling/judge/pred_ens6b.csv --ids labeling/judge/split_v2.csv --ids-group holdout` | 콘솔 |
| 태그 교정 파일럿·본 라벨링 일치도 | `.venv/bin/python compute_tag_kappa.py`, `.venv/bin/python compute_tag_main.py` | `labeling/tags/*_report.txt` |
| 가설 1 (ICC, 순열검정, 보정) | `.venv/bin/python h1_analysis.py` (몇 분 걸림) | `analysis/h1/h1_report.txt`, `h1_cells.csv` |
| 가설 1 보충 (반분 신뢰도, 검정력) | `.venv/bin/python h1_extra.py` | `analysis/h1/h1_extra_report.txt` |
| 가설 1 히트맵 | `python3 make_heatmap_png.py` (macOS `qlmanage` 사용) | `analysis/h1/nss_heatmap_*.png` |
| 가설 3 | `.venv/bin/python h3_analysis.py` | `analysis/h3/h3_report.txt` |

### B. 전체 파이프라인 (댓글을 다시 수집해야 하는 단계)

1. **댓글 수집** — `config.example.json`을 `config.json`으로 복사하고 본인의 YouTube Data API v3 키를 넣은 뒤 `python3 youtube_comment_crawler.py`(GUI)로 기수별 재생목록 댓글을 `나는솔로{N}기.csv`로 저장합니다. 영상 삭제·댓글 변화 때문에 수집 결과가 우리 데이터와 정확히 같지는 않을 수 있습니다.
2. **전처리** — `python3 preprocess.py`: 중복·URL·짧은 댓글·도배 제거, 가명 탐지(답글은 원댓글의 가명 상속), 작성자 정보 제거, 가명을 `[출연자]`로 가림 → `processed/comments_clean.csv`.
3. **정답 세트 표본 추출** — `python3 sample_goldset.py`: (가명, 기수) 칸마다 15개를 먼저 배정하고 나머지는 칸 크기의 제곱근에 비례해 3,000개 추출, 한 영상에서 최대 15개.
4. **라벨링 시트 만들기** — `build_pilot2.py`, `build_pilot3.py`, `build_recheck.py`, `build_main2.py`(감성), `build_tag_sheets.py`(속성 태그). 라벨러가 돌려준 시트로 위 A의 일치도 스크립트를 돌립니다.
5. **감성 판정기 학습** — `build_judge_inputs.py` → `kote_baseline.py`(기준선) → `run_seeds.sh` / `run_final.sh`(`finetune_v2.py`로 KcELECTRA·KOTE × 시드 3개 = 6개 모델 학습) → `ensemble_eval.py`(앙상블 평가).
6. **전체 댓글 판정** — `build_corpus_items.py`(분석 대상 69,209개) → `run_final.sh`가 전체 댓글 확률 저장 → `make_corpus_labels.py --names kcelectra_v2 kote_init kcelectra_v2_s2 kote_init_s2 kcelectra_v2_s3 kote_init_s3` → `labeling/judge/corpus_labels.csv`.
7. **가설 2** — `h2_tokenize.py`(kiwipiepy 형태소 분석) → `h2_analysis.py`.
8. **속성 태그 판정기** — `tag_classifier.py`(KcELECTRA 다중 라벨, 5겹 교차검증) → `labeling/tags/judge/corpus_tags.csv` → 가설 3.
9. **가명 일반화 댓글** — `extract_alias_meta.py`(정규식 후보 추출) → `analysis/meta/code_alias_meta.py`(코딩 결과 반영).

## 참고

- `labeling/llm_test/`와 `analysis/meta/`의 1차 분류는 Claude(LLM)를 보조로 썼습니다. LLM 라벨은 정답으로 쓰지 않았고, 최종 감성·태그 판정기는 무료 오픈소스 모델(KcELECTRA, KOTE)을 미세조정해 만들었습니다.
- 일부 합격 기준(판정기 macro-F1 0.75 → 사람 수준의 90%인 0.68)은 결과를 본 뒤 조정했습니다. 자세한 내용은 최종 보고서에 밝혔습니다.
- API 키 등 비밀 정보는 레포에 포함하지 않습니다(`config.json`은 `.gitignore`에 있음).
