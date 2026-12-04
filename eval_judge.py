# -*- coding: utf-8 -*-
"""
LLM 판정기 평가
===============
모델의 라벨을 정답 세트와 비교해 계획서 5장의 지표를 계산한다.

입력 : 예측 CSV (열: 문항ID, LLM라벨)  +  labeling/goldset_final.csv
출력 : 콘솔과 --out 리포트 파일

실행 : python eval_judge.py --pred 예측.csv                  전체 예측 문항 중 정답이 있는 것
        python eval_judge.py --pred 예측.csv --set dev         dev 세트만
        python eval_judge.py --pred 예측.csv --set test        test 세트만
        python eval_judge.py --pred 예측.csv --out 리포트.txt

지표 (계획서 5장)
  - 감성 4분류 macro-F1 (합격 0.75 이상), 라벨별 정밀도·재현율, 혼동행렬
  - 사람-LLM Cohen's κ (합격: 사람-사람 κ의 90% 이상)
  - 가명별·기수별 macro-F1 (표본 30개 이상인 층만)
  - 정답이 확정되지 않은 문항, 예측이 없거나 허용되지 않는 라벨인 문항은 계산에서 빼고 개수를 보고한다.
"""

import argparse
import csv
import os
import random
import re
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABELS = ["긍정", "부정", "중립", "해당없음"]
HUMAN_KAPPA = 0.659          # 본라벨링 이중 300개 사람-사람 κ (2026-12 확정)
KAPPA_RATIO = 0.9
F1_TARGET = 0.68          # 계획서 개정안: 사람-사람 macro-F1 0.757의 90% (원래 제안 0.75, 팀 수락 전)
F1_ORIGINAL = 0.75
MIN_STRATUM = 30
ROUNDS = 2000
SEED = 20261108


def norm(v):
    v = re.sub(r"\s+", "", v or "")
    return v if v in LABELS else ""


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in LABELS) / n / n
    return None if pe >= 1 else (po - pe) / (1 - pe)


def prf(pairs, label):
    """pairs = [(정답, 예측)]. 라벨 하나의 정밀도·재현율·F1."""
    tp = sum(g == label and p == label for g, p in pairs)
    fp = sum(g != label and p == label for g, p in pairs)
    fn = sum(g == label and p != label for g, p in pairs)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return pr, rc, f1


def macro_f1(pairs):
    present = [l for l in LABELS if any(g == l for g, _ in pairs)]
    return sum(prf(pairs, l)[2] for l in present) / len(present) if present else None


def bootstrap(pairs, fn, rounds=ROUNDS):
    rng = random.Random(SEED)
    n, vals = len(pairs), []
    for _ in range(rounds):
        v = fn([pairs[rng.randrange(n)] for _ in range(n)])
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description="LLM 판정기 평가")
    ap.add_argument("--pred", required=True, help="예측 CSV (문항ID, LLM라벨)")
    ap.add_argument("--set", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--gold", default=os.path.join(BASE_DIR, "labeling", "goldset_final.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--ids", default=None, help="이 CSV(열: 문항ID)에 있는 문항만 평가 (예: 새 holdout 분할)")
    ap.add_argument("--ids-group", default=None, help="--ids 파일의 '구분' 열이 이 값인 문항만 평가")
    args = ap.parse_args()
    only = None
    if args.ids:
        only = {r["문항ID"] for r in read(args.ids) if not args.ids_group or r.get("구분") == args.ids_group}

    gold = {r["문항ID"]: r for r in read(args.gold)}
    preds_raw = read(args.pred)
    col = "LLM라벨" if "LLM라벨" in preds_raw[0] else [c for c in preds_raw[0] if c != "문항ID"][0]
    pred = {r["문항ID"]: norm(r[col]) for r in preds_raw}

    lines = []
    out = lines.append
    rows, stat = [], Counter()
    for i, p in pred.items():
        g = gold.get(i)
        if only is not None and i not in only:
            stat["지정한 문항 밖"] += 1
        elif g is None:
            stat["정답 미확정 또는 정답 세트 밖"] += 1
        elif args.set != "all" and g["세트"] != args.set:
            stat["다른 세트"] += 1
        elif not p:
            stat["허용되지 않는 예측 라벨"] += 1
        else:
            rows.append((g, p))
    pairs = [(g["최종라벨"], p) for g, p in rows]
    out(f"== LLM 판정기 평가: {os.path.basename(args.pred)} ({args.set}) ==")
    out(f"평가 문항 {len(pairs)}개  (제외: " + ", ".join(f"{k} {v}" for k, v in stat.items()) + ")" if stat else f"평가 문항 {len(pairs)}개")
    if not pairs:
        print("\n".join(lines))
        return

    acc = sum(g == p for g, p in pairs) / len(pairs)
    mf = macro_f1(pairs)
    mf_ci = bootstrap(pairs, macro_f1)
    k = kappa(pairs)
    k_ci = bootstrap(pairs, kappa)
    out("")
    out("[전체]")
    out(f"  macro-F1 = {mf:.3f}  (95% 신뢰구간 {mf_ci[0]:.3f} ~ {mf_ci[1]:.3f})   합격 기준 {F1_TARGET}(개정안) 이상 -> {'통과' if mf >= F1_TARGET else '미달'}, 원래 기준 {F1_ORIGINAL} -> {'통과' if mf >= F1_ORIGINAL else '미달'}")
    need = HUMAN_KAPPA * KAPPA_RATIO
    out(f"  사람-LLM κ = {k:.3f}  (95% 신뢰구간 {k_ci[0]:.3f} ~ {k_ci[1]:.3f})   합격 기준 사람-사람 κ {HUMAN_KAPPA} x {KAPPA_RATIO} = {need:.3f} 이상 -> {'통과' if k >= need else '미달'}")
    out(f"  정확도 = {acc:.3f}")

    out("")
    out("[라벨별] 정밀도 / 재현율 / F1 / 정답 수")
    cg = Counter(g for g, _ in pairs)
    for l in LABELS:
        pr, rc, f1 = prf(pairs, l)
        out(f"  {l:<6} {pr:.3f} / {rc:.3f} / {f1:.3f} / {cg[l]}개")

    cnt = Counter(pairs)
    out("")
    out("[혼동행렬] 행 = 정답, 열 = LLM")
    out("  " + "".join(f"{x:>8}" for x in [""] + LABELS))
    for a in LABELS:
        out("  " + f"{a:>8}" + "".join(f"{cnt[(a, b)]:>8}" for b in LABELS))

    for name, key in (("가명별", "가명"), ("기수별", "기수")):
        by = defaultdict(list)
        for g, p in rows:
            by[g[key]].append((g["최종라벨"], p))
        out("")
        out(f"[{name} macro-F1] 표본 {MIN_STRATUM}개 이상인 층만")
        shown = [(s, len(v), macro_f1(v), kappa(v)) for s, v in sorted(by.items()) if len(v) >= MIN_STRATUM]
        for s, n, f1, kk in shown:
            out(f"  {s}: macro-F1 {f1:.3f}, κ {kk:.3f}, {n}개" if kk is not None else f"  {s}: macro-F1 {f1:.3f}, {n}개")
        if shown:
            f1s = [x[2] for x in shown]
            out(f"  범위 {min(f1s):.3f} ~ {max(f1s):.3f} (층 사이 차이 {max(f1s) - min(f1s):.3f})")

    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"\n리포트 저장: {args.out}")


if __name__ == "__main__":
    main()
