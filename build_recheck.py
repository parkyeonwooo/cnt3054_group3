# -*- coding: utf-8 -*-
"""
파일럿 마스킹 재확인 시트 만들기
===============================

새 마스킹([출연자]=라벨 대상, [다른출연자]=다른 출연자)으로 바뀐 파일럿 문항(1~3차 41개)을
라벨러 A, B가 각자 다시 라벨링하는 시트를 만든다. 기존 라벨은 보이지 않게 한다.

입력 : labeling/pilot_mask_recheck.csv   (문항ID, 새 마스킹 댓글·원댓글 등. 배포하지 않음)
출력 : labeling/pilot_recheck/labeler_A_recheck.csv, labeler_B_recheck.csv   (같은 문항, 순서만 다름)
실행 : python build_recheck.py
"""
import csv
import os
import random

csv.field_size_limit(10 ** 9)
BASE = os.path.dirname(os.path.abspath(__file__))
LABEL_DIR = os.path.join(BASE, "labeling")
OUT = os.path.join(LABEL_DIR, "pilot_recheck")
SEED = 20261108 + 6
COLS = ["문항ID", "단계", "댓글", "원댓글(답글인 경우)", "감성", "속성태그", "메모"]

with open(os.path.join(LABEL_DIR, "pilot_mask_recheck.csv"), encoding="utf-8-sig", newline="") as f:
    items = list(csv.DictReader(f))
rng = random.Random(SEED)
os.makedirs(OUT, exist_ok=True)
for name in ("A", "B"):
    order = items[:]
    rng.shuffle(order)
    with open(os.path.join(OUT, f"labeler_{name}_recheck.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in order:
            w.writerow([r["문항ID"], "마스킹재확인", r["댓글(새 마스킹)"], r["원댓글(새 마스킹)"], "", "", ""])
print(f"재확인 시트 {len(items)}개 x 2 -> {OUT}")
