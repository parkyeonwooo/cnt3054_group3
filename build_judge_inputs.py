# -*- coding: utf-8 -*-
"""
LLM 판정기 입력 파일 만들기
===========================
정답 세트의 문항을 dev / test로 나눠, 모델에게 줄 입력(JSONL)을 만든다.

입력 : labeling/goldset_master.csv   (세트, 마스킹된 댓글·원댓글)
출력 : labeling/judge/dev_items.jsonl, test_items.jsonl
        한 줄 = {"id", "comment", "parent"}  (정답 라벨·가명·기수는 넣지 않는다)

실행 : python build_judge_inputs.py

설계
  - 댓글은 대상 가명이 [출연자], 같은 기수의 다른 가명이 [다른출연자]로 가려진 텍스트다.
  - 정답 라벨이 확정되지 않은 문항도 입력에는 포함한다. 평가(eval_judge.py)에서 빠진다.
  - 계획서 5장: few-shot 예시는 dev에서만 고르고, test는 프롬프트에 넣지 않는다.
"""

import csv
import json
import os

csv.field_size_limit(10 ** 9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(BASE_DIR, "labeling")
OUT = os.path.join(L, "judge")


def main():
    with open(os.path.join(L, "goldset_master.csv"), encoding="utf-8-sig", newline="") as f:
        master = list(csv.DictReader(f))
    os.makedirs(OUT, exist_ok=True)
    counts = {}
    for split in ("dev", "test"):
        rows = sorted((r for r in master if r["세트"] == split), key=lambda r: r["문항ID"])
        with open(os.path.join(OUT, f"{split}_items.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"id": r["문항ID"], "comment": r["텍스트_마스킹"],
                                    "parent": r["원댓글_마스킹"]}, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
    print(f"입력 파일 -> {OUT}  {counts}")


if __name__ == "__main__":
    main()
