# -*- coding: utf-8 -*-
"""
전체 분석 대상 댓글 입력 만들기
================================
processed/comments_clean.csv에서 가명이 특정된 댓글(댓글 안에 가명 한 개, 또는 답글이 원댓글의 가명을 상속)만 골라
정답 세트와 같은 방식으로 마스킹한 입력을 만든다 (대상 가명 = [출연자], 같은 기수의 다른 가명 = [다른출연자]).

입력 : processed/comments_clean.csv, config/pseudonyms.csv
출력 : labeling/judge/corpus_items.jsonl   {"id": "영상ID|댓글ID", "comment", "parent", "season", "alias", "source"}

실행 : .venv/bin/python build_corpus_items.py

제외: 가명이 둘 이상 언급된 댓글(복수), 가명 언급이 없는 댓글(없음), 다른 기수 언급 표시가 된 댓글.
확인: 정답 세트 3,000개에서 같은 함수로 마스킹을 다시 만들어 마스터 파일과 완전히 일치했다.
"""
import csv, json, os
from collections import Counter
from mask_target import load_aliases, mask_for_target

csv.field_size_limit(10 ** 9)
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "labeling", "judge", "corpus_items.jsonl")


def main():
    al = load_aliases()
    n = Counter()
    with open(os.path.join(BASE, "processed", "comments_clean.csv"), encoding="utf-8-sig", newline="") as f, \
            open(OUT, "w", encoding="utf-8") as out:
        for r in csv.DictReader(f):
            if r["가명출처"] not in ("댓글내", "원댓글상속") or not r["가명"]:
                n["제외: 가명 미특정/복수"] += 1
                continue
            if r["다른기수언급"] not in ("", "0"):
                n["제외: 다른 기수 언급"] += 1
                continue
            season, alias = int(r["기수"]), r["가명"]
            comment = mask_for_target(r["댓글내용"], alias, al[season])
            parent = mask_for_target(r["원댓글내용"], alias, al[season]) if r["원댓글내용"] else ""
            out.write(json.dumps({"id": f"{r['영상ID']}|{r['댓글ID']}", "comment": comment, "parent": parent,
                                  "season": season, "alias": alias, "source": r["가명출처"]}, ensure_ascii=False) + "\n")
            n["포함"] += 1
    print(dict(n), "->", OUT)


if __name__ == "__main__":
    main()
