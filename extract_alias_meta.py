# -*- coding: utf-8 -*-
"""
가명 비교·일반화 댓글 추출 (메타 인식 분석, 탐색)
================================================
시청자가 가명을 한 출연자가 아니라 "기수를 넘는 범주"로 말하는 댓글을 찾는다.
예) "역대 옥순 중에", "옥순들", "옥순은 원래", "순자 특:", "매 기수 상철", "옥순 이름값"
입력 : processed/comments_clean.csv (전체 163,478개, 다른 기수 언급·복수 가명 댓글 포함)
출력 : analysis/meta/alias_meta_candidates.csv
실행 : python3 extract_alias_meta.py
규칙: 역대·가명들·매기수·특/공식·이름값, 그리고 같은 가명을 서로 다른 기수 번호로 두 번 이상 부른 댓글.
주의 : 규칙 기반 후보 추출이다. 실제 해당 여부는 사람이 읽고 코딩한다.
"""
import csv, os, re
from collections import Counter
csv.field_size_limit(10 ** 9)
BASE = os.path.dirname(os.path.abspath(__file__))
A = ["영수", "영호", "영식", "영철", "광수", "상철", "영숙", "정숙", "순자", "영자", "옥순", "현숙", "경수", "정희"]
AL = "(?:" + "|".join(x + ("(?!증)" if x == "영수" else "") for x in A) + ")"
P = {
    "역대": rf"(역대|지금까지|여태껏|이때까지|그동안|전\s*기수)\s*(의\s*)?{AL}",
    "가명들": rf"{AL}(이)?들(?![어었으려고킨켜킬])",
    "매기수": rf"(매\s*기수|기수마다|매\s*기|모든\s*기수|다른\s*기수)\s*(의\s*)?\S{{0,4}}{AL}",
    "특·공식": rf"{AL}(이)?\s*(특[:\s.,]|특징|저주|공식|법칙|계보|라인|DNA|공통점|국룰|전통|징크스)",
    "이름값·답다": rf"{AL}(이)?\s*(이름값|이름\s*값|답다|답게|스럽|스러운|이라는\s*(이름|타이틀)|이름이|라는\s*이름)",
}
RX = {k: re.compile(v) for k, v in P.items()}
out = open(os.path.join(BASE, "analysis", "meta", "alias_meta_candidates.csv"), "w", encoding="utf-8-sig", newline="")
w = csv.writer(out)
w.writerow(["영상ID", "댓글ID", "영상기수", "댓글유형", "좋아요수", "규칙", "언급가명", "댓글"])
cnt = Counter(); n = 0
with open(os.path.join(BASE, "processed", "comments_clean.csv"), encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        t = r["댓글내용"]
        hit = [k for k, rx in RX.items() if rx.search(t)]
        # 같은 가명을 서로 다른 기수 번호로 두 번 이상 부른 경우 (예: "24옥순=29기옥순")
        pairs = re.findall(rf"(\d{{1,2}})\s*기?\s*({AL})", t)
        by = {}
        for num, nm in pairs:
            by.setdefault(nm, set()).add(num)
        if any(len(v) >= 2 for v in by.values()):
            hit.append("같은가명_다른기수")
        if hit:
            names = sorted(set(re.findall(AL, t)))
            w.writerow([r["영상ID"], r["댓글ID"], r["기수"], r["댓글유형"], r["좋아요수"], "|".join(hit), "|".join(names), t])
            n += 1
            for k in hit: cnt[k] += 1
out.close()
print("후보", n, dict(cnt))
