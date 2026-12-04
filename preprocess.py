# -*- coding: utf-8 -*-
"""
나는솔로 댓글 전처리 스크립트
============================

입력 : 이 폴더의 `나는솔로{N}기.csv` (원본, 수정하지 않음)
        config/pseudonyms.csv          (기수별 가명표)
출력 : processed/comments_clean.csv        전처리된 댓글 (작성자 정보 없음)
        processed/preprocess_report.csv     기수별 단계별 잔존 행 수
        processed/alias_by_season_all.csv   가명 x 기수 표 (가명이 특정된 댓글 수)
        processed/alias_by_season_clean.csv 위 표에서 '다른기수언급' 댓글을 뺀 것

실행 : python preprocess.py        (외부 패키지 필요 없음, 파이썬 기본 라이브러리만 사용)

처리 순서
  1. 영상 제목에 기수 표기가 없으면 '[나는 SOLO] {N}기_' 말머리를 붙임 (원제목은 보존)
  2. 댓글ID 중복 제거
  3. 가명 탐지 (해당 기수 가명표에 있는 가명만) + 답글은 원댓글에서 가명 상속
  4. 필터: URL 포함 -> 너무 짧은 댓글 -> 도배(같은 작성자의 완전히 같은 내용은 첫 댓글만)
  5. 작성자 정보(닉네임, 작성자ID, 채널URL)는 출력에 넣지 않고, 본문 속 '@핸들'은 '@사용자'로 바꿈
  6. 가명을 [출연자]로 바꾼 마스킹 텍스트 생성
"""

import csv
import os
import re
import sys
import unicodedata
from collections import Counter

csv.field_size_limit(10 ** 9)

# ---------------------------------------------------------------------------
# 설정 (필요하면 여기만 고치면 됩니다)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = BASE_DIR                                   # 원본 CSV가 있는 폴더
PSEUDONYM_PATH = os.path.join(BASE_DIR, "config", "pseudonyms.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed")

TARGET_SEASONS = [24, 26, 27, 28, 29, 30, 31, 32, 33]   # 분석 기수 (25기 제외)
MASK = "[출연자]"
MIN_CHARS = 3            # 한글·영문·숫자가 이보다 적은 댓글은 제거 (ㅋㅋ, 이모지만 있는 댓글 등)
TITLE_PREFIX_RE = re.compile(r"^(\[나는\s*SOLO\]\s*)(.*)$")

# 가명 뒤에 붙으면 가명이 아닌 단어가 되는 경우 (예: 영수증)
ALIAS_EXCEPTIONS = {"영수": "(?!증)"}

SEASON_NUM_RE = re.compile(r"(\d{1,2})\s*기")
OTHER_SEASON_WORD_RE = re.compile(r"(?:전|지난|이전|저번|다른)\s*기수")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
VIDEO_ID_RE = re.compile(r"[?&]v=([\w-]+)")

# 답글 앞에 붙는 '@핸들'(다른 사용자의 식별 정보)은 본문에서도 지운다.
MENTION_RE = re.compile(r"@[\w.\-]+")
MENTION_MASK = "@사용자"
ZERO_WIDTH_RE = re.compile(r"[​-‍⁠﻿]")

OUT_COLUMNS = [
    "기수", "영상ID", "영상제목", "영상제목_원본", "영상_후보가명",
    "댓글ID", "댓글유형", "원댓글ID", "댓글내용", "원댓글내용",
    "좋아요수", "답글수", "작성날짜",
    "언급가명", "가명수", "가명", "가명출처", "다른기수언급",
    "텍스트_마스킹", "원댓글_마스킹",
]


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------
def find_raw_files():
    """기수 -> CSV 경로. macOS 파일명(NFD)도 인식하도록 NFC로 정규화해서 비교."""
    found = {}
    for name in os.listdir(RAW_DIR):
        m = re.fullmatch(r"나는솔로(\d+)기\.csv", unicodedata.normalize("NFC", name))
        if m:
            found[int(m.group(1))] = os.path.join(RAW_DIR, name)
    return found


def load_pseudonyms():
    """기수 -> 가명 리스트, 그리고 전체 가명 순서(표 출력용)."""
    by_season, order = {}, []
    with open(PSEUDONYM_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s, a = int(r["기수"]), r["가명"].strip()
            by_season.setdefault(s, []).append(a)
            if a not in order:
                order.append(a)
    return by_season, order


def read_season(path, season):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "season": season,
                "link": r["영상링크"],
                "title_raw": r["영상제목"].strip(),
                "author": r["작성자ID"],          # 도배 판정에만 쓰고 출력하지 않음
                "text_raw": r["댓글내용"],
                "likes": r["좋아요수"],
                "reply_cnt": r["답글수"],
                "date": r["작성날짜"],
                "type": r["댓글유형"],
                "cid": r["댓글ID"],
            })
    return rows


# ---------------------------------------------------------------------------
# 텍스트 처리
# ---------------------------------------------------------------------------
def mask_mentions(text, all_alias_re):
    """'@핸들'을 '@사용자'로 바꾼다.

    핸들 바로 뒤에 한글이 붙어 있으면 핸들 끝을 알 수 없어 그 단어까지 같이 지워진다.
    다만 핸들 뒤에 가명이 붙은 경우(예: '@abc옥순등장')는 가명부터는 살린다.
    """
    def repl(m):
        token = m.group(0)
        if all_alias_re is not None:
            a = all_alias_re.search(token)
            if a:
                return MENTION_MASK + " " + token[a.start():]
        return MENTION_MASK
    return MENTION_RE.sub(repl, text)


def normalize_text(text, all_alias_re=None):
    """유니코드 NFC + 보이지 않는 문자 제거 + @핸들 마스킹 + 모든 공백·줄바꿈을 한 칸 공백으로."""
    text = ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFC", text))
    text = mask_mentions(text, all_alias_re)
    return re.sub(r"\s+", " ", text).strip()


def fix_title(title, season):
    """제목에 'N기'가 없으면 '[나는 SOLO] N기_' 말머리를 붙인다."""
    if f"{season}기" in title:
        return title
    m = TITLE_PREFIX_RE.match(title)
    if m:
        return f"{m.group(1)}{season}기_{m.group(2)}"
    return f"{season}기_{title}"


def video_id(link):
    m = VIDEO_ID_RE.search(link)
    return m.group(1) if m else link


def build_alias_regex(aliases):
    if not aliases:
        return None
    parts = [re.escape(a) + ALIAS_EXCEPTIONS.get(a, "") for a in aliases]
    return re.compile("(" + "|".join(parts) + ")")


def find_aliases(text, pattern):
    """텍스트에 나온 가명을 등장 순서대로, 중복 없이 반환."""
    found = []
    if pattern is None:
        return found
    for m in pattern.finditer(text):
        if m.group(1) not in found:
            found.append(m.group(1))
    return found


def mentions_other_season(text, season, foreign_pattern):
    """다른 기수 출연자를 언급했을 가능성이 있는 댓글인지 표시."""
    for n in SEASON_NUM_RE.findall(text):
        if int(n) != season:
            return True
    if OTHER_SEASON_WORD_RE.search(text):
        return True
    return bool(foreign_pattern and foreign_pattern.search(text))


def meaningful_len(text):
    """한글·영문·숫자 글자 수 (자음/모음 단독, 이모지, 기호 제외)."""
    return len(re.sub(r"[^가-힣A-Za-z0-9]", "", text.replace(MENTION_MASK, "")))


# ---------------------------------------------------------------------------
# 기수 하나 처리
# ---------------------------------------------------------------------------
def process_season(season, path, season_aliases, all_aliases):
    stats = Counter()
    alias_re = build_alias_regex(season_aliases)
    foreign_re = build_alias_regex(sorted(all_aliases - set(season_aliases)))
    all_alias_re = build_alias_regex(sorted(all_aliases))

    rows = read_season(path, season)
    stats["원본"] = len(rows)

    # 1) 제목 보정
    for r in rows:
        r["title"] = fix_title(r["title_raw"], season)

    # 2) 댓글ID 중복 제거
    seen, uniq = set(), []
    for r in rows:
        if r["cid"] in seen:
            continue
        seen.add(r["cid"])
        uniq.append(r)
    stats["댓글ID중복"] = len(rows) - len(uniq)
    uniq.sort(key=lambda r: r["date"])           # 도배 판정 때 가장 이른 댓글을 남기기 위해

    # 3) 가명 탐지 (필터링 전 전체 대상: 삭제될 원댓글의 정보도 답글이 쓸 수 있도록)
    by_id = {r["cid"]: r for r in uniq}
    for r in uniq:
        r["text"] = normalize_text(r["text_raw"], all_alias_re)
        r["aliases"] = find_aliases(r["text"], alias_re)
        r["other"] = mentions_other_season(r["text"], season, foreign_re)
    for r in uniq:
        r["parent"] = None
        if "." in r["cid"]:                      # 답글 ID = '원댓글ID.답글ID'
            r["parent"] = by_id.get(r["cid"].split(".")[0])

    for r in uniq:
        n = len(r["aliases"])
        parent = r["parent"]
        if n == 1:
            r["alias"], r["source"] = r["aliases"][0], "댓글내"
        elif n >= 2:
            r["alias"], r["source"] = "", "복수"
        elif parent is not None and len(parent["aliases"]) == 1:
            r["alias"], r["source"] = parent["aliases"][0], "원댓글상속"
            r["other"] = r["other"] or parent["other"]
        else:
            r["alias"], r["source"] = "", "없음"

    # 4) 필터 (순서대로)
    kept = []
    for r in uniq:
        if URL_RE.search(r["text"]):
            stats["URL"] += 1
        else:
            kept.append(r)
    uniq, kept = kept, []
    for r in uniq:
        if meaningful_len(r["text"]) < MIN_CHARS:
            stats["짧은댓글"] += 1
        else:
            kept.append(r)
    uniq, kept = kept, []
    seen_spam = set()
    for r in uniq:
        key = (r["author"], r["text"])
        if r["author"] and key in seen_spam:
            stats["도배"] += 1
            continue
        seen_spam.add(key)
        kept.append(r)
    stats["최종"] = len(kept)

    # 5) 출력 행 만들기 (작성자 정보는 넣지 않음)
    out = []
    for r in kept:
        parent = r["parent"]
        out.append({
            "기수": season,
            "영상ID": video_id(r["link"]),
            "영상제목": r["title"],
            "영상제목_원본": r["title_raw"],
            "영상_후보가명": "|".join(find_aliases(r["title_raw"], alias_re)),
            "댓글ID": r["cid"],
            "댓글유형": r["type"],
            "원댓글ID": r["cid"].split(".")[0] if "." in r["cid"] else "",
            "댓글내용": r["text"],
            "원댓글내용": parent["text"] if parent else "",
            "좋아요수": r["likes"],
            "답글수": r["reply_cnt"],
            "작성날짜": r["date"],
            "언급가명": "|".join(r["aliases"]),
            "가명수": len(r["aliases"]),
            "가명": r["alias"],
            "가명출처": r["source"],
            "다른기수언급": 1 if r["other"] else 0,
            "텍스트_마스킹": alias_re.sub(MASK, r["text"]) if alias_re else r["text"],
            "원댓글_마스킹": alias_re.sub(MASK, parent["text"]) if (parent and alias_re) else "",
        })
        stats["출처_" + r["source"]] += 1
        if r["alias"]:
            stats["가명특정"] += 1
            if r["other"]:
                stats["가명특정_다른기수언급"] += 1
    return out, stats


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------
def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    pseudonyms, alias_order = load_pseudonyms()
    raw_files = find_raw_files()
    all_aliases = set(alias_order)
    os.makedirs(OUT_DIR, exist_ok=True)

    all_rows, report = [], []
    for season in TARGET_SEASONS:
        if season not in raw_files:
            sys.exit(f"{season}기 CSV를 찾을 수 없습니다: {RAW_DIR}")
        if season not in pseudonyms:
            sys.exit(f"{season}기 가명이 {PSEUDONYM_PATH}에 없습니다.")
        out, st = process_season(season, raw_files[season], pseudonyms[season], all_aliases)
        all_rows.extend(out)
        report.append((season, st))
        print(f"{season}기 처리 완료: {st['원본']:,} -> {st['최종']:,}행")

    # 댓글 데이터
    write_csv(os.path.join(OUT_DIR, "comments_clean.csv"), OUT_COLUMNS,
              [[r[c] for c in OUT_COLUMNS] for r in all_rows])

    # 단계별 잔존 리포트
    cols = ["원본", "댓글ID중복", "URL", "짧은댓글", "도배", "최종",
            "출처_댓글내", "출처_원댓글상속", "출처_복수", "출처_없음",
            "가명특정", "가명특정_다른기수언급"]
    write_csv(os.path.join(OUT_DIR, "preprocess_report.csv"), ["기수"] + cols,
              [[s] + [st[c] for c in cols] for s, st in report])

    # 가명 x 기수 표
    def matrix(exclude_other):
        cnt = Counter()
        for r in all_rows:
            if r["가명"] and not (exclude_other and r["다른기수언급"]):
                cnt[(r["가명"], r["기수"])] += 1
        header = ["가명"] + [f"{s}기" for s in TARGET_SEASONS] + ["등장기수수", "합계"]
        rows = []
        for a in alias_order:
            per = [cnt[(a, s)] if a in pseudonyms[s] else "" for s in TARGET_SEASONS]
            nums = [v for v in per if v != ""]
            rows.append([a] + per + [len(nums), sum(nums)])
        return header, rows

    for name, flag in (("alias_by_season_all.csv", False), ("alias_by_season_clean.csv", True)):
        header, rows = matrix(flag)
        write_csv(os.path.join(OUT_DIR, name), header, rows)

    print(f"\n저장 위치: {OUT_DIR}")
    print(f"  comments_clean.csv ({len(all_rows):,}행)")
    print("  preprocess_report.csv / alias_by_season_all.csv / alias_by_season_clean.csv")


if __name__ == "__main__":
    main()
