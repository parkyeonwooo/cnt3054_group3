# -*- coding: utf-8 -*-
"""
H2 1단계: 형태소 분석으로 키워드 후보 추출 (계획서 6.2-1)
입력 : labeling/judge/corpus_items.jsonl, corpus_labels.csv   (댓글 마스킹 텍스트와 감성 라벨)
        ../custom_stopwords.json (기존 불용어 사전, ko 목록)
출력 : analysis/h2/tokens.jsonl   {"key","alias","season","label","tokens":[...]}
실행 : .venv/bin/python h2_tokenize.py
규칙 : 마스크([출연자], [다른출연자])·@사용자·"24기"류 기수 표기·가명 문자열은 분석 전에 지운다.
        남기는 품사: 일반명사(NNG), 형용사(VA), 동사(VV), 어근(XR). 고유명사(NNP)는 출연자 실명이 섞일 수 있어 버린다.
        한 글자 명사는 버리고(의미가 흐림), 한 글자 형용사·동사 어간(좋, 싫, 예쁘 등)은 남긴다. 형용사·동사는 어간 + "다"로 기록.
"""
import csv, json, os, re
from kiwipiepy import Kiwi

BASE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(BASE, "labeling", "judge")
ALIASES = ["영수", "영호", "영식", "영철", "광수", "상철", "영숙", "정숙", "순자", "영자", "옥순", "현숙", "경수", "정희"]
EXTRA_STOP = {"출연자", "다른", "사용자", "나솔", "나는솔로", "솔로"}          # 마스크 잔재, 프로그램명
# 의미가 약한 기능 동사·형용사. 기존 불용어 사전에는 어간 + "다" 형태가 없어서 여기서 보충한다
LIGHT_VERBS = {"하다", "되다", "있다", "보다", "가다", "오다", "나다", "치다", "주다", "들다", "쓰다", "그러다", "저러다", "이러다",
               "같다", "늘다", "생기다", "나오다", "알다", "모르다", "맞다", "많다", "크다", "사다", "그렇다", "이렇다", "어떻다"}
MASK_RE = re.compile(r"\[다른출연자\]|\[출연자\]|@사용자|\d{1,2}\s*기(?:수)?")
KEEP = {"NNG", "VA", "VV", "XR"}


def main():
    stop = set(json.load(open(os.path.join(os.path.dirname(BASE), "youtube_comment_collector", "custom_stopwords.json"), encoding="utf-8"))["ko"])
    stop |= EXTRA_STOP | set(ALIASES) | LIGHT_VERBS
    items = [json.loads(l) for l in open(os.path.join(J, "corpus_items.jsonl"), encoding="utf-8")]
    labels = list(csv.DictReader(open(os.path.join(J, "corpus_labels.csv"), encoding="utf-8-sig")))
    assert len(items) == len(labels)
    kiwi = Kiwi(num_workers=4)
    texts = []
    for it in items:
        t = MASK_RE.sub(" ", it["comment"])
        for a in ALIASES:
            t = t.replace(a, " ")
        texts.append(t)
    out = open(os.path.join(BASE, "analysis", "h2", "tokens.jsonl"), "w", encoding="utf-8")
    n = 0
    for it, lab, res in zip(items, labels, kiwi.tokenize(texts)):
        toks = []
        for tk in res:
            if tk.tag not in KEEP:
                continue
            form = tk.form
            if tk.tag == "NNG" and len(form) < 2:
                continue
            if tk.tag in ("VA", "VV"):
                form += "다"
            if form in stop or form[:-1] in stop and tk.tag in ("VA", "VV"):
                continue
            toks.append(form)
        out.write(json.dumps({"key": it["id"], "alias": it["alias"], "season": it["season"], "label": lab["라벨"],
                              "conf": float(lab["확신도"]), "tokens": toks}, ensure_ascii=False) + "\n")
        n += 1
    out.close()
    print(n, "개 댓글 토큰화")


if __name__ == "__main__":
    main()
