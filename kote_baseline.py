# -*- coding: utf-8 -*-
"""
KOTE 기준선 (비LLM)
===================
한국어 댓글 감정 모델 KOTE(44개 감정, 다중 라벨)를 정답 세트 dev/test 댓글에 돌려, 계획서 5장의 비LLM 기준선을 만든다.

입력 : labeling/judge/dev_items.jsonl, test_items.jsonl   (build_judge_inputs.py)
        labeling/goldset_final.csv                         (로지스틱 회귀 학습·평가용 정답)
        models/kote_for_easygoing_people/                  (Hugging Face searle-j/kote_for_easygoing_people)
출력 : labeling/judge/kote_probs.csv                       문항별 44개 감정 확률 (재계산 방지용 캐시)
        labeling/judge/pred_kote_rule.csv                   규칙 기반 예측 (해당없음은 예측하지 못함)
        labeling/judge/pred_kote_lr.csv                     KOTE 확률로 dev에서 학습한 로지스틱 회귀 예측

실행 : .venv/bin/python kote_baseline.py
        .venv/bin/python eval_judge.py --pred labeling/judge/pred_kote_rule.csv --set test

설계
  - KOTE에는 입력 댓글 하나만 넣는다 (원댓글은 쓰지 않는다. KOTE는 댓글 한 개 단위로 학습된 모델).
  - 규칙: 감정을 긍정군/부정군/기타로 나누는 표는 test를 보기 전에 정했고, 이후 바꾸지 않는다.
    긍정 확률 최댓값과 부정 확률 최댓값 중 큰 쪽이 임계값 0.3 이상이면 그 극성, 아니면 중립.
  - 로지스틱 회귀: dev 세트의 확정 라벨 문항으로만 학습하고 test는 평가에만 쓴다.
"""

import csv
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(BASE_DIR, "labeling", "judge")
MODEL_DIR = os.path.join(BASE_DIR, "models", "kote_for_easygoing_people")
THRESHOLD = 0.3

POSITIVE = ["환영/호의", "감동/감탄", "고마움", "존경", "기대감", "뿌듯함", "편안/쾌적", "아껴주는",
            "즐거움/신남", "흐뭇함(귀여움/예쁨)", "행복", "기쁨", "안심/신뢰"]
NEGATIVE = ["불평/불만", "지긋지긋", "화남/분노", "우쭐댐/무시함", "안타까움/실망", "의심/불신", "절망",
            "한심함", "역겨움/징그러움", "짜증", "어이없음", "패배/자기혐오", "귀찮음", "증오/혐오",
            "부담/안_내킴", "재미없음", "경악"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def compute_probs(items, labels):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(items), 64):
            batch = [it["comment"] for it in items[i:i + 64]]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    return np.vstack(out)


def main():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
    labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
    pos_idx = [labels.index(x) for x in POSITIVE]
    neg_idx = [labels.index(x) for x in NEGATIVE]

    items = read_jsonl(os.path.join(J, "dev_items.jsonl")) + read_jsonl(os.path.join(J, "test_items.jsonl"))
    cache = os.path.join(J, "kote_probs.csv")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        probs = np.array([[float(r[l]) for l in labels] for r in rows])
        assert [r["문항ID"] for r in rows] == [it["id"] for it in items]
    else:
        probs = compute_probs(items, labels)
        with open(cache, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["문항ID"] + labels)
            for it, p in zip(items, probs):
                w.writerow([it["id"]] + [f"{x:.5f}" for x in p])

    # 규칙 기반 예측
    pos, neg = probs[:, pos_idx].max(1), probs[:, neg_idx].max(1)
    rule = np.where((pos >= THRESHOLD) & (pos > neg), "긍정", np.where((neg >= THRESHOLD) & (neg > pos), "부정", "중립"))
    with open(os.path.join(J, "pred_kote_rule.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "LLM라벨"])
        for it, p in zip(items, rule):
            w.writerow([it["id"], p])

    # 로지스틱 회귀: dev 확정 라벨로 학습
    with open(os.path.join(BASE_DIR, "labeling", "goldset_final.csv"), encoding="utf-8-sig", newline="") as f:
        gold = {r["문항ID"]: r for r in csv.DictReader(f)}
    train = [i for i, it in enumerate(items) if it["id"] in gold and gold[it["id"]]["세트"] == "dev"]
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(probs[train], [gold[items[i]["id"]]["최종라벨"] for i in train])
    pred = clf.predict(probs)
    with open(os.path.join(J, "pred_kote_lr.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "LLM라벨"])
        for it, p in zip(items, pred):
            w.writerow([it["id"], p])
    print(f"KOTE 확률 {probs.shape} -> {cache}")
    print(f"규칙 예측 분포: {dict(zip(*np.unique(rule, return_counts=True)))}")
    print(f"LR 학습 문항 {len(train)}개(dev), 예측 분포: {dict(zip(*np.unique(pred, return_counts=True)))}")


if __name__ == "__main__":
    main()
