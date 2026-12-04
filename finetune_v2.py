# -*- coding: utf-8 -*-
"""
한국어 인코더 미세조정 v2 (학습 데이터 확대, 시작 모델 비교, 시드 앙상블)
=====================================================================
finetune_encoder.py(dev 998건만 학습)의 후속. 1차 결과(test macro-F1 0.651)를 본 뒤의 개선 시도라서,
test를 다시 쓰는 대신 아래처럼 정답 세트를 새로 나눈다.

분할 (labeling/judge/split_v2.csv, 시드 고정)
  - holdout : 기존 test의 절반(라벨별 층화). 최종 평가에 한 번만 쓴다. 학습·검증·모델 선택에 쓰지 않는다.
  - train / val : dev 전체 + 기존 test의 나머지 절반을 합친 풀에서 80:20 (라벨별 층화).
                  val은 에폭 선택과 시작 모델 비교에만 쓴다.
  * 1차 평가에서 기존 test의 전체 성능 수치(macro-F1·κ)를 한 번 봤다. 문항별 결과는 보지 않았다.

실행 : .venv/bin/python finetune_v2.py --name kcelectra_v2 --init models/KcELECTRA-base-v2022
        .venv/bin/python finetune_v2.py --name kote_init --init models/kote_for_easygoing_people
        .venv/bin/python finetune_v2.py --name kote_init_s2 --init models/kote_for_easygoing_people --seed 2
        .venv/bin/python eval_judge.py --pred labeling/judge/pred_kote_init.csv --ids labeling/judge/split_v2.csv --ids-group holdout

출력 : labeling/judge/pred_<이름>.csv (dev+test 전체 예측), probs_<이름>.csv (4개 라벨 확률, 앙상블용),
        finetune_<이름>_log.txt
"""

import argparse
import csv
import json
import os
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(BASE_DIR, "labeling", "judge")
LABELS = ["긍정", "부정", "중립", "해당없음"]
SPLIT_SEED = 20261201
SPLIT_PATH = os.path.join(J, "split_v2.csv")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def make_split(gold, dev_ids, test_ids):
    """holdout / train / val 분할을 만들어 저장. 이미 있으면 그대로 읽는다."""
    if os.path.exists(SPLIT_PATH):
        with open(SPLIT_PATH, encoding="utf-8-sig", newline="") as f:
            return {r["문항ID"]: r["구분"] for r in csv.DictReader(f)}
    test_ids = sorted(i for i in test_ids if i in gold)
    dev_ids = sorted(i for i in dev_ids if i in gold)
    hold, rest = train_test_split(test_ids, test_size=0.5, random_state=SPLIT_SEED, stratify=[gold[i] for i in test_ids])
    pool = dev_ids + rest
    tr, va = train_test_split(pool, test_size=0.2, random_state=SPLIT_SEED, stratify=[gold[i] for i in pool])
    split = {**{i: "holdout" for i in hold}, **{i: "train" for i in tr}, **{i: "val" for i in va}}
    with open(SPLIT_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "구분"])
        for i in sorted(split):
            w.writerow([i, split[i]])
    return split


def encode(tok, items, max_len):
    return tok([it["comment"] for it in items], [it["parent"] or "" for it in items],
               truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")


def predict_probs(model, tok, items, device, max_len, bs=64):
    """길이 순으로 정렬해 패딩을 줄이고, 결과는 입력 순서로 되돌려 준다."""
    model.eval()
    order = sorted(range(len(items)), key=lambda k: len(items[k]["comment"]) + len(items[k]["parent"] or ""))
    out = np.zeros((len(items), len(LABELS)), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = encode(tok, [items[k] for k in idx], max_len).to(device)
            out[idx] = torch.softmax(model(**enc).logits, -1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", required=True, help="시작 모델 폴더 (models/ 아래)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--corpus", default=None, help="전체 댓글 입력(jsonl). 주면 학습 뒤 이 댓글 전체의 확률도 저장")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    dev_items = read_jsonl(os.path.join(J, "dev_items.jsonl"))
    test_items = read_jsonl(os.path.join(J, "test_items.jsonl"))
    with open(os.path.join(BASE_DIR, "labeling", "goldset_final.csv"), encoding="utf-8-sig", newline="") as f:
        gold = {r["문항ID"]: r["최종라벨"] for r in csv.DictReader(f)}
    split = make_split(gold, [it["id"] for it in dev_items], [it["id"] for it in test_items])
    items = dev_items + test_items
    by_group = {g: [it for it in items if split.get(it["id"]) == g] for g in ("train", "val", "holdout")}
    train, val = by_group["train"], by_group["val"]
    y_tr = [LABELS.index(gold[it["id"]]) for it in train]
    y_va = [LABELS.index(gold[it["id"]]) for it in val]

    init = os.path.join(BASE_DIR, args.init) if not os.path.isabs(args.init) else args.init
    tok = AutoTokenizer.from_pretrained(init)
    model = AutoModelForSequenceClassification.from_pretrained(init, num_labels=len(LABELS), ignore_mismatched_sizes=True,
                                                               problem_type="single_label_classification").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    log = [f"{args.name}: init {args.init}, seed {args.seed}, 학습 {len(train)} / 검증 {len(val)} / holdout {len(by_group['holdout'])}, "
           f"장치 {device}, lr {args.lr}, bs {args.bs}, epochs {args.epochs}"]
    print(log[0], flush=True)
    best_f1, best_state = -1, None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), args.bs):
            idx = order[i:i + args.bs]
            enc = encode(tok, [train[j] for j in idx], args.max_len).to(device)
            labels = torch.tensor([y_tr[j] for j in idx]).to(device)
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item() * len(idx)
        pv = predict_probs(model, tok, val, device, args.max_len).argmax(1)
        f1 = f1_score(y_va, pv, average="macro")
        line = f"epoch {ep}: train loss {total / len(train):.4f}, 검증 macro-F1 {f1:.4f}"
        log.append(line); print(line, flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log.append(f"선택한 검증 macro-F1 {best_f1:.4f}")

    probs = predict_probs(model, tok, items, device, args.max_len)
    with open(os.path.join(J, f"probs_{args.name}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID"] + LABELS)
        for it, p in zip(items, probs):
            w.writerow([it["id"]] + [f"{x:.5f}" for x in p])
    with open(os.path.join(J, f"pred_{args.name}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["문항ID", "LLM라벨"])
        for it, p in zip(items, probs.argmax(1)):
            w.writerow([it["id"], LABELS[p]])
    with open(os.path.join(J, f"finetune_{args.name}_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"저장: pred_{args.name}.csv, probs_{args.name}.csv", flush=True)

    if args.corpus:
        os.makedirs(os.path.join(BASE_DIR, "models", "finetuned"), exist_ok=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                   os.path.join(BASE_DIR, "models", "finetuned", f"{args.name}.pt"))
        corpus = read_jsonl(args.corpus)
        cp = predict_probs(model, tok, corpus, device, args.max_len)
        np.save(os.path.join(J, f"corpus_probs_{args.name}.npy"), cp)
        print(f"전체 댓글 {len(corpus)}개 확률 저장: corpus_probs_{args.name}.npy", flush=True)


if __name__ == "__main__":
    main()
