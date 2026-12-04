# -*- coding: utf-8 -*-
"""
대상 가명 마스킹
================

라벨 대상 가명은 [출연자], 같은 기수의 다른 가명은 [다른출연자]로 가린다.
(기존 preprocess.py는 모든 가명을 [출연자]로 가려서, 원댓글에 다른 가명이 있으면
 어느 사람인지 구분할 수 없었다.)

정답 세트 라벨링 시트와 LLM 입력은 이 함수로 만든 텍스트를 쓴다.

사용 예
    from mask_target import load_aliases, mask_for_target
    aliases = load_aliases()                       # 기수 -> 가명 리스트
    mask_for_target("영수가 영숙한테 말함", "영수", aliases[26])
    # -> "[출연자]가 [다른출연자]한테 말함"
"""

import re

from preprocess import ALIAS_EXCEPTIONS, MASK, load_pseudonyms

OTHER_MASK = "[다른출연자]"


def load_aliases():
    """기수(int) -> 그 기수의 가명 리스트."""
    by_season, _ = load_pseudonyms()
    return by_season


def mask_for_target(text, target, season_aliases):
    """target은 [출연자], 나머지 가명은 [다른출연자]로 바꾼다."""
    if not text or not season_aliases:
        return text
    parts = [re.escape(a) + ALIAS_EXCEPTIONS.get(a, "") for a in season_aliases]
    pattern = re.compile("(" + "|".join(parts) + ")")
    return pattern.sub(lambda m: MASK if m.group(1) == target else OTHER_MASK, text)
