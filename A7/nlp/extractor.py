"""核心抽取逻辑：实体最长匹配、规则关系抽取、BIO 序列生成。

对外暴露统一接口 `extract(text) -> dict`，前端 / Flask 路由不依赖
内部实现细节，未来切换 spaCy / 大模型只需替换本文件实现即可。
"""

from __future__ import annotations

from typing import Iterable

from .lexicon import (
    ENTITY_LEXICON,
    FALLBACK_RELATION,
    RELATION_TEMPLATES,
    SENTENCE_DELIMITERS,
)


EXTRACTOR_BACKEND = "rule"


def _is_cjk(ch: str) -> bool:
    """判断字符是否属于常见中日韩统一表意文字范围。"""
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF  # 兼容日文假名
    )


def _is_word_char(ch: str) -> bool:
    """英文/数字 token 的组成字符。"""
    return ch.isalnum() and not _is_cjk(ch)


def find_entities(text: str) -> list[dict]:
    """基于内置词典的最长正向匹配。

    返回按 start 升序排列、互不重叠的实体列表，
    每个元素为 ``{"text", "type", "start", "end"}``。
    """
    if not text:
        return []

    candidates: list[tuple[int, int, str, str]] = []  # start, length, type, text
    lower_text = text.lower()
    for ent_type, words in ENTITY_LEXICON.items():
        for word in words:
            if not word:
                continue
            target = word.lower()
            start = 0
            while True:
                idx = lower_text.find(target, start)
                if idx == -1:
                    break
                # 英文需要词边界，避免 'in' 命中 'china'。
                if _is_word_char(target[0]):
                    if idx > 0 and _is_word_char(text[idx - 1]):
                        start = idx + 1
                        continue
                    end_pos = idx + len(target)
                    if end_pos < len(text) and _is_word_char(text[end_pos]):
                        start = idx + 1
                        continue
                candidates.append((idx, len(target), ent_type, text[idx:idx + len(target)]))
                start = idx + len(target)

    # 优先长度更长的匹配；同长度按 start 升序。
    candidates.sort(key=lambda x: (-x[1], x[0]))

    chosen: list[dict] = []
    occupied: list[tuple[int, int]] = []
    for start, length, ent_type, surface in candidates:
        end = start + length
        if any(not (end <= s or start >= e) for s, e in occupied):
            continue
        occupied.append((start, end))
        chosen.append({"text": surface, "type": ent_type, "start": start, "end": end})

    chosen.sort(key=lambda x: x["start"])
    return chosen


def tokenize(text: str) -> list[dict]:
    """将原文切分为 token，保留原始字符偏移。

    - 中日韩字符：每个字符独立成 token
    - 拉丁字母 / 数字：连续片段合并为一个 token
    - 标点：单独成 token
    - 空白：跳过

    返回元素 ``{"token", "start", "end"}``。
    """
    tokens: list[dict] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if _is_cjk(ch):
            tokens.append({"token": ch, "start": i, "end": i + 1})
            i += 1
            continue
        if _is_word_char(ch):
            j = i + 1
            while j < n and _is_word_char(text[j]):
                j += 1
            tokens.append({"token": text[i:j], "start": i, "end": j})
            i = j
            continue
        # 其他符号
        tokens.append({"token": ch, "start": i, "end": i + 1})
        i += 1
    return tokens


def build_bio_tokens(text: str, entities: list[dict]) -> list[dict]:
    """根据实体偏移生成 BIO 标注序列。

    返回元素 ``{"token", "tag"}``，``tag`` 形如 ``B-PER`` / ``I-ORG`` / ``O``。
    """
    tokens = tokenize(text)
    if not tokens:
        return []

    sorted_entities = sorted(entities, key=lambda e: e["start"])
    bio: list[dict] = []
    ent_idx = 0
    inside_ent: dict | None = None
    issued_b: bool = False

    for tok in tokens:
        # 推进 ent 指针，跳过已经结束的实体。
        while ent_idx < len(sorted_entities) and sorted_entities[ent_idx]["end"] <= tok["start"]:
            ent_idx += 1
            inside_ent = None
            issued_b = False

        current_ent = sorted_entities[ent_idx] if ent_idx < len(sorted_entities) else None
        if current_ent and current_ent["start"] <= tok["start"] < current_ent["end"]:
            if inside_ent is not current_ent:
                inside_ent = current_ent
                issued_b = False
            tag = ("B-" if not issued_b else "I-") + current_ent["type"]
            issued_b = True
        else:
            tag = "O"
            inside_ent = None
            issued_b = False
        bio.append({"token": tok["token"], "tag": tag})
    return bio


def _split_sentences(text: str) -> list[tuple[int, int]]:
    """按 ``SENTENCE_DELIMITERS`` 切分句子，返回每句的 [start, end) 偏移。"""
    spans: list[tuple[int, int]] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in SENTENCE_DELIMITERS:
            if i + 1 > start:
                spans.append((start, i + 1))
            start = i + 1
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _entities_in_span(entities: list[dict], span: tuple[int, int]) -> list[dict]:
    s, e = span
    return [ent for ent in entities if ent["start"] >= s and ent["end"] <= e]


def find_relations(text: str, entities: list[dict]) -> list[dict]:
    """基于触发词模板抽取三元组关系。

    - 仅在同一句内的实体之间尝试匹配；
    - 主体在前、客体在后，触发词必须出现在两者之间；
    - 同句 PER + ORG 共现时回退为 ``RELATED_TO``。
    """
    if not entities:
        return []

    relations: list[dict] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    lower_text = text.lower()

    def push(rel: dict) -> None:
        key = (
            rel["source"], rel["source_type"],
            rel["target"], rel["target_type"],
            rel["relation"],
        )
        if key in seen:
            return
        seen.add(key)
        relations.append(rel)

    for span in _split_sentences(text):
        sent_entities = _entities_in_span(entities, span)
        if len(sent_entities) < 2:
            continue

        for tpl in RELATION_TEMPLATES:
            for subj in sent_entities:
                if subj["type"] != tpl["subject_type"]:
                    continue
                for obj in sent_entities:
                    if obj is subj or obj["type"] != tpl["object_type"]:
                        continue
                    if obj["start"] < subj["end"]:
                        continue
                    between = lower_text[subj["end"]:obj["start"]]
                    if any(t.lower() in between for t in tpl["triggers"]):
                        push({
                            "source": subj["text"],
                            "source_type": subj["type"],
                            "target": obj["text"],
                            "target_type": obj["type"],
                            "relation": tpl["relation"],
                        })

        # 回退：同句 PER + ORG 共现，且尚未在更具体的关系中出现过。
        pers = [e for e in sent_entities if e["type"] == "PER"]
        orgs = [e for e in sent_entities if e["type"] == "ORG"]
        for p in pers:
            for o in orgs:
                already = any(
                    r["source"] == p["text"] and r["target"] == o["text"]
                    for r in relations
                )
                if not already:
                    push({
                        "source": p["text"],
                        "source_type": p["type"],
                        "target": o["text"],
                        "target_type": o["type"],
                        "relation": FALLBACK_RELATION,
                    })

    return relations


def extract(text: str) -> dict:
    """统一抽取入口：返回实体、关系、BIO 三类结果。

    Parameters
    ----------
    text : str
        原始输入文本，可为中英文混合。

    Returns
    -------
    dict
        ``{"entities": [...], "relations": [...], "bio_tokens": [...]}``
    """
    text = text or ""
    entities = find_entities(text)
    relations = find_relations(text, entities)
    bio_tokens = build_bio_tokens(text, entities)
    return {
        "entities": entities,
        "relations": relations,
        "bio_tokens": bio_tokens,
        "backend": EXTRACTOR_BACKEND,
    }


__all__ = ["extract", "find_entities", "find_relations", "build_bio_tokens", "tokenize"]
