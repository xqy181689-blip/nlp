"""内置中英文实体词典与关系触发词模板。

仅用于演示阶段的 Mock 抽取；后期接入 spaCy / 大模型时无需修改本文件，
直接在 extractor.py 中替换实现即可。
"""

from __future__ import annotations

ENTITY_LEXICON: dict[str, list[str]] = {
    "PER": [
        "Steve Jobs", "Tim Cook", "Bill Gates", "Elon Musk",
        "Mark Zuckerberg", "Jeff Bezos", "Satya Nadella",
        "马云", "马化腾", "任正非", "雷军", "张一鸣", "李彦宏",
    ],
    "ORG": [
        "Apple", "Microsoft", "Google", "Tesla", "SpaceX",
        "Meta", "Amazon", "OpenAI", "NVIDIA",
        "阿里巴巴", "腾讯", "华为", "小米", "字节跳动", "百度",
    ],
    "LOC": [
        "California", "Cupertino", "Seattle", "New York",
        "San Francisco", "Beijing", "Shanghai",
        "北京", "上海", "杭州", "深圳", "广州", "成都",
    ],
}


RELATION_TEMPLATES: list[dict] = [
    {
        "relation": "FOUNDER_OF",
        "subject_type": "PER",
        "object_type": "ORG",
        "triggers": [
            "founded", "co-founded", "created", "started", "established",
            "创立", "创办", "创建", "成立",
        ],
    },
    {
        "relation": "WORK_AT",
        "subject_type": "PER",
        "object_type": "ORG",
        "triggers": [
            "works at", "work at", "worked at", "is the CEO of", "CEO of",
            "is the chairman of", "joined", "leads",
            "任职于", "就职于", "供职于", "效力于", "加入",
            "担任", "是", "为",
        ],
    },
    {
        "relation": "LOCATED_IN",
        "subject_type": "ORG",
        "object_type": "LOC",
        "triggers": [
            "located in", "is located in", "is based in", "based in",
            "headquartered in", "is headquartered in", "in",
            "位于", "总部位于", "总部设在", "设在", "坐落于",
        ],
    },
    {
        "relation": "LIVES_IN",
        "subject_type": "PER",
        "object_type": "LOC",
        "triggers": [
            "lives in", "lived in", "resides in",
            "居住在", "生活在", "定居在", "定居于",
        ],
    },
    {
        "relation": "BORN_IN",
        "subject_type": "PER",
        "object_type": "LOC",
        "triggers": [
            "was born in", "born in",
            "出生于", "生于", "出生在",
        ],
    },
]


FALLBACK_RELATION = "RELATED_TO"


SENTENCE_DELIMITERS = "。.!?！？\n"


__all__ = [
    "ENTITY_LEXICON",
    "RELATION_TEMPLATES",
    "FALLBACK_RELATION",
    "SENTENCE_DELIMITERS",
]
