# -*- coding: utf-8 -*-
"""
篇章分析 Web 应用（三模块）
模块一：话语分割（EDU 切分）
模块二：浅层篇章分析与显式关系提取（PDTB）
模块三：指代消解可视化（E2E-COREF）
数据来源：PKU-TANGENT/NeuralEDUSeg 开源项目
"""

import re
import streamlit as st
import spacy
import requests

# 修复 fastcoref 与 transformers>=5 的兼容性问题
from fastcoref.modeling import FCorefModel as _FCorefModel
if not hasattr(_FCorefModel, 'all_tied_weights_keys'):
    _FCorefModel.all_tied_weights_keys = property(
        lambda self: getattr(self, '_tied_weights_keys', None) or {}
    )
from fastcoref import FCoref

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="篇章分析演示系统",
    layout="wide",
)

# ============================================================
# 全局 CSS 样式（模块一 + 模块二共用）
# ============================================================
st.markdown("""
<style>
.edu-card {
    border: 1px solid #d0d0d0;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    background: #fafafa;
    line-height: 1.6;
    word-wrap: break-word;
}
.edu-index {
    display: inline-block;
    background: #5b9bd5;
    color: white;
    border-radius: 4px;
    padding: 1px 7px;
    font-size: 0.8em;
    margin-right: 6px;
    font-weight: bold;
}
.boundary-token {
    background: #ff6b6b;
    color: white;
    padding: 1px 4px;
    border-radius: 3px;
    font-weight: bold;
}
.gt-boundary {
    background: #51cf66;
    color: white;
    padding: 1px 4px;
    border-radius: 3px;
    font-weight: bold;
}
.stats-box {
    border: 1px solid #b0b0b0;
    border-radius: 8px;
    padding: 12px 18px;
    background: #f0f4f8;
    text-align: center;
    font-size: 1.05em;
}
/* ---- 模块二专用样式 ---- */
.conn-comparison { background: #e64980; color: white; padding: 2px 6px; border-radius: 3px; font-weight: bold; }
.conn-contingency { background: #f76707; color: white; padding: 2px 6px; border-radius: 3px; font-weight: bold; }
.conn-temporal { background: #1c7ed6; color: white; padding: 2px 6px; border-radius: 3px; font-weight: bold; }
.conn-expansion { background: #37b24d; color: white; padding: 2px 6px; border-radius: 3px; font-weight: bold; }
.conn-tag {
    font-size: 0.75em;
    padding: 1px 5px;
    border-radius: 3px;
    margin-left: 2px;
    vertical-align: super;
    font-weight: bold;
}
.tag-comparison { background: #fcc2d7; color: #a61e4d; }
.tag-contingency { background: #ffe8cc; color: #d9480f; }
.tag-temporal { background: #d0ebff; color: #1864ab; }
.tag-expansion { background: #d3f9d8; color: #2b8a3e; }
.arg-card {
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 10px;
    line-height: 1.7;
    word-wrap: break-word;
    font-size: 1.05em;
}
.arg1-card { border: 2px solid #4dabf7; background: #e7f5ff; }
.arg2-card { border: 2px solid #ffa94d; background: #fff4e6; }
.arg-label {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 4px;
    font-weight: bold;
    font-size: 0.85em;
    margin-bottom: 6px;
}
.arg1-label { background: #4dabf7; color: white; }
.arg2-label { background: #ffa94d; color: white; }
.relation-card {
    border: 1px solid #dee2e6;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
    background: #ffffff;
}
.legend-item {
    display: inline-block;
    margin-right: 18px;
    margin-bottom: 4px;
}
/* ---- 模块三专用样式 ---- */
.coref-text-box {
    border: 1px solid #dee2e6;
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 16px;
    background: #ffffff;
    font-size: 1.1em;
    line-height: 2.0;
    word-wrap: break-word;
}
.cluster-card {
    border: 1px solid #d0d0d0;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
    background: #fafafa;
    line-height: 1.6;
}
.cluster-label {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 4px;
    font-weight: bold;
    font-size: 0.85em;
    margin-bottom: 6px;
    color: white;
}
.mention-tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 4px;
    margin: 3px 4px;
    font-size: 0.95em;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 公共工具函数
# ============================================================
def _escape(text):
    """HTML 转义"""
    return (text
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;'))


@st.cache_resource(show_spinner="正在加载 spaCy 模型...")
def load_spacy_model():
    """加载 en_core_web_sm 模型"""
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        st.warning("未检测到 en_core_web_sm 模型，正在自动下载...")
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    return nlp


# ############################################################
#  模块一：话语分割（EDU 切分）
# ############################################################

# ---- 模块一常量 ----
SAMPLE_OPTIONS = {
    "wsj_0605（短文，推荐）": "wsj_0605",
    "wsj_1104（短文）": "wsj_1104",
    "wsj_1106（中等长度）": "wsj_1106",
    "wsj_0601（长文）": "wsj_0601",
}
BASE_URL = "https://raw.githubusercontent.com/PKU-TANGENT/NeuralEDUSeg/master/data/rst/TRAINING"

FALLBACK_TEXT = (
    "UNDER A PROPOSAL by Democrats to expand Individual Retirement Accounts, "
    "a $2,000 contribution by a taxpayer in the 33% bracket would save $330 on his taxes.\n"
    "The savings was given incorrectly in Friday's edition.\n\n"
    '(See: "Politics & Policy: Debate on IRAs Centers on Whether Tax Break '
    'Should Be Immediate or Put Off Till Retirement" -- WSJ Oct. 27, 1989)'
)
FALLBACK_GT_EDUS = [
    "UNDER A PROPOSAL by Democrats",
    "to expand Individual Retirement Accounts,",
    "a $2,000 contribution by a taxpayer in the 33% bracket would save $330 on his taxes.",
    "The savings was given incorrectly in Friday's edition. ",
    '(See: "Politics & Policy:',
    'Debate on IRAs Centers on Whether Tax Break Should Be Immediate or Put Off Till Retirement"',
    "-- WSJ Oct. 27, 1989)",
]

SPLIT_PUNCTS = {'.', ';', '!', '?'}
SCONJ_WORDS = {
    'because', 'although', 'though', 'if', 'when', 'while', 'since',
    'before', 'after', 'unless', 'until', 'whereas', 'whenever',
    'wherever', 'whether', 'once', 'as', 'so',
}
CLAUSE_DEPS = {'advcl', 'relcl', 'ccomp', 'acl'}


@st.cache_data(show_spinner="正在从 GitHub 拉取数据...")
def fetch_sample(file_id: str):
    """拉取纯文本 (.out) 和标注文件 (.out.dis)"""
    text_url = f"{BASE_URL}/{file_id}.out"
    dis_url = f"{BASE_URL}/{file_id}.out.dis"
    try:
        r_text = requests.get(text_url, timeout=15)
        r_dis = requests.get(dis_url, timeout=15)
        r_text.raise_for_status()
        r_dis.raise_for_status()
    except Exception as e:
        return None, None, str(e)

    raw_text = r_text.text.strip()
    dis_content = r_dis.text
    # 从 .out.dis 中提取所有 _!..._! 之间的 EDU 文本
    gt_edus = re.findall(r'_!(.+?)_!', dis_content)
    gt_edus = [edu.strip() for edu in gt_edus if edu.strip()]
    return raw_text, gt_edus, None


def rule_based_edu_split(doc):
    """基于 spaCy 依存句法与词性标注的启发式 EDU 切分"""
    tokens = list(doc)
    if not tokens:
        return [], set()

    boundary_set = set()
    split_after = set()

    for i, token in enumerate(tokens):
        # 规则 1：句末标点后切分
        if token.text in SPLIT_PUNCTS and token.pos_ == 'PUNCT':
            split_after.add(i)
            boundary_set.add(i)

        # 规则 2：逗号后接从属连词 / 从句关系时切分
        if token.text == ',' and token.pos_ == 'PUNCT':
            for j in range(i + 1, len(tokens)):
                if tokens[j].pos_ != 'SPACE':
                    if (tokens[j].pos_ == 'SCONJ'
                            or tokens[j].lower_ in SCONJ_WORDS
                            or tokens[j].dep_ in CLAUSE_DEPS):
                        split_after.add(i)
                        boundary_set.add(i)
                    break

        # 规则 3：从属连词前切分
        if (token.pos_ == 'SCONJ' or token.lower_ in SCONJ_WORDS) and i > 0:
            prev = i - 1
            if prev not in split_after:
                split_after.add(prev)
                boundary_set.add(i)

        # 规则 4：从句类依存关系的动词，在子树起始前切分
        if token.dep_ in CLAUSE_DEPS and token.pos_ in ('VERB', 'AUX'):
            subtree_start = min(t.i for t in token.subtree)
            if subtree_start > 0 and (subtree_start - 1) not in split_after:
                split_after.add(subtree_start - 1)
                boundary_set.add(subtree_start)

    edus = []
    current_tokens = []
    for i, token in enumerate(tokens):
        current_tokens.append(token)
        if i in split_after:
            text = "".join(t.text_with_ws for t in current_tokens).strip()
            if text:
                edus.append(text)
            current_tokens = []
    if current_tokens:
        text = "".join(t.text_with_ws for t in current_tokens).strip()
        if text:
            edus.append(text)

    return edus, boundary_set


def highlight_rule_edu(edu_text):
    """高亮规则基线 EDU 中的边界触发词"""
    words = edu_text.split()
    result = []
    for w in words:
        clean = w.strip('.,;!?()"\'')
        if w in SPLIT_PUNCTS or w.rstrip() in SPLIT_PUNCTS:
            result.append(f'<span class="boundary-token">{_escape(w)}</span>')
        elif (w.endswith(',') or w.endswith(';') or w.endswith('.')
              or w.endswith('!') or w.endswith('?')):
            core = w[:-1]
            punct = w[-1]
            result.append(f'{_escape(core)}<span class="boundary-token">{_escape(punct)}</span>')
        elif clean.lower() in SCONJ_WORDS:
            result.append(f'<span class="boundary-token">{_escape(w)}</span>')
        else:
            result.append(_escape(w))
    return " ".join(result)


def highlight_gt_edu(edu_text):
    """高亮 Ground Truth EDU 末尾边界标记"""
    text = edu_text.rstrip()
    if not text:
        return _escape(edu_text)
    if text[-1] in '.,;!?:)':
        return f'{_escape(text[:-1])}<span class="gt-boundary">{_escape(text[-1])}</span>'
    if len(text) >= 2 and text[-1] in '\'"' and text[-2] in '.,;!?:':
        return f'{_escape(text[:-2])}<span class="gt-boundary">{_escape(text[-2:])}</span>'
    return _escape(edu_text)


def page_module1():
    """模块一界面"""
    st.title("模块一：话语分割（EDU 切分）")
    st.caption("对比「启发式规则基线切分」与「NeuralEDUSeg 真实标注（Ground Truth）」，验证 BiLSTM-CRF 神经网络话语分割效果。")

    sample_label = st.selectbox("选择样本文档", list(SAMPLE_OPTIONS.keys()))
    file_id = SAMPLE_OPTIONS[sample_label]

    raw_text, gt_edus, err = fetch_sample(file_id)
    if err:
        st.warning(f"网络请求失败（{err}），使用内置 fallback 样本数据。")
        raw_text = FALLBACK_TEXT
        gt_edus = FALLBACK_GT_EDUS

    paragraphs = [p.strip() for p in raw_text.split('\n\n') if p.strip()]
    if len(paragraphs) > 3:
        raw_text_display = '\n\n'.join(paragraphs[:3])
        st.info(f"原文共 {len(paragraphs)} 段，为演示清晰仅展示前 3 段。")
    else:
        raw_text_display = raw_text

    st.subheader("原文文本")
    st.text(raw_text_display)
    st.markdown("---")

    nlp = load_spacy_model()
    doc = nlp(raw_text_display)
    rule_edus, _ = rule_based_edu_split(doc)

    if len(paragraphs) > 3:
        display_len = len(raw_text_display)
        filtered_gt, char_count = [], 0
        for edu in gt_edus:
            char_count += len(edu)
            if char_count > display_len * 1.3:
                break
            filtered_gt.append(edu)
        gt_edus_display = filtered_gt
    else:
        gt_edus_display = gt_edus

    st.subheader("切分结果对比")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 规则基线切分结果")
        for idx, edu in enumerate(rule_edus, 1):
            st.markdown(
                f'<div class="edu-card"><span class="edu-index">EDU {idx}</span> '
                f'{highlight_rule_edu(edu)}</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown("#### NeuralEDUSeg 真实标注结果")
        for idx, edu in enumerate(gt_edus_display, 1):
            st.markdown(
                f'<div class="edu-card"><span class="edu-index">EDU {idx}</span> '
                f'{highlight_gt_edu(edu)}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("统计对比")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="stats-box"><b>规则基线 EDU 数量</b><br/>'
            f'<span style="font-size:1.8em;color:#ff6b6b;">{len(rule_edus)}</span></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="stats-box"><b>真实标注 EDU 数量</b><br/>'
            f'<span style="font-size:1.8em;color:#51cf66;">{len(gt_edus_display)}</span></div>',
            unsafe_allow_html=True,
        )
    with c3:
        diff = len(rule_edus) - len(gt_edus_display)
        diff_label = f"+{diff}" if diff > 0 else str(diff)
        diff_color = "#ff6b6b" if diff != 0 else "#51cf66"
        st.markdown(
            f'<div class="stats-box"><b>差异（规则 - 真实）</b><br/>'
            f'<span style="font-size:1.8em;color:{diff_color};">{diff_label}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<span class="boundary-token">红色高亮</span> = 规则基线中触发切分的边界词（标点 / 从属连词）&emsp;&emsp;'
        '<span class="gt-boundary">绿色高亮</span> = 真实标注 EDU 的边界标记',
        unsafe_allow_html=True,
    )


# ############################################################
#  模块二：浅层篇章分析与显式关系提取（PDTB）
# ############################################################

# ---- PDTB 四大顶级语义分类 + 高频显式连接词词典 ----
PDTB_CONNECTIVES = {
    "Comparison": {
        "color_class": "comparison",
        "words": ["although", "but", "however", "though", "whereas", "while",
                  "nevertheless", "yet", "still", "on the other hand",
                  "in contrast", "on the contrary", "instead"],
    },
    "Contingency": {
        "color_class": "contingency",
        "words": ["because", "since", "so", "therefore", "if", "thus",
                  "as a result", "consequently", "hence", "so that",
                  "in order to", "due to", "owing to"],
    },
    "Temporal": {
        "color_class": "temporal",
        "words": ["when", "after", "before", "while", "once", "until",
                  "then", "meanwhile", "subsequently", "previously",
                  "as soon as", "by the time"],
    },
    "Expansion": {
        "color_class": "expansion",
        "words": ["and", "or", "also", "furthermore", "moreover",
                  "in addition", "for example", "for instance",
                  "indeed", "in fact", "specifically", "namely"],
    },
}

# 构建一个 (小写连接词 -> 语义类别) 的扁平查找表，多词短语排在前面优先匹配
_CONN_LOOKUP = []
for category, info in PDTB_CONNECTIVES.items():
    for w in info["words"]:
        _CONN_LOOKUP.append((w.lower(), category, info["color_class"]))
# 按长度降序排列，保证多词短语优先匹配
_CONN_LOOKUP.sort(key=lambda x: len(x[0]), reverse=True)


def find_connectives(text):
    """
    在文本中扫描所有 PDTB 显式连接词，返回匹配列表。
    每个匹配为 (start, end, matched_text, category, color_class)。
    使用贪心最长匹配，避免重叠。
    """
    text_lower = text.lower()
    matches = []
    occupied = set()

    for conn_word, category, color_class in _CONN_LOOKUP:
        start = 0
        while True:
            pos = text_lower.find(conn_word, start)
            if pos == -1:
                break
            end = pos + len(conn_word)

            # 检查是否为完整单词边界
            left_ok = (pos == 0 or not text_lower[pos - 1].isalpha())
            right_ok = (end == len(text_lower) or not text_lower[end].isalpha())

            if left_ok and right_ok:
                # 检查是否与已匹配区间重叠
                span = set(range(pos, end))
                if not span & occupied:
                    matches.append((pos, end, text[pos:end], category, color_class))
                    occupied |= span

            start = pos + 1

    matches.sort(key=lambda x: x[0])
    return matches


def build_highlighted_sentence(text, matches):
    """
    根据连接词匹配结果，生成带高亮标注的 HTML。
    连接词加粗高亮并附带语义类别标签。
    """
    if not matches:
        return _escape(text)

    html_parts = []
    prev_end = 0
    for start, end, matched, category, color_class in matches:
        if start > prev_end:
            html_parts.append(_escape(text[prev_end:start]))
        html_parts.append(
            f'<span class="conn-{color_class}">{_escape(matched)}</span>'
            f'<span class="conn-tag tag-{color_class}">{category.upper()}</span>'
        )
        prev_end = end
    if prev_end < len(text):
        html_parts.append(_escape(text[prev_end:]))
    return "".join(html_parts)


def extract_arg1_arg2(text, matches):
    """
    以第一个识别到的显式连接词为分割边界，提取 Arg1 和 Arg2。
    结合破折号、逗号等标点做清理。
    返回列表 [(connective, category, color_class, arg1, arg2), ...]
    """
    if not matches:
        return []

    results = []
    for start, end, matched, category, color_class in matches:
        # Arg1：连接词之前的文本
        arg1 = text[:start].strip()
        # Arg2：连接词之后的文本
        arg2 = text[end:].strip()

        # 清理 Arg1 末尾的破折号、逗号等标点
        arg1 = arg1.rstrip(' ,;-\u2014\u2013')
        # 清理 Arg2 开头的标点
        arg2 = arg2.lstrip(' ,;-\u2014\u2013')

        if arg1 and arg2:
            results.append((matched, category, color_class, arg1, arg2))

    return results


def page_module2():
    """模块二界面"""
    st.title("模块二：浅层篇章分析与显式关系提取")
    st.caption("基于 PDTB 篇章关系理论，自动识别显式连接词、语义分类，并提取 Arg1 / Arg2 论元。")

    # ---- 连接词词典图例 ----
    st.markdown("**PDTB 四大语义分类图例：**")
    legend_html = ""
    for cat, info in PDTB_CONNECTIVES.items():
        cc = info["color_class"]
        legend_html += (
            f'<span class="legend-item">'
            f'<span class="conn-{cc}">&nbsp;{cat}&nbsp;</span> '
            f'{", ".join(info["words"][:5])}...'
            f'</span>'
        )
    st.markdown(legend_html, unsafe_allow_html=True)

    st.markdown("---")

    # ---- 文本输入 ----
    default_text = (
        "Third-quarter sales in Europe were exceptionally strong, "
        "boosted by promotional programs and new products - "
        "although weaker foreign currencies reduced the company's earnings."
    )
    user_text = st.text_area(
        "请输入要分析的英文文本：",
        value=default_text,
        height=120,
    )
    analyze_btn = st.button("开始分析", type="primary")

    if not analyze_btn and not user_text:
        st.info("请在上方输入文本并点击「开始分析」。")
        return

    text = user_text.strip()
    if not text:
        st.warning("输入文本为空，请输入有效文本。")
        return

    # ---- 连接词识别 ----
    matches = find_connectives(text)

    st.markdown("---")

    # ---- 原文高亮视图 ----
    st.subheader("原文连接词高亮标注")
    highlighted_html = build_highlighted_sentence(text, matches)
    st.markdown(
        f'<div class="relation-card" style="font-size:1.1em;line-height:1.8;">'
        f'{highlighted_html}</div>',
        unsafe_allow_html=True,
    )

    if not matches:
        st.info("未在文本中识别到 PDTB 显式连接词。可尝试包含 although / because / however 等词的句子。")
        return

    st.markdown(f"共识别到 **{len(matches)}** 个显式连接词。")

    st.markdown("---")

    # ---- Arg1 / Arg2 论元提取与展示 ----
    st.subheader("篇章关系论元分割（Arg1 / Arg2）")

    relations = extract_arg1_arg2(text, matches)

    if not relations:
        st.info("未能提取有效的 Arg1 / Arg2 论元对。")
        return

    for i, (conn, category, color_class, arg1, arg2) in enumerate(relations):
        st.markdown(
            f'<div class="relation-card">'
            f'<div style="margin-bottom:8px;">'
            f'<b>关系 {i + 1}</b> &mdash; '
            f'连接词：<span class="conn-{color_class}">&nbsp;{_escape(conn)}&nbsp;</span> '
            f'<span class="conn-tag tag-{color_class}">{category.upper()}</span>'
            f'</div>'
            # Arg1
            f'<div class="arg-card arg1-card">'
            f'<span class="arg-label arg1-label">Arg1</span><br/>'
            f'{_escape(arg1)}'
            f'</div>'
            # Arg2
            f'<div class="arg-card arg2-card">'
            f'<span class="arg-label arg2-label">Arg2</span><br/>'
            f'{_escape(arg2)}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ---- 统计信息 ----
    st.markdown("---")
    st.subheader("识别统计")
    cat_counts = {}
    for _, _, _, cat, _ in matches:
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    cols = st.columns(len(cat_counts) if cat_counts else 1)
    for idx, (cat, count) in enumerate(cat_counts.items()):
        cc = PDTB_CONNECTIVES[cat]["color_class"]
        with cols[idx]:
            st.markdown(
                f'<div class="stats-box">'
                f'<b>{cat}</b><br/>'
                f'<span style="font-size:1.8em;" class="conn-{cc}">{count}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ############################################################
#  模块三：指代消解可视化（E2E-COREF）
# ############################################################

# 柔和、可区分的指代簇背景色（HSL 调色板，饱和度适中、亮度高）
CLUSTER_COLORS = [
    "#b2f2bb",  # 浅绿
    "#a5d8ff",  # 浅蓝
    "#ffec99",  # 浅黄
    "#fcc2d7",  # 浅粉
    "#d0bfff",  # 浅紫
    "#ffd8a8",  # 浅橙
    "#99e9f2",  # 浅青
    "#eebefa",  # 浅洋红
    "#c3fae8",  # 薄荷绿
    "#ffe066",  # 明黄
]


@st.cache_resource(show_spinner="正在加载 fastcoref 指代消解模型（首次约 30 秒）...")
def load_coref_model():
    """加载 fastcoref 的 FCoref 轻量模型"""
    model = FCoref(device="cpu")
    return model


def run_coreference(model, text):
    """
    对输入文本执行指代消解，返回 (clusters_str, clusters_spans)。
    clusters_str: 每个簇中的 mention 文本列表，如 [['Barack Obama', 'He', 'His'], ...]
    clusters_spans: 每个簇中的 mention 字符偏移，如 [[(0,12), (58,60), ...], ...]
    """
    preds = model.predict(texts=[text])
    clusters_str = preds[0].get_clusters(as_strings=True)
    clusters_spans = preds[0].get_clusters(as_strings=False)
    return clusters_str, clusters_spans


def build_coref_highlighted_html(text, clusters_spans):
    """
    根据指代簇的字符偏移，在原文中用同色背景高亮所有 mention。
    处理可能的区间重叠（保留外层）。
    """
    # 构建 (start, end, cluster_idx) 列表
    annotations = []
    for cidx, spans in enumerate(clusters_spans):
        for start, end in spans:
            annotations.append((start, end, cidx))
    # 按 start 升序排列，start 相同时按 end 降序（长区间优先）
    annotations.sort(key=lambda x: (x[0], -x[1]))

    # 去除完全被覆盖的重叠区间
    filtered = []
    max_end = -1
    for start, end, cidx in annotations:
        if start >= max_end:
            filtered.append((start, end, cidx))
            max_end = end
        elif end > max_end:
            filtered.append((start, end, cidx))
            max_end = end

    # 按 start 排序后逐段渲染
    filtered.sort(key=lambda x: x[0])
    html_parts = []
    prev_end = 0
    for start, end, cidx in filtered:
        if start < prev_end:
            continue
        color = CLUSTER_COLORS[cidx % len(CLUSTER_COLORS)]
        if start > prev_end:
            html_parts.append(_escape(text[prev_end:start]))
        mention_text = _escape(text[start:end])
        html_parts.append(
            f'<span style="background:{color};padding:2px 4px;border-radius:3px;'
            f'border-bottom:2px solid {color};" '
            f'title="Cluster {cidx + 1}">'
            f'<b>{mention_text}</b></span>'
        )
        prev_end = end
    if prev_end < len(text):
        html_parts.append(_escape(text[prev_end:]))
    return "".join(html_parts)


def page_module3():
    """模块三界面"""
    st.title("模块三：指代消解可视化")
    st.caption(
        "基于 fastcoref（E2E-COREF 端到端神经网络模型），自动识别文本中的指代簇，"
        "同一实体的所有表述用相同颜色高亮标记。"
    )

    # ---- 文本输入 ----
    default_text = (
        "Barack Obama was the 44th president of the United States. "
        "He was born in Hawaii. "
        "His wife is Michelle Obama, and they have two daughters."
    )
    user_text = st.text_area(
        "请输入要分析的英文文本（支持段落级输入）：",
        value=default_text,
        height=140,
        key="coref_input",
    )
    analyze_btn = st.button("执行指代消解", type="primary", key="coref_btn")

    if not analyze_btn and not user_text:
        st.info("请在上方输入文本并点击「执行指代消解」。")
        return

    text = user_text.strip()
    if not text:
        st.warning("输入文本为空，请输入有效文本。")
        return

    # ---- 加载模型并执行推理 ----
    model = load_coref_model()

    with st.spinner("正在分析指代关系..."):
        try:
            clusters_str, clusters_spans = run_coreference(model, text)
        except Exception as e:
            st.error(f"指代消解推理失败：{e}")
            return

    if not clusters_str:
        st.info("未在文本中检测到指代关系。可尝试包含代词（He / She / They / His / Her 等）的段落。")
        return

    st.markdown("---")

    # ---- 原文高亮渲染 ----
    st.subheader("原文指代高亮")
    highlighted_html = build_coref_highlighted_html(text, clusters_spans)
    st.markdown(
        f'<div class="coref-text-box">{highlighted_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ---- 指代簇结构化列表 ----
    st.subheader("指代簇（Coreference Clusters）")
    for cidx, mentions in enumerate(clusters_str):
        color = CLUSTER_COLORS[cidx % len(CLUSTER_COLORS)]
        # 簇标签
        mentions_html = "".join(
            f'<span class="mention-tag" style="background:{color};">'
            f'{_escape(m)}</span>'
            for m in mentions
        )
        st.markdown(
            f'<div class="cluster-card">'
            f'<span class="cluster-label" style="background:{color};color:#333;">'
            f'Cluster {cidx + 1}</span>'
            f'<span style="color:#868e96;font-size:0.85em;margin-left:8px;">'
            f'({len(mentions)} 个表述)</span>'
            f'<br/>{mentions_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ---- 统计 ----
    st.markdown("---")
    st.subheader("统计信息")
    total_mentions = sum(len(c) for c in clusters_str)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="stats-box">'
            f'<b>指代簇数量</b><br/>'
            f'<span style="font-size:1.8em;color:#5c7cfa;">{len(clusters_str)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="stats-box">'
            f'<b>总 Mention 数量</b><br/>'
            f'<span style="font-size:1.8em;color:#5c7cfa;">{total_mentions}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ############################################################
#  主入口：侧边栏模块导航
# ############################################################
def main():
    st.sidebar.title("篇章分析演示系统")
    module = st.sidebar.radio(
        "选择模块",
        [
            "模块一：话语分割（EDU 切分）",
            "模块二：浅层篇章分析（PDTB）",
            "模块三：指代消解可视化",
        ],
        index=0,
    )

    if module.startswith("模块一"):
        page_module1()
    elif module.startswith("模块二"):
        page_module2()
    elif module.startswith("模块三"):
        page_module3()


if __name__ == "__main__":
    main()
