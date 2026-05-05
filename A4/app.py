import streamlit as st
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.wsd import lesk
import torch
from transformers import BertTokenizer, BertModel
import spacy
from spacy import displacy
import streamlit.components.v1 as components

nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# ---------------------------------------------------------------------------
# 模型缓存
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="正在加载 BERT 模型 (bert-base-uncased)，首次可能需要下载…")
def load_bert():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="正在加载 spaCy 模型 (en_core_web_sm)…")
def load_spacy():
    return spacy.load("en_core_web_sm")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def get_target_embedding(sentence: str, target_word: str, tokenizer, model):
    """提取目标词在句子中的 BERT 上下文向量。
    处理 subword 拆分：若目标词被拆为多个 subtoken，取均值。
    """
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=512)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    target_lower = target_word.lower()
    target_indices = []
    i = 0
    while i < len(tokens):
        if tokens[i] == target_lower:
            target_indices.append(i)
            break
        if tokens[i] == target_lower or tokens[i].replace("##", "") == target_lower:
            target_indices.append(i)
            break
        # 处理 subword：拼接连续 token 看是否匹配
        if tokens[i].startswith("##"):
            i += 1
            continue
        combined = tokens[i]
        start_idx = i
        j = i + 1
        while j < len(tokens) and tokens[j].startswith("##"):
            combined += tokens[j][2:]
            j += 1
        if combined == target_lower:
            target_indices = list(range(start_idx, j))
            break
        i += 1

    if not target_indices:
        for idx, tok in enumerate(tokens):
            if target_lower in tok.replace("##", ""):
                target_indices.append(idx)
                break

    if not target_indices:
        return None, tokens

    with torch.no_grad():
        outputs = model(**inputs)
    hidden_states = outputs.last_hidden_state[0]
    target_vectors = hidden_states[target_indices]
    embedding = target_vectors.mean(dim=0)
    return embedding, tokens


def cosine_sim(v1, v2):
    return torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()


def extract_srl(doc):
    """基于 spaCy 依存分析的启发式 SRL 提取。"""
    results = []

    loc_preps = {"in", "at", "on", "by", "near", "from", "into", "across", "through", "over", "around"}

    for token in doc:
        if token.pos_ == "VERB" and token.dep_ in ("ROOT", "relcl", "advcl", "conj"):
            predicate = token.text

            a0 = None
            a1 = None
            am_loc = None
            am_tmp = None

            for child in token.children:
                if child.dep_ == "nsubj" or child.dep_ == "nsubjpass":
                    subtree_text = " ".join([t.text for t in child.subtree])
                    a0 = subtree_text

                if child.dep_ in ("dobj", "attr", "oprd"):
                    subtree_text = " ".join([t.text for t in child.subtree])
                    a1 = subtree_text

                if child.dep_ == "prep":
                    pobj_tokens = [t for t in child.children if t.dep_ == "pobj"]
                    if pobj_tokens:
                        pobj = pobj_tokens[0]
                        phrase = " ".join([t.text for t in child.subtree])

                        is_loc = (
                            child.text.lower() in loc_preps
                            and any(e.label_ in ("GPE", "LOC", "FAC") for e in doc.ents if pobj.idx <= e.start_char < pobj.idx + len(pobj.text))
                        )
                        if not is_loc:
                            is_loc = child.text.lower() in loc_preps and pobj.ent_type_ in ("GPE", "LOC", "FAC")

                        is_time = pobj.ent_type_ in ("DATE", "TIME")
                        if not is_time:
                            is_time = any(
                                e.label_ in ("DATE", "TIME")
                                for e in doc.ents
                                if any(t.i >= e.start and t.i < e.end for t in child.subtree)
                            )

                        if is_loc:
                            am_loc = phrase
                        elif is_time:
                            am_tmp = phrase
                        elif child.text.lower() in loc_preps:
                            am_loc = phrase

                if child.dep_ in ("npadvmod", "tmod", "advmod"):
                    ent_match = [e for e in doc.ents if child.idx >= e.start_char and child.idx < e.end_char]
                    if ent_match and ent_match[0].label_ in ("DATE", "TIME"):
                        am_tmp = " ".join([t.text for t in child.subtree])

            # 补充：在 token 的子树之外查找时间状语
            if am_tmp is None:
                for ent in doc.ents:
                    if ent.label_ in ("DATE", "TIME"):
                        am_tmp = ent.text

            # 补充：如果 A1 仍为空，尝试被动语态下的 nsubjpass
            if a1 is None:
                for child in token.children:
                    if child.dep_ == "nsubjpass":
                        a1 = " ".join([t.text for t in child.subtree])

            results.append({
                "A0 (施事者)": a0 if a0 else "None",
                "Predicate (谓词)": predicate,
                "A1 (受事者)": a1 if a1 else "None",
                "AM-LOC (地点)": am_loc if am_loc else "None",
                "AM-TMP (时间)": am_tmp if am_tmp else "None",
            })

    return results


# ---------------------------------------------------------------------------
# 页面配置
# ---------------------------------------------------------------------------

st.set_page_config(page_title="NLP 词义消歧与语义角色标注", layout="wide")
st.title("NLP 词义消歧与语义角色标注")

tab1, tab2 = st.tabs([
    "模块1: 词义消歧 (WSD) 对比测试",
    "模块2: 语义角色标注 (SRL) 提取与可视化",
])

# ---------------------------------------------------------------------------
# 模块 1：词义消歧 (WSD) 对比测试
# ---------------------------------------------------------------------------
with tab1:
    st.header("词义消歧 (WSD) 对比测试")

    st.subheader("输入")
    sentence1 = st.text_input(
        "输入包含多义词的句子",
        value="I went to the bank to deposit my money.",
        key="wsd_sent1",
    )
    target_word = st.text_input(
        "输入需要消歧的目标多义词",
        value="bank",
        key="wsd_target",
    )

    if sentence1.strip() and target_word.strip():
        target = target_word.strip().lower()

        # ---- Lesk 算法 ----
        st.subheader("1. 传统词义消歧 — Lesk 算法")
        tokens1 = word_tokenize(sentence1)
        synset = lesk(tokens1, target)
        if synset:
            st.markdown(f"**预测 Synset**: `{synset.name()}`")
            st.markdown(f"**英文定义 (Definition)**: {synset.definition()}")
        else:
            st.warning(f"Lesk 算法未能为 '{target}' 找到匹配的 Synset。")

        # ---- BERT 上下文向量 ----
        st.subheader("2. 上下文词向量表示 — BERT")
        tokenizer, bert_model = load_bert()

        emb1, tokens_list1 = get_target_embedding(sentence1, target, tokenizer, bert_model)
        if emb1 is not None:
            st.markdown(f"**句子 1 BERT 分词结果**: `{tokens_list1}`")
            st.markdown(f"**目标词 '{target}' 的上下文向量（前 10 维）**：")
            st.code(np.round(emb1[:10].numpy(), 6).tolist())
        else:
            st.error(f"无法在 BERT 分词结果中找到目标词 '{target}'。")

        # ---- 对比验证 ----
        st.subheader("3. 对比验证 — 双句余弦相似度")
        sentence2 = st.text_input(
            "输入第二个包含相同多义词的句子",
            value="I sat by the river bank.",
            key="wsd_sent2",
        )

        if sentence2.strip():
            emb2, tokens_list2 = get_target_embedding(sentence2, target, tokenizer, bert_model)
            if emb2 is not None:
                st.markdown(f"**句子 2 BERT 分词结果**: `{tokens_list2}`")
                st.markdown(f"**目标词 '{target}' 的上下文向量（前 10 维）**：")
                st.code(np.round(emb2[:10].numpy(), 6).tolist())

                similarity = cosine_sim(emb1, emb2)
                st.metric(
                    label=f"两个句子中 '{target}' 的余弦相似度",
                    value=f"{similarity:.4f}",
                )
                if similarity > 0.9:
                    st.info("相似度较高，说明两个句子中该词的语义较为接近。")
                elif similarity > 0.7:
                    st.info("相似度中等，两个句子中该词的语义有一定差异。")
                else:
                    st.info("相似度较低，说明两个句子中该词的语义存在明显差异（可能为不同词义）。")
            else:
                st.error(f"无法在句子 2 的 BERT 分词结果中找到目标词 '{target}'。")

# ---------------------------------------------------------------------------
# 模块 2：语义角色标注 (SRL) 提取与可视化
# ---------------------------------------------------------------------------
with tab2:
    st.header("语义角色标注 (SRL) 提取与可视化")

    st.subheader("输入")
    srl_sentence = st.text_input(
        "输入一个英文句子",
        value="Apple is manufacturing new smartphones in China this year.",
        key="srl_input",
    )

    if srl_sentence.strip():
        nlp = load_spacy()
        doc = nlp(srl_sentence.strip())

        # ---- SRL 提取 ----
        st.subheader("1. 语义角色标注结果")
        srl_results = extract_srl(doc)

        if srl_results:
            df = pd.DataFrame(srl_results)
            st.table(df)
        else:
            st.warning("未能从该句子中提取到谓词及其语义角色。")

        # ---- displaCy 可视化 ----
        st.subheader("2. 依存句法分析可视化")
        dep_html = displacy.render(doc, style="dep", options={"compact": True, "distance": 100})
        dep_html = f'<div style="overflow-x: auto; padding: 20px 0;">{dep_html}</div>'
        components.html(dep_html, height=450, scrolling=True)
