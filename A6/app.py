"""A6 - NLP 语言模型实验台 (Streamlit)

四个标签页：
1. n-gram 语言模型 + 加一平滑
2. 从零训练字符级 RNN-LM
3. BERT vs GPT-2 预训练对比
4. GPT-2 困惑度 (PPL) 计算器
"""

# ===== 必须在 import transformers 之前设置 HuggingFace 镜像 =====
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

import math
import string
import time
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# 全局配置
# ============================================================
st.set_page_config(
    page_title="NLP 语言模型实验台",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("📚 NLP 语言模型实验台")
st.caption(
    "n-gram · 字符级 RNN · BERT/GPT-2 对比 · 困惑度评估  |  基于 Streamlit + NLTK + PyTorch + Transformers"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ n-gram 与平滑",
        "2️⃣ 从零训练 RNN-LM",
        "3️⃣ BERT vs GPT-2",
        "4️⃣ 困惑度 PPL",
    ]
)


# ============================================================
# 公用缓存函数
# ============================================================
@st.cache_resource(show_spinner="正在准备 NLTK 数据 (首次需要联网)...")
def ensure_nltk_data() -> bool:
    """下载 NLTK 必要数据，仅在第一次执行。"""
    import nltk

    for pkg in ["punkt", "punkt_tab", "reuters"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    return True


@st.cache_resource(show_spinner="加载 NLTK reuters 语料...")
def load_reuters_text(max_files: int = 200) -> str:
    """加载部分 reuters 语料，避免数据过大拖慢演示。"""
    ensure_nltk_data()
    from nltk.corpus import reuters

    file_ids = reuters.fileids()[:max_files]
    chunks = [reuters.raw(fid) for fid in file_ids]
    return "\n".join(chunks)


@st.cache_resource(show_spinner="加载 BERT (bert-base-uncased)...")
def load_bert():
    from transformers import BertForMaskedLM, BertTokenizer

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForMaskedLM.from_pretrained("bert-base-uncased")
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="加载 GPT-2 (gpt2)...")
def load_gpt2():
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return tokenizer, model


# ============================================================
# Tab 1: n-gram 语言模型 + 加一平滑
# ============================================================
def preprocess_text_to_sentences(raw_text: str) -> List[List[str]]:
    """文本 → 分句 → 分词 → 小写 → 去标点 → 加 <s>/</s>。"""
    import nltk

    ensure_nltk_data()
    sentences = nltk.sent_tokenize(raw_text)
    punct_set = set(string.punctuation)
    cleaned: List[List[str]] = []
    for sent in sentences:
        toks = nltk.word_tokenize(sent.lower())
        toks = [t for t in toks if t not in punct_set and any(c.isalnum() for c in t)]
        if not toks:
            continue
        toks = ["<s>", "<s>"] + toks + ["</s>"]
        cleaned.append(toks)
    return cleaned


def build_ngram_counts(
    sentences: List[List[str]],
) -> Tuple[Counter, Counter, Counter, set]:
    """统计 unigram / bigram / trigram / 词表。"""
    from nltk.util import ngrams

    uni = Counter()
    bi = Counter()
    tri = Counter()
    vocab = set()

    for toks in sentences:
        uni.update(toks)
        bi.update(ngrams(toks, 2))
        tri.update(ngrams(toks, 3))
        vocab.update(toks)

    return uni, bi, tri, vocab


def trigram_sentence_logprob(
    sentence: str,
    bi_counts: Counter,
    tri_counts: Counter,
    vocab_size: int,
    smoothing: bool,
) -> Tuple[float, List[Dict]]:
    """计算 trigram 句子对数概率 (链式法则)，并返回每个 trigram 的明细。

    返回 (log_prob, detail_rows)。当出现零概率且未平滑时，log_prob 为 -inf。
    """
    import nltk

    toks = nltk.word_tokenize(sentence.lower())
    punct_set = set(string.punctuation)
    toks = [t for t in toks if t not in punct_set and any(c.isalnum() for c in t)]
    toks = ["<s>", "<s>"] + toks + ["</s>"]

    log_prob = 0.0
    rows: List[Dict] = []
    for i in range(2, len(toks)):
        w_i_2, w_i_1, w_i = toks[i - 2], toks[i - 1], toks[i]
        tri_key = (w_i_2, w_i_1, w_i)
        bi_key = (w_i_2, w_i_1)
        c_tri = tri_counts.get(tri_key, 0)
        c_bi = bi_counts.get(bi_key, 0)
        if smoothing:
            prob = (c_tri + 1) / (c_bi + vocab_size) if (c_bi + vocab_size) > 0 else 0.0
        else:
            prob = (c_tri / c_bi) if c_bi > 0 else 0.0

        if prob > 0:
            log_prob += math.log(prob)
        else:
            log_prob = float("-inf")
        rows.append(
            {
                "Trigram": f"({w_i_2}, {w_i_1}) → {w_i}",
                "count(tri)": c_tri,
                "count(bi)": c_bi,
                "概率": prob,
                "命中": "✅" if c_tri > 0 else "❌",
            }
        )
    return log_prob, rows


with tab1:
    st.header("基于统计的 n-gram 语言模型")
    st.markdown(
        "构建 **Trigram** 模型（兼容 Bigram 统计），支持 **Add-one (Laplace) Smoothing**，"
        "用以解决零概率问题。"
    )

    with st.expander("📁 1. 选择 / 输入语料", expanded=True):
        source = st.radio(
            "语料来源",
            ["手动输入英文短文", "加载 NLTK reuters 新闻语料 (前 200 篇)"],
            horizontal=True,
            key="t1_source",
        )

        default_corpus = (
            "Natural language processing is a fascinating field of artificial intelligence. "
            "It enables computers to understand human language. "
            "Statistical language models predict the probability of word sequences. "
            "Trigram models look at two previous words to predict the next one. "
            "Smoothing techniques help to avoid zero probabilities for unseen sequences."
        )

        if source.startswith("手动"):
            corpus_text = st.text_area(
                "请输入英文语料 (建议 ≥ 5 句)",
                value=default_corpus,
                height=160,
                key="t1_corpus",
            )
        else:
            with st.spinner("加载 reuters 语料..."):
                corpus_text = load_reuters_text(200)
            st.success(f"已加载 reuters 语料，共 {len(corpus_text):,} 字符。")
            with st.expander("预览前 500 字符"):
                st.text(corpus_text[:500])

    if not corpus_text or not corpus_text.strip():
        st.warning("请输入语料后继续。")
        st.stop()

    with st.spinner("构建 n-gram 统计..."):
        sentences = preprocess_text_to_sentences(corpus_text)
        uni_counts, bi_counts, tri_counts, vocab = build_ngram_counts(sentences)

    st.subheader("📊 模型基础信息")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("句子数", f"{len(sentences):,}")
    c2.metric("总词量 (含特殊符)", f"{sum(uni_counts.values()):,}")
    c3.metric("词表大小 V", f"{len(vocab):,}")
    c4.metric("Trigram 类型数", f"{len(tri_counts):,}")

    st.subheader("🔝 Trigram 频次 Top-20")
    top_tri = tri_counts.most_common(20)
    df_top = pd.DataFrame(
        [
            {
                "Trigram": " ".join(k),
                "Count": v,
            }
            for k, v in top_tri
        ]
    )
    st.dataframe(df_top, use_container_width=True, hide_index=True)

    st.subheader("✏️ 2. 输入待计算句子")
    test_sentence = st.text_input(
        "英文句子",
        value="natural language processing is fascinating",
        key="t1_test",
    )
    smoothing = st.checkbox("启用加一平滑 (Add-one / Laplace)", value=False, key="t1_smooth")

    if test_sentence.strip():
        st.subheader("🔍 3. 计算结果")

        import nltk

        toks_disp = nltk.word_tokenize(test_sentence.lower())
        st.markdown("**分词结果：**")
        st.code(toks_disp)

        log_prob_raw, rows_raw = trigram_sentence_logprob(
            test_sentence, bi_counts, tri_counts, len(vocab), smoothing=False
        )
        log_prob_smooth, rows_smooth = trigram_sentence_logprob(
            test_sentence, bi_counts, tri_counts, len(vocab), smoothing=True
        )

        rows_show = rows_smooth if smoothing else rows_raw
        df_detail = pd.DataFrame(rows_show)
        df_detail["概率"] = df_detail["概率"].map(lambda x: f"{x:.6e}")
        st.markdown("**每个 trigram 的命中情况与概率：**")
        st.dataframe(df_detail, use_container_width=True, hide_index=True)

        has_zero = any(r["count(tri)"] == 0 for r in rows_raw)

        if has_zero:
            st.warning("⚠️ 检测到未在语料中出现的 trigram，触发零概率！")
            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("##### 🔴 未平滑 (原始)")
                st.metric("句子概率 P(s)", "0.0000")
                st.metric("log P(s)", "-∞")
            with col_right:
                prob_smooth = math.exp(log_prob_smooth) if log_prob_smooth != float("-inf") else 0.0
                st.markdown("##### 🟢 加一平滑")
                st.metric("句子概率 P(s)", f"{prob_smooth:.4e}")
                st.metric("log P(s)", f"{log_prob_smooth:.4f}")
            st.info(
                "加一平滑公式：P(w_i | w_{i-2}, w_{i-1}) = (count(tri) + 1) / (count(bi) + V)，"
                f"其中 V = {len(vocab)}。"
            )
        else:
            prob_used = (
                math.exp(log_prob_smooth if smoothing else log_prob_raw)
                if (log_prob_smooth if smoothing else log_prob_raw) != float("-inf")
                else 0.0
            )
            log_used = log_prob_smooth if smoothing else log_prob_raw
            c1, c2 = st.columns(2)
            c1.metric("句子概率 P(s)", f"{prob_used:.4e}")
            c2.metric("log P(s)", f"{log_used:.4f}")


# ============================================================
# Tab 2: 从零训练字符级 RNN-LM
# ============================================================
def _build_char_dataset(text: str, seq_length: int = 25):
    """构造字符级训练对：返回 (X, Y, char2idx, idx2char)。"""
    import torch

    chars = sorted(set(text))
    char2idx = {c: i for i, c in enumerate(chars)}
    idx2char = {i: c for c, i in char2idx.items()}

    data = [char2idx[c] for c in text]
    inputs, targets = [], []
    for i in range(0, len(data) - seq_length):
        inputs.append(data[i : i + seq_length])
        targets.append(data[i + 1 : i + seq_length + 1])
    X = torch.tensor(inputs, dtype=torch.long)
    Y = torch.tensor(targets, dtype=torch.long)
    return X, Y, char2idx, idx2char


def _make_rnn_model(vocab_size: int, hidden_size: int, rnn_type: str):
    import torch.nn as nn

    class CharRNN(nn.Module):
        def __init__(self, vocab_size, hidden_size, rnn_type):
            super().__init__()
            self.hidden_size = hidden_size
            self.rnn_type = rnn_type
            self.embed = nn.Embedding(vocab_size, hidden_size)
            if rnn_type == "LSTM":
                self.rnn = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            else:
                self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, vocab_size)

        def forward(self, x, hidden=None):
            e = self.embed(x)
            out, hidden = self.rnn(e, hidden)
            logits = self.fc(out)
            return logits, hidden

    return CharRNN(vocab_size, hidden_size, rnn_type)


def _generate_text(model, char2idx, idx2char, seed: str, length: int, temperature: float = 0.8):
    import torch

    if not seed:
        seed = next(iter(char2idx.keys()))
    valid_seed = "".join([c for c in seed if c in char2idx])
    if not valid_seed:
        valid_seed = next(iter(char2idx.keys()))
    model.eval()
    device = next(model.parameters()).device

    input_ids = torch.tensor([[char2idx[c] for c in valid_seed]], dtype=torch.long, device=device)
    hidden = None
    generated = list(valid_seed)
    with torch.no_grad():
        logits, hidden = model(input_ids, hidden)
        last = logits[:, -1, :] / max(temperature, 1e-6)
        for _ in range(length):
            probs = last.softmax(dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            next_char = idx2char[next_id.item()]
            generated.append(next_char)
            logits, hidden = model(next_id, hidden)
            last = logits[:, -1, :] / max(temperature, 1e-6)
    return "".join(generated)


with tab2:
    st.header("从零训练字符级 RNN-LM")
    st.markdown(
        "使用 PyTorch 自行搭建 `Embedding → RNN/LSTM → Linear` 模型，自回归预测下一个字符。"
    )

    default_poem = (
        "two roads diverged in a yellow wood, and sorry i could not travel both "
        "and be one traveler, long i stood and looked down one as far as i could "
        "to where it bent in the undergrowth; then took the other, as just as fair, "
        "and having perhaps the better claim, because it was grassy and wanted wear; "
        "though as for that the passing there had worn them really about the same."
    )

    train_text = st.text_area(
        "📝 训练语料 (建议 100-1000 字符)",
        value=default_poem,
        height=140,
        key="t2_text",
    )

    col_h, col_e, col_lr, col_t = st.columns(4)
    with col_h:
        hidden_size = st.slider("Hidden Size", 16, 128, 64, step=16, key="t2_hidden")
    with col_e:
        epochs = st.slider("Epochs", 10, 200, 50, step=10, key="t2_epochs")
    with col_lr:
        lr = st.slider("Learning Rate", 0.001, 0.01, 0.005, step=0.001, format="%.4f", key="t2_lr")
    with col_t:
        rnn_type = st.selectbox("RNN 类型", ["LSTM", "RNN"], index=0, key="t2_rnn_type")

    st.caption(
        f"当前超参数 → Hidden={hidden_size}, Epochs={epochs}, LR={lr:.4f}, Type={rnn_type}"
    )

    train_clicked = st.button("🚀 开始训练", type="primary", key="t2_train")

    if train_clicked:
        import torch
        import torch.nn as nn

        if len(train_text.strip()) < 30:
            st.error("语料过短，请输入至少 30 个字符。")
        else:
            seq_length = min(25, max(5, len(train_text) // 4))
            X, Y, char2idx, idx2char = _build_char_dataset(train_text, seq_length=seq_length)
            if X.shape[0] == 0:
                st.error("语料过短，无法构造训练序列。")
                st.stop()

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = _make_rnn_model(len(char2idx), hidden_size, rnn_type).to(device)
            X = X.to(device)
            Y = Y.to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            st.markdown("#### 📈 训练进度")
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            chart_placeholder = st.empty()

            losses: List[float] = []
            batch_size = min(32, X.shape[0])
            n_batches = max(1, X.shape[0] // batch_size)

            start_time = time.time()
            for ep in range(1, epochs + 1):
                model.train()
                ep_loss = 0.0
                perm = torch.randperm(X.shape[0], device=device)
                for b in range(n_batches):
                    idx = perm[b * batch_size : (b + 1) * batch_size]
                    xb, yb = X[idx], Y[idx]
                    optimizer.zero_grad()
                    logits, _ = model(xb)
                    loss = criterion(logits.reshape(-1, len(char2idx)), yb.reshape(-1))
                    loss.backward()
                    optimizer.step()
                    ep_loss += loss.item()
                avg_loss = ep_loss / n_batches
                losses.append(avg_loss)

                progress_bar.progress(ep / epochs)
                status_text.markdown(
                    f"**Epoch {ep}/{epochs}** · Loss = `{avg_loss:.4f}` · "
                    f"用时 {time.time() - start_time:.1f}s · 设备 `{device}`"
                )
                chart_df = pd.DataFrame({"loss": losses})
                chart_placeholder.line_chart(chart_df, height=240)

            st.success(f"✅ 训练完成！最终 Loss = {losses[-1]:.4f}，总用时 {time.time() - start_time:.1f}s")

            st.session_state["t2_model"] = model
            st.session_state["t2_char2idx"] = char2idx
            st.session_state["t2_idx2char"] = idx2char
            st.session_state["t2_losses"] = losses
            st.session_state["t2_trained"] = True

    st.markdown("---")
    st.subheader("✨ 文本生成")

    if not st.session_state.get("t2_trained", False):
        st.info("请先训练模型，然后在下方输入种子字符进行生成。")
    else:
        model = st.session_state["t2_model"]
        char2idx = st.session_state["t2_char2idx"]
        idx2char = st.session_state["t2_idx2char"]

        cg1, cg2, cg3 = st.columns([3, 2, 2])
        with cg1:
            seed = st.text_input("🌱 种子字符 (Seed)", value="t", key="t2_seed")
        with cg2:
            gen_len = st.slider("生成长度 (字符)", 20, 200, 50, step=10, key="t2_gen_len")
        with cg3:
            temperature = st.slider("Temperature", 0.2, 1.5, 0.8, step=0.1, key="t2_temp")

        if st.button("🎯 生成文本", key="t2_gen"):
            text_out = _generate_text(model, char2idx, idx2char, seed, gen_len, temperature)
            st.markdown("**生成结果：**")
            st.success(text_out)


# ============================================================
# Tab 3: BERT vs GPT-2
# ============================================================
with tab3:
    st.header("预训练模型机制对比")
    st.markdown(
        """
- **BERT (Masked LM)**：双向 Transformer，预测被 `[MASK]` 掩盖位置的词，能利用左右上下文。
- **GPT-2 (Causal LM)**：单向 Transformer，从左到右自回归生成下一个词，看不到未来信息。
"""
    )

    col_bert, col_gpt = st.columns(2)

    # ---------- 左：BERT ----------
    with col_bert:
        st.markdown("### 🔵 BERT (Masked Language Modeling)")
        st.caption("模型：`bert-base-uncased`")

        bert_input = st.text_area(
            "输入含 [MASK] 的句子 (必须包含 [MASK])",
            value="The man went to the [MASK] to buy some milk.",
            height=100,
            key="t3_bert_input",
        )

        if st.button("🔍 BERT 预测", key="t3_bert_btn"):
            if "[MASK]" not in bert_input:
                st.warning("⚠️ 请在句子中添加 `[MASK]` 标记！")
            else:
                import torch

                tokenizer, model = load_bert()
                inputs = tokenizer(bert_input, return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                logits = outputs.logits[0]

                mask_positions = (inputs.input_ids[0] == tokenizer.mask_token_id).nonzero(
                    as_tuple=True
                )[0]
                if len(mask_positions) == 0:
                    st.error("Tokenizer 未识别到 [MASK]，请检查输入。")
                else:
                    mask_pos = mask_positions[0].item()
                    probs = logits[mask_pos].softmax(dim=-1)
                    top5 = torch.topk(probs, k=5)
                    top_words = [tokenizer.decode([idx]).strip() for idx in top5.indices]
                    top_probs = top5.values.tolist()

                    df_bert = pd.DataFrame(
                        {
                            "Rank": list(range(1, 6)),
                            "Candidate": top_words,
                            "Probability": [round(p, 4) for p in top_probs],
                        }
                    )
                    st.markdown("**Top-5 候选词：**")
                    st.dataframe(df_bert, use_container_width=True, hide_index=True)

                    st.markdown("**Top-1 还原句：**")
                    restored = bert_input.replace("[MASK]", f"**{top_words[0]}**", 1)
                    st.success(restored)

    # ---------- 右：GPT-2 ----------
    with col_gpt:
        st.markdown("### 🟢 GPT-2 (Causal Language Modeling)")
        st.caption("模型：`gpt2`")

        gpt_input = st.text_area(
            "输入 Prompt (起始文本)",
            value="In a distant future,",
            height=100,
            key="t3_gpt_input",
        )

        if st.button("✏️ GPT-2 生成 (后续 20 词)", key="t3_gpt_btn"):
            if not gpt_input.strip():
                st.warning("请输入 Prompt。")
            else:
                import torch

                tokenizer, model = load_gpt2()
                input_ids = tokenizer.encode(gpt_input, return_tensors="pt")

                # 20 词约对应 30 token，预留余量后再按空格截断到 20 词
                with torch.no_grad():
                    output_ids = model.generate(
                        input_ids,
                        max_new_tokens=40,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                        no_repeat_ngram_size=3,
                    )
                full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

                prompt_words = gpt_input.strip().split()
                full_words = full_text.split()
                new_words = full_words[len(prompt_words) :][:20]
                final_text_words = prompt_words + new_words
                final_text = " ".join(final_text_words)

                st.markdown("**生成结果 (前 20 个新词)：**")
                st.success(final_text)
                st.markdown(
                    f"<small>Prompt: <i>{gpt_input.strip()}</i> &nbsp; · &nbsp; "
                    f"新增: <b>{' '.join(new_words)}</b></small>",
                    unsafe_allow_html=True,
                )


# ============================================================
# Tab 4: GPT-2 困惑度 (PPL)
# ============================================================
with tab4:
    st.header("GPT-2 文本困惑度计算器")
    st.caption("PPL 越低 = 模型对该句子预测越准确、语言越通顺")

    default_lines = (
        "The quick brown fox jumps over the lazy dog.\n"
        "Artificial intelligence is transforming the world.\n"
        "Colorless green ideas sleep furiously.\n"
        "asdf qwer zxcv random gibberish text here."
    )

    test_text = st.text_area(
        "📥 测试文本 (每行一句英文，自动按行分割并过滤空行)",
        value=default_lines,
        height=160,
        key="t4_text",
    )

    if st.button("📐 计算 PPL", type="primary", key="t4_btn"):
        sentences = [s.strip() for s in test_text.splitlines() if s.strip()]
        if not sentences:
            st.warning("请输入至少一句测试文本。")
        else:
            import torch

            tokenizer, model = load_gpt2()  # 复用 Tab3 缓存
            results = []

            with st.spinner(f"逐句计算中... 共 {len(sentences)} 句"):
                for sent in sentences:
                    inputs = tokenizer(sent, return_tensors="pt")
                    if inputs.input_ids.shape[1] < 2:
                        results.append(
                            {"Sentence": sent, "Loss": float("nan"), "PPL": float("nan")}
                        )
                        continue
                    with torch.no_grad():
                        outputs = model(**inputs, labels=inputs.input_ids)
                    loss_val = outputs.loss.item()
                    ppl_val = math.exp(loss_val) if loss_val < 50 else float("inf")
                    results.append({"Sentence": sent, "Loss": loss_val, "PPL": ppl_val})

            df_ppl = pd.DataFrame(results)
            df_ppl["Loss"] = df_ppl["Loss"].apply(
                lambda x: round(x, 4) if not (math.isnan(x) or math.isinf(x)) else x
            )
            df_ppl["PPL"] = df_ppl["PPL"].apply(
                lambda x: round(x, 4) if not (math.isnan(x) or math.isinf(x)) else x
            )

            st.markdown("#### 📊 计算结果")
            st.dataframe(df_ppl, use_container_width=True, hide_index=True)

            valid = df_ppl[df_ppl["PPL"].apply(lambda x: isinstance(x, (int, float)) and not (math.isnan(x) or math.isinf(x)))]
            if not valid.empty:
                cmin, cmax, cavg = st.columns(3)
                cmin.metric("最小 PPL (最通顺)", f"{valid['PPL'].min():.4f}")
                cmax.metric("最大 PPL (最不通顺)", f"{valid['PPL'].max():.4f}")
                cavg.metric("平均 PPL", f"{valid['PPL'].mean():.4f}")

    st.info(
        "**关于困惑度 (Perplexity)：**\n\n"
        "- 公式：`PPL = exp(平均交叉熵损失)`\n"
        "- 直观理解：模型在每一步预测时平均要在多少个候选词之间犹豫。\n"
        "- **PPL 越低**，说明模型对该句子预测越准确、句子越符合自然语言规律。\n"
        "- 注意：PPL 是相对指标，不同模型/分词器之间不可直接比较。"
    )
