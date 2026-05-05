import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from gensim.models import Word2Vec, FastText
import gensim.downloader as api

nltk.download("punkt_tab", quiet=True)

DEFAULT_CORPUS = (
    "Natural language processing is a subfield of artificial intelligence. "
    "It focuses on the interaction between computers and humans through language. "
    "Machine learning algorithms are widely used in NLP tasks. "
    "Deep learning has significantly improved the performance of NLP models. "
    "Word embeddings capture semantic relationships between words. "
    "Transfer learning allows models to leverage knowledge from large corpora. "
    "Text classification and sentiment analysis are common NLP applications. "
    "Named entity recognition identifies important entities in text. "
    "Language models can generate coherent and contextually relevant text. "
    "The transformer architecture revolutionized natural language understanding."
)

st.set_page_config(page_title="NLP 文本表示工具箱", layout="wide")
st.title("NLP 文本表示工具箱")

tab1, tab2, tab3, tab4 = st.tabs([
    "模块1: TF-IDF 与 LSA",
    "模块2: Word2Vec (CBOW / Skip-Gram)",
    "模块3: GloVe 词类比",
    "模块4: FastText 与 Sent2Vec",
])

# ---------------------------------------------------------------------------
# 模块 1: TF-IDF 与 LSA
# ---------------------------------------------------------------------------
with tab1:
    st.header("传统统计模型：TF-IDF 与 LSA")

    corpus_input = st.text_area(
        "请输入英文语料（多个句子）",
        value=DEFAULT_CORPUS,
        height=200,
        key="tab1_corpus",
    )

    if corpus_input.strip():
        sentences = sent_tokenize(corpus_input.strip())
        st.subheader(f"句子切分结果（共 {len(sentences)} 句）")
        for i, s in enumerate(sentences):
            st.write(f"**Doc {i + 1}:** {s}")

        # TF-IDF
        st.subheader("TF-IDF 矩阵")
        tfidf_vec = TfidfVectorizer()
        tfidf_matrix = tfidf_vec.fit_transform(sentences)
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=tfidf_vec.get_feature_names_out(),
            index=[f"Doc {i + 1}" for i in range(len(sentences))],
        )
        st.dataframe(tfidf_df.style.format("{:.3f}"), use_container_width=True)

        mean_tfidf = tfidf_matrix.mean(axis=0).A1
        top5_idx = mean_tfidf.argsort()[-5:][::-1]
        feature_names = tfidf_vec.get_feature_names_out()
        st.subheader("TF-IDF 权重最高的 5 个关键词")
        top_kw = pd.DataFrame({
            "关键词": [feature_names[i] for i in top5_idx],
            "平均 TF-IDF": [round(mean_tfidf[i], 4) for i in top5_idx],
        })
        st.table(top_kw)

        # CountVectorizer (One-hot / BoW)
        st.subheader("CountVectorizer (词袋) 矩阵")
        count_vec = CountVectorizer()
        count_matrix = count_vec.fit_transform(sentences)
        count_df = pd.DataFrame(
            count_matrix.toarray(),
            columns=count_vec.get_feature_names_out(),
            index=[f"Doc {i + 1}" for i in range(len(sentences))],
        )
        st.dataframe(count_df, use_container_width=True)

        # LSA 降维
        st.subheader("LSA 降维可视化（词汇 2D 散点图）")
        matrix_choice = st.radio(
            "选择用于 LSA 降维的矩阵",
            ["TF-IDF", "CountVectorizer"],
            horizontal=True,
            key="lsa_matrix",
        )
        chosen_matrix = tfidf_matrix if matrix_choice == "TF-IDF" else count_matrix
        chosen_names = (
            tfidf_vec.get_feature_names_out()
            if matrix_choice == "TF-IDF"
            else count_vec.get_feature_names_out()
        )

        n_features = chosen_matrix.shape[1]
        n_components = min(2, n_features)
        if n_components < 2:
            st.warning("词汇数量不足，无法降维到 2 维。")
        else:
            svd = TruncatedSVD(n_components=2, random_state=42)
            reduced = svd.fit_transform(chosen_matrix.T)

            fig, ax = plt.subplots(figsize=(10, 7))
            ax.scatter(reduced[:, 0], reduced[:, 1], alpha=0.7, edgecolors="k", s=60)
            for j, word in enumerate(chosen_names):
                ax.annotate(word, (reduced[j, 0], reduced[j, 1]),
                            fontsize=8, alpha=0.85)
            ax.set_xlabel("SVD Component 1")
            ax.set_ylabel("SVD Component 2")
            ax.set_title(f"LSA 2D Visualization (based on {matrix_choice})")
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)

# ---------------------------------------------------------------------------
# 模块 2: Word2Vec (CBOW / Skip-Gram)
# ---------------------------------------------------------------------------
with tab2:
    st.header("Word2Vec 训练与对比")

    corpus_w2v = st.text_area(
        "请输入英文语料",
        value=DEFAULT_CORPUS,
        height=200,
        key="tab2_corpus",
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        arch = st.radio("训练架构", ["CBOW", "Skip-Gram"], horizontal=True)
        sg_val = 0 if arch == "CBOW" else 1
    with col_b:
        window_size = st.slider("上下文窗口 (window)", 2, 10, 5, key="w2v_window")
    with col_c:
        vec_size = st.slider("向量维度 (vector_size)", 10, 200, 50, step=10, key="w2v_vecsize")

    min_count_val = st.slider("最低词频 (min_count)", 1, 5, 1, key="w2v_mincount")

    if corpus_w2v.strip():
        sents_w2v = sent_tokenize(corpus_w2v.strip())
        tokenized = [word_tokenize(s.lower()) for s in sents_w2v]

        w2v_model = Word2Vec(
            sentences=tokenized,
            vector_size=vec_size,
            window=window_size,
            min_count=min_count_val,
            sg=sg_val,
            epochs=100,
            seed=42,
        )

        st.success(f"Word2Vec 训练完成！词汇量: {len(w2v_model.wv)}, 架构: {arch}")

        query_word = st.text_input("输入一个单词，查找最相似的 5 个词", key="w2v_query")
        if query_word:
            word_lower = query_word.strip().lower()
            if word_lower in w2v_model.wv:
                similar = w2v_model.wv.most_similar(word_lower, topn=5)
                sim_df = pd.DataFrame(similar, columns=["相似词", "余弦相似度"])
                sim_df.index = range(1, len(sim_df) + 1)
                st.table(sim_df)
            else:
                st.error(f"'{word_lower}' 不在词汇表中，请尝试其他单词。")

        with st.expander("查看词汇表"):
            st.write(sorted(w2v_model.wv.index_to_key))

# ---------------------------------------------------------------------------
# 模块 3: GloVe 词类比
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="正在加载 GloVe 预训练模型 (glove-twitter-25)，首次可能需要下载…")
def load_glove():
    return api.load("glove-twitter-25")


with tab3:
    st.header("预训练 GloVe 模型与词类比")

    glove = load_glove()

    st.subheader("词类比计算器")
    st.markdown("**公式**: Result = Vec(A) - Vec(B) + Vec(C)")
    st.markdown("*经典示例: king - man + woman ≈ queen*")

    col1, col2, col3 = st.columns(3)
    with col1:
        word_a = st.text_input("单词 A", value="king", key="analogy_a")
    with col2:
        word_b = st.text_input("单词 B", value="man", key="analogy_b")
    with col3:
        word_c = st.text_input("单词 C", value="woman", key="analogy_c")

    if word_a and word_b and word_c:
        a, b, c = word_a.strip().lower(), word_b.strip().lower(), word_c.strip().lower()
        missing = [w for w in [a, b, c] if w not in glove]
        if missing:
            st.error(f"以下单词不在 GloVe 词汇表中: {', '.join(missing)}")
        else:
            results = glove.most_similar(positive=[a, c], negative=[b], topn=5)
            st.subheader("类比结果 (Top 5)")
            analogy_df = pd.DataFrame(results, columns=["单词", "相似度"])
            analogy_df.index = range(1, len(analogy_df) + 1)
            st.table(analogy_df)

    st.divider()
    st.subheader("词义相似度计算")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        sim_w1 = st.text_input("单词 1", value="happy", key="sim_w1")
    with col_s2:
        sim_w2 = st.text_input("单词 2", value="joyful", key="sim_w2")

    if sim_w1 and sim_w2:
        w1, w2 = sim_w1.strip().lower(), sim_w2.strip().lower()
        missing_sim = [w for w in [w1, w2] if w not in glove]
        if missing_sim:
            st.error(f"以下单词不在 GloVe 词汇表中: {', '.join(missing_sim)}")
        else:
            score = glove.similarity(w1, w2)
            st.metric(label=f"'{w1}' 与 '{w2}' 的相似度", value=f"{score:.4f}")

# ---------------------------------------------------------------------------
# 模块 4: FastText 与 Sent2Vec
# ---------------------------------------------------------------------------
with tab4:
    st.header("FastText 与 Sent2Vec")

    corpus_ft = st.text_area(
        "请输入英文语料",
        value=DEFAULT_CORPUS,
        height=200,
        key="tab4_corpus",
    )

    if corpus_ft.strip():
        sents_ft = sent_tokenize(corpus_ft.strip())
        tokenized_ft = [word_tokenize(s.lower()) for s in sents_ft]

        ft_model = FastText(
            sentences=tokenized_ft,
            vector_size=50,
            window=5,
            min_count=1,
            sg=1,
            epochs=100,
            seed=42,
        )

        w2v_model_tab4 = Word2Vec(
            sentences=tokenized_ft,
            vector_size=50,
            window=5,
            min_count=1,
            sg=1,
            epochs=100,
            seed=42,
        )

        st.success(f"FastText 和 Word2Vec 训练完成！词汇量: {len(ft_model.wv)}")

        # OOV 测试
        st.subheader("OOV（未登录词）测试")
        st.markdown("输入一个拼写错误的词，对比 Word2Vec 和 FastText 的表现。")
        oov_word = st.text_input(
            "输入测试词（如 computeer, languagee）",
            value="computeer",
            key="oov_input",
        )

        if oov_word:
            oov_lower = oov_word.strip().lower()
            col_w, col_f = st.columns(2)

            with col_w:
                st.markdown("**Word2Vec 结果**")
                try:
                    vec = w2v_model_tab4.wv[oov_lower]  # noqa: F841
                    similar_w2v = w2v_model_tab4.wv.most_similar(oov_lower, topn=5)
                    st.dataframe(
                        pd.DataFrame(similar_w2v, columns=["相似词", "余弦相似度"]),
                        use_container_width=True,
                    )
                except KeyError:
                    st.error(f"❌ Word2Vec: '{oov_lower}' 是未登录词 (OOV)，无法生成向量。")

            with col_f:
                st.markdown("**FastText 结果**")
                try:
                    similar_ft = ft_model.wv.most_similar(oov_lower, topn=5)
                    st.success(f"✅ FastText 成功为 '{oov_lower}' 计算了向量！")
                    st.dataframe(
                        pd.DataFrame(similar_ft, columns=["相似词", "余弦相似度"]),
                        use_container_width=True,
                    )
                except KeyError:
                    st.warning(f"FastText 也无法处理 '{oov_lower}'。")

        # Sent2Vec
        st.divider()
        st.subheader("Sent2Vec（均值池化）")
        st.markdown("输入两个句子，通过词向量均值池化生成句向量，计算余弦相似度。")

        sent_1 = st.text_input(
            "句子 1",
            value="Machine learning is a branch of artificial intelligence.",
            key="sent1",
        )
        sent_2 = st.text_input(
            "句子 2",
            value="Deep learning models improve natural language processing.",
            key="sent2",
        )

        def sentence_vector(sentence, model):
            tokens = word_tokenize(sentence.lower())
            vectors = [model.wv[w] for w in tokens if w in model.wv]
            if vectors:
                return np.mean(vectors, axis=0)
            return np.zeros(model.vector_size)

        def cosine_similarity(v1, v2):
            dot = np.dot(v1, v2)
            norm = np.linalg.norm(v1) * np.linalg.norm(v2)
            if norm == 0:
                return 0.0
            return dot / norm

        if sent_1.strip() and sent_2.strip():
            vec1 = sentence_vector(sent_1, ft_model)
            vec2 = sentence_vector(sent_2, ft_model)
            sim_score = cosine_similarity(vec1, vec2)

            st.metric(label="句向量余弦相似度", value=f"{sim_score:.4f}")

            with st.expander("查看句向量详情"):
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    st.markdown("**句子 1 向量（前 10 维）**")
                    st.write(vec1[:10].tolist())
                with col_v2:
                    st.markdown("**句子 2 向量（前 10 维）**")
                    st.write(vec2[:10].tolist())
