"""
NLP 句法分析可视化工具 —— Streamlit Web 应用
=============================================
功能：
  1. 依存句法分析（Dependency Parsing）：使用 spaCy + displaCy 渲染 SVG
  2. 成分句法分析（Constituency Parsing）：使用 benepar + svgling 渲染 SVG
  3. 词性标注（POS Tagging）表格展示

启动方式：
  pip install -r requirements.txt
  streamlit run app.py
"""

import subprocess
import sys
import streamlit as st

# ============================================================
# 页面全局配置（必须放在所有 Streamlit 调用之前）
# ============================================================
st.set_page_config(
    page_title="NLP 句法分析可视化",
    page_icon="🌳",
    layout="wide",  # 宽屏布局，方便展示较长的句法树
)


# ============================================================
# 自定义 CSS 样式注入
# ============================================================
def inject_custom_css():
    """向页面注入自定义 CSS，美化整体排版。"""
    st.markdown(
        """
        <style>
        /* ---------- 页面主体 ---------- */
        .block-container {
            max-width: 1100px;   /* 限制最大宽度，避免过宽 */
            padding-top: 2rem;
        }

        /* ---------- SVG 容器：支持横向滚动 ---------- */
        .svg-container {
            overflow-x: auto;          /* 句子较长时可横向滚动 */
            background: #ffffff;
            border: 1px solid #e0e0e0;
            border-radius: 12px;
            padding: 24px;
            margin: 12px 0 20px 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }
        .svg-container svg {
            display: block;
            margin: 0 auto;           /* SVG 居中 */
        }

        /* ---------- 信息卡片 ---------- */
        .info-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            border-left: 4px solid #4a90d9;
            border-radius: 8px;
            padding: 16px 20px;
            margin: 10px 0;
            font-size: 0.95rem;
            line-height: 1.6;
        }

        /* ---------- 隐藏 Streamlit 默认页脚 ---------- */
        footer {visibility: hidden;}

        /* ---------- Tab 标签美化 ---------- */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 10px 24px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 模型加载（含自动下载逻辑），使用 st.cache_resource 缓存
# ============================================================
@st.cache_resource(show_spinner=False)
def load_spacy_model():
    """
    加载 spaCy 的 en_core_web_sm 模型。
    如果本地尚未安装，自动调用 pip 下载。
    返回加载好的 nlp 对象。
    """
    import spacy

    model_name = "en_core_web_sm"
    try:
        nlp = spacy.load(model_name)
    except OSError:
        # 模型未安装，自动下载
        st.info(f"正在自动下载 spaCy 模型 **{model_name}**，请稍候…")
        subprocess.check_call(
            [sys.executable, "-m", "spacy", "download", model_name]
        )
        nlp = spacy.load(model_name)
    return nlp


@st.cache_resource(show_spinner=False)
def load_benepar_model(_nlp):
    """
    在已有的 spaCy pipeline 上挂载 benepar 成分句法分析组件。
    如果 benepar_en3 模型未下载，自动下载。
    返回添加了 benepar 的 nlp 对象。

    参数:
        _nlp: spaCy 的 Language 对象（下划线前缀让 Streamlit 跳过哈希）
    """
    import benepar  # noqa: F401 — 导入后 spaCy 才能识别 "benepar" 管道

    # 尝试添加 benepar 管道组件
    if "benepar" not in _nlp.pipe_names:
        try:
            _nlp.add_pipe("benepar", config={"model": "benepar_en3"})
        except LookupError:
            # 模型未安装，自动下载后重试
            st.info("正在自动下载 benepar 模型 **benepar_en3**，请稍候…")
            benepar.download("benepar_en3")
            _nlp.add_pipe("benepar", config={"model": "benepar_en3"})
    return _nlp


# ============================================================
# 依存句法树渲染
# ============================================================
def render_dependency_tree(doc):
    """
    使用 spaCy 的 displaCy 将依存句法树渲染为 SVG 字符串。

    参数:
        doc: spaCy 处理后的 Doc 对象
    返回:
        SVG 字符串
    """
    from spacy import displacy

    # render() 在 jupyter=False 时返回 SVG 字符串
    svg_str = displacy.render(
        doc,
        style="dep",       # 依存句法风格
        jupyter=False,
        options={
            "compact": False,   # 非紧凑模式，展示更清晰
            "bg": "transparent", # 透明背景，与页面融合
            "color": "#333333",
            "font": "Inter, Arial, sans-serif",
            "distance": 110,    # 词与词之间的距离（像素）
            "arrow_stroke": 2,
            "arrow_width": 8,
        },
    )
    return svg_str


# ============================================================
# 成分句法树渲染
# ============================================================
def render_constituency_tree(doc):
    """
    使用 benepar 获取成分句法括号表示，
    再用 svgling 渲染为 SVG 图形。

    参数:
        doc: 已经过 benepar 管道处理的 spaCy Doc 对象
    返回:
        (svg_str, bracket_str) —— SVG 字符串 和 原始括号表示法字符串
    """
    import nltk
    import svgling

    # benepar 在每个句子上添加 ._.parse_string 属性
    sentences = list(doc.sents)
    if not sentences:
        return None, ""

    # 取第一个句子的成分句法括号表示
    bracket_str = sentences[0]._.parse_string

    # 转换为 nltk Tree 对象
    tree = nltk.Tree.fromstring(bracket_str)

    # 使用 svgling 绘制树形图，返回 SVG 对象
    svg_obj = svgling.draw_tree(tree)

    # 获取 SVG 字符串（用于嵌入网页）
    svg_str = svg_obj._repr_svg_()

    return svg_str, bracket_str


# ============================================================
# 关键依存关系提取（nsubj / dobj / pobj / ROOT）
# ============================================================
# 需要关注的依存关系标签及其中文含义
KEY_DEP_LABELS = {
    "ROOT":  "根节点（谓语动词）",
    "nsubj": "名词主语",
    "dobj":  "直接宾语",
    "pobj":  "介词宾语",
}


def extract_key_dependencies(doc):
    """
    遍历 spaCy 的依存分析结果，提取 ROOT、nsubj、dobj、pobj
    四种关键依存关系及对应的单词。

    参数:
        doc: spaCy 处理后的 Doc 对象
    返回:
        list[dict] —— 每个元素包含：单词、依存标签、中文说明、中心词
    """
    rows = []
    for token in doc:
        if token.dep_ in KEY_DEP_LABELS:
            rows.append(
                {
                    "单词 (Token)": token.text,
                    "依存标签 (Dep)": token.dep_,
                    "含义": KEY_DEP_LABELS[token.dep_],
                    "中心词 (Head)": token.head.text,
                    "关系说明": f"「{token.text}」 —({token.dep_})→ 「{token.head.text}」",
                }
            )
    return rows


# ============================================================
# 词性标注表格
# ============================================================
def build_pos_table(doc):
    """
    从 spaCy Doc 中提取每个 token 的词性标注信息，
    返回一个列表，每个元素是一个字典。

    参数:
        doc: spaCy Doc 对象
    返回:
        list[dict]
    """
    rows = []
    for token in doc:
        rows.append(
            {
                "单词 (Token)": token.text,
                "词性 (POS)": token.pos_,
                "细粒度词性 (Tag)": token.tag_,
                "依存关系 (Dep)": token.dep_,
                "中心词 (Head)": token.head.text,
            }
        )
    return rows


# ============================================================
# 主函数：构建 Streamlit 页面
# ============================================================
def main():
    # -------- 注入自定义样式 --------
    inject_custom_css()

    # -------- 页面标题区 --------
    st.markdown(
        "<h1 style='text-align:center; margin-bottom:0;'>🌳 NLP 句法分析可视化工具</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center; color:#666; font-size:1.05rem; margin-top:4px;'>"
        "输入英文句子，一键查看<b>依存句法树</b>与<b>成分句法树</b></p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # -------- 侧边栏：使用说明 --------
    with st.sidebar:
        st.header("📖 使用说明")
        st.markdown(
            """
            1. 在文本框中输入一句**英文句子**
            2. 点击 **开始分析** 按钮
            3. 在 **依存句法树** 标签页中查看依存关系
            4. 在 **成分句法树** 标签页中查看短语结构
            5. 下方的 **词性标注表** 展示每个单词的详细信息
            """
        )
        st.markdown("---")
        st.markdown(
            """
            **技术栈**
            - [spaCy](https://spacy.io/) + displaCy
            - [benepar](https://github.com/nikitakit/self-attentive-parser) (Berkeley Neural Parser)
            - [svgling](https://github.com/rawlins/svgling) (树形 SVG 渲染)
            - [Streamlit](https://streamlit.io/)
            """
        )

    # -------- 输入区 --------
    default_sentence = "The boy saw the man with the telescope."
    sentence = st.text_input(
        "✏️ 请输入英文句子：",
        value=default_sentence,
        max_chars=500,
        help='输入一个完整的英文句子，然后点击"开始分析"',
    )

    analyze_btn = st.button("🔍 开始分析", type="primary", use_container_width=True)

    # -------- 点击按钮后执行分析 --------
    if analyze_btn and sentence.strip():
        # —— 加载模型（首次会自动下载）——
        with st.spinner("正在加载 spaCy 模型…"):
            nlp = load_spacy_model()

        with st.spinner("正在加载 benepar 成分句法模型…"):
            nlp = load_benepar_model(nlp)

        # —— 使用 spaCy + benepar 处理句子 ——
        with st.spinner("正在分析句子…"):
            doc = nlp(sentence.strip())

        st.success("✅ 分析完成！")
        st.markdown("")

        # ===================== 标签页布局 =====================
        tab_dep, tab_con = st.tabs(
            ["📐 依存句法树 (Dependency Parse)", "🌲 成分句法树 (Constituency Parse)"]
        )

        # ---------- Tab 1: 依存句法树 ----------
        with tab_dep:
            st.markdown(
                '<div class="info-card">'
                "<b>依存句法树（Dependency Parse Tree）</b>展示句中每个单词之间的"
                "语法依存关系。箭头从中心词指向修饰词，标签表示依存关系类型"
                "（如 nsubj＝名词主语，dobj＝直接宾语）。"
                "</div>",
                unsafe_allow_html=True,
            )

            # 渲染 displaCy SVG
            dep_svg = render_dependency_tree(doc)

            # 用 div 包裹 SVG，实现横向滚动 + 美化容器
            st.markdown(
                f'<div class="svg-container">{dep_svg}</div>',
                unsafe_allow_html=True,
            )

            # -------- 关键依存关系表格 --------
            st.markdown("")
            st.markdown("#### 🔑 关键依存关系提取")
            st.markdown(
                '<div class="info-card">'
                "从依存分析中提取 <b>ROOT</b>（根节点/谓语动词）、"
                "<b>nsubj</b>（名词主语）、<b>dobj</b>（直接宾语）、"
                "<b>pobj</b>（介词宾语）四种核心关系。"
                "</div>",
                unsafe_allow_html=True,
            )

            key_deps = extract_key_dependencies(doc)
            if key_deps:
                st.dataframe(
                    key_deps,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("当前句子中未检测到 nsubj / dobj / pobj / ROOT 关系。")

        # ---------- Tab 2: 成分句法树 ----------
        with tab_con:
            st.markdown(
                '<div class="info-card">'
                "<b>成分句法树（Constituency Parse Tree）</b>展示句子的短语层级结构。"
                "每个节点表示一个短语成分（如 NP＝名词短语，VP＝动词短语，S＝句子）。"
                "</div>",
                unsafe_allow_html=True,
            )

            # 渲染 svgling SVG
            con_svg, bracket_str = render_constituency_tree(doc)

            if con_svg:
                # 用 div 包裹 SVG，实现横向滚动 + 美化容器
                st.markdown(
                    f'<div class="svg-container">{con_svg}</div>',
                    unsafe_allow_html=True,
                )

                # 展示原始括号表示法（可折叠）
                with st.expander("📝 查看原始括号表示法 (Bracket Notation)"):
                    st.code(bracket_str, language="text")
            else:
                st.warning("未能生成成分句法树，请检查输入句子。")

        # ===================== 词性标注表格 =====================
        st.markdown("---")
        st.subheader("📋 词性标注与依存关系详细表")
        st.markdown(
            '<div class="info-card">'
            "下表列出了句子中每个单词的<b>词性（POS）</b>、"
            "<b>细粒度词性标签（Tag）</b>、<b>依存关系（Dep）</b>"
            "及其<b>中心词（Head）</b>。"
            "</div>",
            unsafe_allow_html=True,
        )

        pos_data = build_pos_table(doc)
        st.dataframe(
            pos_data,
            use_container_width=True,
            hide_index=True,
        )

    elif analyze_btn:
        st.warning("⚠️ 请先输入一个英文句子！")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    main()
