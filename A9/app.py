import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from transformers import pipeline

st.set_page_config(
    page_title="舆情分析工具",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #e0e0e0;
    }
    .block-container {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        color: #00d4ff !important;
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.3);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 10px 20px;
        color: #e0e0e0;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 212, 255, 0.2) !important;
        border-bottom: 2px solid #00d4ff;
    }
    .sentiment-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0, 212, 255, 0.1);
    }
    .positive { border-left: 4px solid #00ff88; }
    .negative { border-left: 4px solid #ff4444; }
    .neutral { border-left: 4px solid #ffaa00; }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
    }
    .info-box {
        background: rgba(0, 212, 255, 0.08);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 10px;
        padding: 15px 20px;
        margin: 10px 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        top_k=None,
    )


def get_sentiment_color(label: str) -> str:
    colors = {"positive": "#00ff88", "negative": "#ff4444", "neutral": "#ffaa00"}
    return colors.get(label.lower(), "#ffffff")


def get_sentiment_cn(label: str) -> str:
    mapping = {"positive": "积极 😊", "negative": "消极 😞", "neutral": "中性 😐"}
    return mapping.get(label.lower(), label)


def create_gauge_chart(score: float, label: str):
    color = get_sentiment_color(label)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score * 100,
            number={"suffix": "%", "font": {"size": 40, "color": color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#555"},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 33], "color": "rgba(255,68,68,0.15)"},
                    {"range": [33, 66], "color": "rgba(255,170,0,0.15)"},
                    {"range": [66, 100], "color": "rgba(0,255,136,0.15)"},
                ],
                "shape": "angular",
            },
            title={"text": f"置信度 - {get_sentiment_cn(label)}", "font": {"size": 18, "color": "#e0e0e0"}},
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=30, r=30, t=60, b=30),
    )
    return fig


def analyze_text(classifier, text: str):
    if not text.strip():
        return None
    results = classifier(text)
    if isinstance(results, list) and len(results) > 0:
        if isinstance(results[0], list):
            results = results[0]
    best = max(results, key=lambda x: x["score"])
    return {"label": best["label"], "score": best["score"], "all_scores": results}


# ─── 页面标题 ───
st.markdown("<h1 style='text-align:center;'>🔍 舆情分析工具</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#aaa;'>基于 Hugging Face 轻量模型 · 电商 & 社交媒体舆情洞察</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

classifier = load_sentiment_model()

tab1, tab2, tab3 = st.tabs(["📈 情感分类与置信度", "🔬 显式 vs 隐式情感", "📊 舆情仪表盘"])

# ═══════════════════════════════════════════════════════════════
# 模块 1：基础情感分类与置信度量化
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 单文本情感极性分析")
    st.markdown("输入一段中文商品评论，模型将自动分析其情感倾向并量化置信度。")

    user_input = st.text_area(
        "请输入中文商品评论：",
        placeholder="例如：这款手机拍照效果非常好，夜景模式令人惊艳！",
        height=120,
        key="tab1_input",
    )

    if st.button("🚀 开始分析", key="btn_tab1"):
        if user_input.strip():
            with st.spinner("模型分析中..."):
                result = analyze_text(classifier, user_input)
            if result:
                label = result["label"]
                score = result["score"]
                css_class = label.lower()

                col1, col2 = st.columns([1, 1])
                with col1:
                    st.markdown(
                        f"""<div class="sentiment-card {css_class}">
                        <h3 style="margin:0;">分析结果</h3>
                        <div class="metric-value" style="color:{get_sentiment_color(label)};">
                            {get_sentiment_cn(label)}
                        </div>
                        <p style="text-align:center; color:#aaa;">置信度: {score:.2%}</p>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                    st.markdown("**各类别得分明细：**")
                    for item in result["all_scores"]:
                        st.progress(item["score"], text=f"{get_sentiment_cn(item['label'])}  {item['score']:.2%}")

                with col2:
                    fig = create_gauge_chart(score, label)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("请输入文本后再进行分析。")

# ═══════════════════════════════════════════════════════════════
# 模块 2：显式情感 vs. 隐式情感识别
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 显式情感 vs. 隐式情感识别")

    st.markdown(
        """<div class="info-box">
        <h4>📖 什么是显式情感与隐式情感？</h4>
        <p><strong>显式情感</strong>：文本中包含明显的褒义或贬义情感词汇，情感倾向一目了然。</p>
        <ul>
            <li>示例："这款产品<span style='color:#00ff88;'>太棒了</span>，用起来非常<span style='color:#00ff88;'>舒服</span>！"</li>
            <li>示例："服务态度<span style='color:#ff4444;'>太差了</span>，再也不会来了。"</li>
        </ul>
        <p><strong>隐式情感</strong>：文本中没有明显的情感词汇，但通过描述客观事实间接传达情感。读者需要结合常识才能推断出情感倾向。</p>
        <ul>
            <li>示例："手机玩游戏<span style='color:#ffaa00;'>半小时就没电了</span>。"（隐含不满）</li>
            <li>示例："下单后<span style='color:#ffaa00;'>第二天就到了</span>。"（隐含满意）</li>
        </ul>
        </div>""",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        explicit_input = st.text_area(
            "显式情感评价：",
            placeholder="例如：这个耳机音质太棒了，低音浑厚，高音清亮！",
            height=100,
            key="explicit_input",
        )

    with col_b:
        implicit_input = st.text_area(
            "隐式客观描述：",
            placeholder="例如：充电器用了一个月接口就松了，充电时要用手扶着。",
            height=100,
            key="implicit_input",
        )

    if st.button("🔍 对比分析", key="btn_tab2"):
        col_r1, col_r2 = st.columns(2)

        with col_r1:
            if explicit_input.strip():
                with st.spinner("分析显式情感..."):
                    result_exp = analyze_text(classifier, explicit_input)
                if result_exp:
                    st.markdown(
                        f"""<div class="sentiment-card {result_exp['label'].lower()}">
                        <h4>显式情感结果</h4>
                        <div class="metric-value" style="color:{get_sentiment_color(result_exp['label'])};">
                            {get_sentiment_cn(result_exp['label'])}
                        </div>
                        <p style="text-align:center;">置信度: {result_exp['score']:.2%}</p>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    fig_exp = create_gauge_chart(result_exp["score"], result_exp["label"])
                    st.plotly_chart(fig_exp, use_container_width=True)
            else:
                st.info("请输入显式情感评价文本。")

        with col_r2:
            if implicit_input.strip():
                with st.spinner("分析隐式情感..."):
                    result_imp = analyze_text(classifier, implicit_input)
                if result_imp:
                    st.markdown(
                        f"""<div class="sentiment-card {result_imp['label'].lower()}">
                        <h4>隐式情感结果</h4>
                        <div class="metric-value" style="color:{get_sentiment_color(result_imp['label'])};">
                            {get_sentiment_cn(result_imp['label'])}
                        </div>
                        <p style="text-align:center;">置信度: {result_imp['score']:.2%}</p>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    fig_imp = create_gauge_chart(result_imp["score"], result_imp["label"])
                    st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.info("请输入隐式客观描述文本。")

# ═══════════════════════════════════════════════════════════════
# 模块 3：舆情挖掘与可视化仪表盘
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 舆情挖掘与可视化仪表盘")
    st.markdown("一键生成模拟评价数据，批量分析情感倾向，可视化口碑分布。")

    SAMPLE_REVIEWS = [
        "这款手机拍照效果超级好，夜景模式惊艳！",
        "物流很快，第二天就收到了，包装也很精致。",
        "性价比非常高，推荐给大家！",
        "屏幕显示效果一般般，没有宣传的那么好。",
        "电池续航太差了，半天就没电了。",
        "客服态度很差，问问题半天不回复。",
        "买了一周就坏了，质量堪忧。",
        "外观设计很时尚，颜色很正。",
        "功能很多但操作复杂，不太友好。",
        "价格有点贵，但质量确实不错。",
        "快递包装破损，产品有划痕。",
        "用了一个月感觉还行，中规中矩。",
        "音质不错，降噪效果明显，通勤必备。",
    ]

    if st.button("⚡ 生成测试舆情数据并分析", key="btn_tab3"):
        with st.spinner("正在批量分析舆情数据..."):
            results_list = []
            progress_bar = st.progress(0)
            for i, review in enumerate(SAMPLE_REVIEWS):
                result = analyze_text(classifier, review)
                results_list.append(
                    {
                        "评论内容": review,
                        "情感倾向": get_sentiment_cn(result["label"]),
                        "情感标签": result["label"],
                        "置信度": f"{result['score']:.2%}",
                        "置信度值": result["score"],
                    }
                )
                progress_bar.progress((i + 1) / len(SAMPLE_REVIEWS))
            progress_bar.empty()

        df = pd.DataFrame(results_list)

        counts = df["情感标签"].value_counts().to_dict()
        pos_count = counts.get("positive", 0)
        neg_count = counts.get("negative", 0)
        neu_count = counts.get("neutral", 0)

        # 指标卡片
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f"""<div class="sentiment-card">
                <p style="color:#aaa; margin:0;">总评论数</p>
                <div class="metric-value" style="color:#00d4ff;">{len(SAMPLE_REVIEWS)}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""<div class="sentiment-card positive">
                <p style="color:#aaa; margin:0;">积极评价</p>
                <div class="metric-value" style="color:#00ff88;">{pos_count}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""<div class="sentiment-card negative">
                <p style="color:#aaa; margin:0;">消极评价</p>
                <div class="metric-value" style="color:#ff4444;">{neg_count}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f"""<div class="sentiment-card neutral">
                <p style="color:#aaa; margin:0;">中性评价</p>
                <div class="metric-value" style="color:#ffaa00;">{neu_count}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        chart_col, table_col = st.columns([1, 1])

        with chart_col:
            st.markdown("#### 口碑比例分布")
            labels = ["积极", "消极", "中性"]
            values = [pos_count, neg_count, neu_count]
            colors = ["#00ff88", "#ff4444", "#ffaa00"]

            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.4,
                        marker=dict(colors=colors, line=dict(color="#1a1a2e", width=2)),
                        textfont=dict(size=14, color="#ffffff"),
                        textinfo="label+percent",
                    )
                ]
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(font=dict(color="#e0e0e0", size=12)),
                height=400,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with table_col:
            st.markdown("#### 评论详情")
            display_df = df[["评论内容", "情感倾向", "置信度"]].copy()
            st.dataframe(
                display_df,
                use_container_width=True,
                height=400,
                column_config={
                    "评论内容": st.column_config.TextColumn("评论内容", width="large"),
                    "情感倾向": st.column_config.TextColumn("情感倾向", width="small"),
                    "置信度": st.column_config.TextColumn("置信度", width="small"),
                },
            )

# ─── 底部信息 ───
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#666; font-size:0.8rem;'>"
    "Powered by Hugging Face 🤗 · lxyuan/distilbert-base-multilingual-cased-sentiments-student · Streamlit · Plotly"
    "</p>",
    unsafe_allow_html=True,
)
