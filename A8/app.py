import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ---------------------------------------------------------------------------
# 页面配置
# ---------------------------------------------------------------------------
st.set_page_config(page_title="机器翻译实验室", layout="wide")
st.title("机器翻译实验室")

# ---------------------------------------------------------------------------
# 模型加载（全局缓存）
# ---------------------------------------------------------------------------

@st.cache_resource
def load_nmt_model():
    tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
    model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
    return tokenizer, model


def nmt_translate(text: str) -> str:
    tokenizer, model = load_nmt_model()
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_length=512)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# 基于规则的逐词直译
# ---------------------------------------------------------------------------

DICTIONARY = {
    # 代词
    "i": "我", "me": "我", "my": "我的", "mine": "我的",
    "you": "你", "your": "你的", "yours": "你的",
    "he": "他", "him": "他", "his": "他的",
    "she": "她", "her": "她的", "hers": "她的",
    "it": "它", "its": "它的",
    "we": "我们", "us": "我们", "our": "我们的",
    "they": "他们", "them": "他们", "their": "他们的",
    "this": "这", "that": "那", "these": "这些", "those": "那些",
    # 动词
    "is": "是", "am": "是", "are": "是", "was": "是", "were": "是",
    "be": "是", "been": "是", "being": "是",
    "have": "有", "has": "有", "had": "有",
    "do": "做", "does": "做", "did": "做",
    "will": "将", "would": "会", "shall": "将",
    "can": "能", "could": "能", "may": "可能", "might": "可能",
    "should": "应该", "must": "必须",
    "go": "去", "goes": "去", "went": "去", "gone": "去",
    "come": "来", "comes": "来", "came": "来",
    "get": "得到", "gets": "得到", "got": "得到",
    "make": "制作", "makes": "制作", "made": "制作",
    "know": "知道", "knows": "知道", "knew": "知道",
    "think": "认为", "thinks": "认为", "thought": "认为",
    "take": "拿", "takes": "拿", "took": "拿",
    "see": "看", "sees": "看", "saw": "看", "seen": "看",
    "want": "想要", "wants": "想要", "wanted": "想要",
    "give": "给", "gives": "给", "gave": "给",
    "use": "使用", "uses": "使用", "used": "使用",
    "find": "找到", "finds": "找到", "found": "找到",
    "tell": "告诉", "tells": "告诉", "told": "告诉",
    "say": "说", "says": "说", "said": "说",
    "work": "工作", "works": "工作", "worked": "工作",
    "call": "叫", "calls": "叫", "called": "叫",
    "try": "尝试", "tries": "尝试", "tried": "尝试",
    "need": "需要", "needs": "需要", "needed": "需要",
    "feel": "感觉", "feels": "感觉", "felt": "感觉",
    "become": "成为", "becomes": "成为", "became": "成为",
    "leave": "离开", "leaves": "离开", "left": "离开",
    "put": "放", "puts": "放",
    "mean": "意味着", "means": "意味着", "meant": "意味着",
    "keep": "保持", "keeps": "保持", "kept": "保持",
    "let": "让", "lets": "让",
    "begin": "开始", "begins": "开始", "began": "开始",
    "help": "帮助", "helps": "帮助", "helped": "帮助",
    "show": "展示", "shows": "展示", "showed": "展示",
    "hear": "听到", "hears": "听到", "heard": "听到",
    "play": "玩", "plays": "玩", "played": "玩",
    "run": "跑", "runs": "跑", "ran": "跑",
    "move": "移动", "moves": "移动", "moved": "移动",
    "live": "生活", "lives": "生活", "lived": "生活",
    "believe": "相信", "believes": "相信", "believed": "相信",
    "love": "爱", "loves": "爱", "loved": "爱",
    "like": "喜欢", "likes": "喜欢", "liked": "喜欢",
    "eat": "吃", "eats": "吃", "ate": "吃",
    "drink": "喝", "drinks": "喝", "drank": "喝",
    "read": "读", "reads": "读",
    "write": "写", "writes": "写", "wrote": "写",
    "learn": "学习", "learns": "学习", "learned": "学习",
    "study": "学习", "studies": "学习", "studied": "学习",
    "teach": "教", "teaches": "教", "taught": "教",
    "speak": "说", "speaks": "说", "spoke": "说",
    "buy": "买", "buys": "买", "bought": "买",
    "sell": "卖", "sells": "卖", "sold": "卖",
    "open": "打开", "opens": "打开", "opened": "打开",
    "close": "关闭", "closes": "关闭", "closed": "关闭",
    "sit": "坐", "sits": "坐", "sat": "坐",
    "stand": "站", "stands": "站", "stood": "站",
    "walk": "走", "walks": "走", "walked": "走",
    "sing": "唱", "sings": "唱", "sang": "唱",
    # 名词
    "people": "人们", "person": "人", "man": "男人", "woman": "女人",
    "child": "孩子", "children": "孩子们",
    "world": "世界", "life": "生活", "time": "时间",
    "day": "天", "night": "夜晚", "year": "年", "month": "月",
    "week": "周", "today": "今天", "tomorrow": "明天", "yesterday": "昨天",
    "home": "家", "house": "房子", "school": "学校",
    "city": "城市", "country": "国家",
    "water": "水", "food": "食物", "book": "书",
    "money": "钱", "friend": "朋友", "family": "家庭",
    "mother": "母亲", "father": "父亲", "brother": "兄弟", "sister": "姐妹",
    "son": "儿子", "daughter": "女儿",
    "cat": "猫", "dog": "狗", "bird": "鸟", "fish": "鱼",
    "tree": "树", "flower": "花", "sun": "太阳", "moon": "月亮",
    "star": "星星", "sky": "天空", "rain": "雨",
    "car": "车", "bus": "公共汽车", "train": "火车",
    "music": "音乐", "movie": "电影", "game": "游戏",
    "computer": "电脑", "phone": "电话",
    "student": "学生", "teacher": "老师", "doctor": "医生",
    "name": "名字", "place": "地方", "thing": "东西",
    "hand": "手", "eye": "眼睛", "head": "头", "heart": "心",
    # 形容词
    "good": "好的", "bad": "坏的", "great": "伟大的",
    "big": "大的", "small": "小的", "long": "长的", "short": "短的",
    "old": "老的", "new": "新的", "young": "年轻的",
    "high": "高的", "low": "低的",
    "first": "第一", "last": "最后",
    "happy": "快乐的", "sad": "悲伤的",
    "beautiful": "美丽的", "important": "重要的",
    "hot": "热的", "cold": "冷的",
    "fast": "快的", "slow": "慢的",
    "easy": "容易的", "hard": "困难的",
    "right": "正确的", "wrong": "错误的",
    # 副词
    "not": "不", "no": "不", "yes": "是",
    "very": "非常", "also": "也", "too": "也",
    "never": "从不", "always": "总是", "often": "经常",
    "just": "只是", "still": "仍然", "already": "已经",
    "here": "这里", "there": "那里",
    "now": "现在", "then": "然后",
    "again": "再次", "only": "只有",
    # 介词 / 连词 / 冠词
    "the": "", "a": "一个", "an": "一个",
    "in": "在…里", "on": "在…上", "at": "在",
    "to": "到", "for": "为了", "with": "与",
    "from": "从", "of": "的", "about": "关于",
    "by": "通过", "up": "向上", "down": "向下",
    "out": "外面", "into": "进入",
    "after": "在…之后", "before": "在…之前",
    "between": "在…之间",
    "and": "和", "but": "但是", "or": "或者",
    "if": "如果", "because": "因为", "so": "所以",
    "when": "当…时", "while": "当…时",
    "what": "什么", "who": "谁", "where": "哪里",
    "how": "怎样", "why": "为什么", "which": "哪个",
}


def rule_based_translate(text: str) -> str:
    words = text.lower().split()
    result = []
    for word in words:
        clean = word.strip(".,!?;:'\"()-[]{}@#$%^&*")
        translated = DICTIONARY.get(clean, clean)
        if translated:
            result.append(translated)
    return " ".join(result)


# ---------------------------------------------------------------------------
# BLEU 评分
# ---------------------------------------------------------------------------

def calc_bleu(reference: str, candidate: str) -> float:
    ref_tokens = list(reference)
    cand_tokens = list(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    smoothie = SmoothingFunction().method1
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothie)


def explain_bleu(score: float) -> str:
    if score < 0.1:
        return "译文质量很差，与参考译文几乎没有重合。"
    elif score < 0.3:
        return "译文质量一般，可以大致理解原意，但与参考译文差距较大。"
    elif score < 0.5:
        return "译文质量较好，能够较准确地传达原文意思。"
    else:
        return "译文质量很高，与参考译文高度吻合。"


# ---------------------------------------------------------------------------
# 三个标签页
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(["神经机器翻译", "直译 vs 意译", "翻译质量评测"])

# ===== 标签页 1：神经机器翻译 =====
with tab1:
    st.header("神经机器翻译引擎")
    st.markdown(
        "使用 **Helsinki-NLP/opus-mt-en-zh** 神经网络模型，将英文翻译为中文。"
        "请在下方输入英文句子，点击翻译按钮即可获得译文。"
    )

    input_text_1 = st.text_area(
        "请输入英文句子：",
        placeholder="e.g. Machine translation is changing the way we communicate.",
        height=120,
        key="nmt_input",
    )

    if st.button("翻译", key="nmt_btn"):
        if input_text_1.strip():
            with st.spinner("模型加载 & 翻译中，请稍候..."):
                translation = nmt_translate(input_text_1)
            st.success(f"**中文译文：** {translation}")
        else:
            st.warning("请先输入英文句子。")

# ===== 标签页 2：直译 vs 意译 =====
with tab2:
    st.header("基于规则的直译 vs 神经网络意译")
    st.markdown(
        "左侧展示基于预定义词典的**逐词直译**结果（模拟早期规则翻译系统），"
        "右侧展示神经机器翻译的**意译**结果，直观对比两种方法的差异。"
    )

    input_text_2 = st.text_area(
        "请输入英文句子：",
        placeholder="e.g. I love my mother and she is a good teacher.",
        height=120,
        key="compare_input",
    )

    if st.button("对比翻译", key="compare_btn"):
        if input_text_2.strip():
            rule_result = rule_based_translate(input_text_2)

            with st.spinner("神经网络翻译中..."):
                nmt_result = nmt_translate(input_text_2)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("规则直译结果")
                st.info(rule_result)
            with col2:
                st.subheader("神经网络意译结果")
                st.success(nmt_result)
        else:
            st.warning("请先输入英文句子。")

# ===== 标签页 3：BLEU 自动评测 =====
with tab3:
    st.header("机器翻译质量自动评测（BLEU）")
    st.markdown(
        "BLEU（Bilingual Evaluation Understudy）是机器翻译领域最常用的自动评价指标之一。"
        "它通过比较**候选译文**与**参考译文**之间的 n-gram 重合度来衡量翻译质量，分数范围 0\u20131，越高越好。"
    )

    source_text = st.text_area(
        "待翻译英文原文：",
        placeholder="e.g. The weather is very nice today.",
        height=100,
        key="bleu_source",
    )

    reference_text = st.text_area(
        "标准中文参考译文（Reference）：",
        placeholder="e.g. 今天天气非常好。",
        height=100,
        key="bleu_ref",
    )

    col_cand, col_auto = st.columns([3, 1])
    with col_cand:
        candidate_text = st.text_area(
            "机器生成的候选译文（Candidate）：",
            placeholder="可手动输入，也可点击右侧按钮自动生成",
            height=100,
            key="bleu_cand",
        )
    with col_auto:
        st.markdown("<br>", unsafe_allow_html=True)
        auto_generate = st.button("自动生成候选译文", key="auto_gen_btn")

    if auto_generate:
        if source_text.strip():
            with st.spinner("正在使用 NMT 模型生成候选译文..."):
                auto_candidate = nmt_translate(source_text)
            st.info(f"**自动生成的候选译文：** {auto_candidate}")
            candidate_text = auto_candidate
        else:
            st.warning("请先输入英文原文。")

    if st.button("计算 BLEU 分数", key="bleu_btn"):
        if reference_text.strip() and candidate_text.strip():
            score = calc_bleu(reference_text.strip(), candidate_text.strip())
            st.metric(label="BLEU 分数", value=f"{score:.4f}")

            explanation = explain_bleu(score)
            st.info(f"**评价：** {explanation}")

            st.markdown("---")
            st.markdown(
                "| 分数范围 | 含义 |\n"
                "|---------|------|\n"
                "| < 0.1 | 译文质量很差 |\n"
                "| 0.1 – 0.3 | 译文可以大致理解 |\n"
                "| 0.3 – 0.5 | 译文质量较好 |\n"
                "| > 0.5 | 译文质量很高 |"
            )
        else:
            st.warning("请填写参考译文和候选译文后再计算。")
