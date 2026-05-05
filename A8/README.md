# 机器翻译实验室

基于 Streamlit 构建的交互式机器翻译应用，包含三个核心模块。

## 功能模块

### 模块 1：神经机器翻译引擎
使用 Hugging Face `Helsinki-NLP/opus-mt-en-zh` 模型，将英文翻译为中文。

### 模块 2：直译 vs 意译对比
将基于预定义词典的逐词规则直译与神经网络意译并排展示，直观对比两种翻译方法的差异。

### 模块 3：BLEU 自动评测
使用 NLTK 的 BLEU 指标，自动评估机器译文与参考译文之间的质量差距，并输出分数解释。

## 安装与运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

> 首次运行会自动下载 `Helsinki-NLP/opus-mt-en-zh` 翻译模型（约 300 MB），请确保网络畅通。

## 依赖

- Python 3.8+
- streamlit
- transformers
- sentencepiece
- torch
- nltk
- sacremoses
