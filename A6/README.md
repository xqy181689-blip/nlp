# A6 - NLP 语言模型实验台 (Streamlit)

一个基于 Streamlit 的多功能 NLP 语言模型 Web 应用，包含 4 个独立模块：

1. **n 元语言模型与加一平滑**：基于 NLTK 的 trigram/bigram 统计模型，支持 Add-one Smoothing。
2. **从零训练 RNN 语言模型**：基于 PyTorch 的字符级 RNN/LSTM，可调超参数，实时可视化训练 Loss 与生成文本。
3. **预训练模型对比**：BERT (Masked LM) vs GPT-2 (Causal LM) 的机制对比。
4. **困惑度 (PPL) 计算器**：基于 GPT-2 的逐句困惑度评估。

## 安装依赖

```bash
pip install -r requirements.txt
```

> 推荐使用 Python 3.9+。如果没有 GPU，PyTorch 会自动使用 CPU。

## 首次运行：NLTK 数据

应用首次启动时会自动通过 `nltk.download` 下载所需的语料/分词器
（`punkt`、`punkt_tab`、`reuters`），需保持网络畅通。
若下载失败，可手动执行：

```python
import nltk
nltk.download(["punkt", "punkt_tab", "reuters"])
```

## 首次运行：HuggingFace 模型

应用顶部已预设 HuggingFace 国内镜像：

```python
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
```

首次运行 Tab 3 / Tab 4 时会下载 `bert-base-uncased` (~440MB) 与
`gpt2` (~500MB) 模型权重并缓存到本地（默认 `~/.cache/huggingface/`）。
后续运行直接复用缓存，启动会很快。

如果你已在本地准备好模型，可设置环境变量 `HF_HOME` 指向缓存目录。

## 启动

在项目根目录（包含 `app.py` 的目录）下执行：

```bash
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

## 目录结构

```
A6/
├── app.py              # 单文件 Streamlit 应用，包含 4 个 tab
├── requirements.txt    # 依赖清单
└── README.md           # 本文件
```

## 模块速览

### Tab 1 - n-gram + 加一平滑

- 输入英文语料（手动或加载 NLTK reuters 子集）
- 自动构建 unigram / bigram / trigram 频次
- 输入待测句子，计算原始 / 平滑后概率
- 出现零概率时自动并排对比

### Tab 2 - 从零训练字符级 RNN-LM

- 输入英文短文 / 短诗
- 滑动条调节 Hidden Size / Epochs / Learning Rate
- 一键训练，实时刷新 Loss 曲线与进度
- 训练完后输入种子字符自回归生成文本

### Tab 3 - BERT vs GPT-2

- 左侧：输入含 `[MASK]` 的句子，BERT 给出 Top-5 候选词
- 右侧：输入 Prompt，GPT-2 生成后续 20 个单词

### Tab 4 - GPT-2 困惑度 (PPL)

- 多行输入，每行一句英文
- 复用 Tab 3 已加载的 GPT-2 模型
- 表格输出：句子 / Loss / PPL（4 位小数）

## 常见问题

- **HuggingFace 下载失败**：检查网络，或更换镜像（修改 `app.py` 顶部的 `HF_ENDPOINT`）。
- **NLTK punkt_tab 报错**：新版 NLTK (>=3.8.2) 使用 `punkt_tab`，旧版本仍是 `punkt`。代码中已同时下载。
- **RNN 训练慢**：减小 Hidden Size 或 Epochs；语料过长也会变慢，建议 200-500 字符短文。
- **GPT-2 / BERT 推理慢**：首次推理较慢（加载到内存），后续会变快；CPU 推理也是可行的。
