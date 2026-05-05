# A7 知识图谱 Web 系统

集成 **命名实体识别 (NER)**、**关系抽取 (RE)** 与 **知识图谱可视化** 的交互式 Web 演示系统。

- 后端：Flask（Python）
- 前端：原生 HTML/CSS/JavaScript
- 可视化：[vis-network](https://visjs.github.io/vis-network/) （CDN 引入，免安装）

## 功能模块

| 模块 | 说明 |
| --- | --- |
| 模块 1：NER & BIO | 多行文本输入；按类别（PER / ORG / LOC）高亮实体；可一键切换为 BIO 序列纯文本视图 |
| 模块 2：关系抽取 | 在实体识别基础上按规则模板抽取三元组 `(subject, predicate, object)`，以表格展示 |
| 模块 3：知识图谱 | 将实体/关系自动转换为节点/有向边，使用 vis-network 渲染；支持拖拽、缩放 |

三大模块状态完全联动：文本变化 / BIO 切换 / 加载示例都会同步刷新高亮、表格与图谱。

## 目录结构

```
A7/
├── app.py                 # Flask 入口
├── requirements.txt
├── README.md
├── nlp/
│   ├── __init__.py
│   ├── lexicon.py         # 中英文实体词典 + 关系触发词
│   └── extractor.py       # 实体最长匹配 / 规则关系抽取 / BIO 序列
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/
        ├── app.js
        ├── ner.js
        ├── relations.js
        └── graph.js
```

## 快速开始

```bash
cd A7
pip install -r requirements.txt
python app.py
```

浏览器打开 <http://127.0.0.1:5000> 即可使用。

## 使用说明

1. 在顶部文本域输入或粘贴中英文文本（点击「加载示例」可一键填充内置示例）；
2. 点击「识别」→ 中部高亮区显示实体高亮；右侧表格展示三元组；底部渲染知识图谱；
3. 勾选「BIO 标注模式」复选框 → 高亮区切换为 `B-PER / I-PER / O` 等 BIO 序列；
4. 图谱支持鼠标拖拽节点、滚轮缩放，节点颜色按实体类型区分。

## 后期扩展

`nlp/extractor.py` 中的 `extract(text)` 接口稳定，签名：

```python
def extract(text: str) -> dict:
    # returns {"entities": [...], "relations": [...], "bio_tokens": [...]}
```

后期接入 spaCy / 大模型 API 时，仅需替换该函数内部实现即可，无需改动前端与路由层。
