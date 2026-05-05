# 中文分词算法对比 Web 应用

## 功能

- 输入框输入或从 Word 文档导入中文长文本
- 对比 **jieba** / **pkuseg** / **THULAC** 三种分词结果
- 每个分词方法展示四个区块：文本规范化、分词与词频图、词性标注、词云
- 可调参数：简繁转换、词频 Top N、jieba（HMM/全模式）、pkuseg（模型选择）、THULAC（仅分词/繁转简）
- 词频统计自动过滤停用词（你、我、他等）

## 运行

```bash
cd nlp
pip install -r requirements.txt
python app.py
```

浏览器访问 http://127.0.0.1:5000

## 可选：更多分词方法

- **THULAC（清华大学）**：安装简单，推荐优先尝试  
  ```bash
  pip install thulac
  ```

- **pkuseg（北京大学）**：需先安装 numpy，且在 Windows / Python 3.10+ 上常编译失败  
  ```bash
  pip install numpy
  pip install pkuseg
  ```

未安装的分词方法在页面中会显示“未安装”提示，**jieba 与已安装的引擎均可正常使用**。其他分词库（如 HanLP 需 Java 环境）暂未集成。
