"""Flask 入口：提供主页与抽取 / 示例 API。"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from nlp import extract


app = Flask(__name__)
CORS(app)


PRESET_EXAMPLES: list[dict] = [
    {
        "name": "英文示例：Steve Jobs / Apple",
        "text": (
            "Steve Jobs co-founded Apple in California. "
            "Tim Cook is the CEO of Apple. "
            "Apple is headquartered in Cupertino."
        ),
    },
    {
        "name": "中文示例：马云 / 阿里巴巴",
        "text": (
            "马云创办了阿里巴巴，公司总部位于杭州。"
            "雷军创立了小米，小米总部位于北京。"
            "任正非是华为的创始人，华为总部设在深圳。"
        ),
    },
    {
        "name": "中英混合示例：科技巨头",
        "text": (
            "Elon Musk founded Tesla and SpaceX. Tesla is located in California. "
            "张一鸣创办了字节跳动，字节跳动总部位于北京。"
        ),
    },
]


@app.route("/")
def index():
    """渲染单页前端。"""
    return render_template("index.html")


@app.route("/api/extract", methods=["POST"])
def api_extract():
    """接收 JSON ``{text}``，返回实体、关系、BIO 序列。"""
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "text must be a string"}), 400
    result = extract(text)
    return jsonify(result)


@app.route("/api/examples", methods=["GET"])
def api_examples():
    """返回内置示例文本，供前端「加载示例」按钮使用。"""
    return jsonify({"examples": PRESET_EXAMPLES})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
