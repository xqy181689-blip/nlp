# -*- coding: utf-8 -*-
"""
NLP 分词算法对比 Web 应用 - Flask 后端
"""
import os
import re
import io
import base64
from collections import Counter
from flask import Flask, request, jsonify, render_template
from docx import Document

app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB for docx

# 停用词
STOPWORDS_PATH = os.path.join(os.path.dirname(__file__), 'stopwords.txt')
_stopwords = None

def get_stopwords():
    global _stopwords
    if _stopwords is None:
        path = STOPWORDS_PATH
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                _stopwords = set(line.strip() for line in f if line.strip())
        else:
            _stopwords = {'的', '了', '是', '在', '有', '和', '就', '不', '你', '我', '他', '她', '它'}
    return _stopwords


def full_to_half(s):
    """全角转半角"""
    result = []
    for c in s:
        code = ord(c)
        if 0xFF01 <= code <= 0xFF5E:
            result.append(chr(code - 0xFEE0))
        elif c == '\u3000':
            result.append(' ')
        else:
            result.append(c)
    return ''.join(result)


def remove_special_chars(s, keep_punctuation=True):
    """去除特殊符号，保留中文、英文、数字及可选标点"""
    if keep_punctuation:
        # 保留常见中文标点与英文标点
        pattern = r'[^\u4e00-\u9fff\u3000-\u303fa-zA-Z0-9\s.,;:!?，。；：！？、""''（）《》\u2014-]'
    else:
        pattern = r'[^\u4e00-\u9fff\u3000-\u303fa-zA-Z0-9\s]'
    return re.sub(pattern, ' ', s)


def normalize_text(text, to_traditional=False):
    """
    文本规范化：全角转半角、去特殊符号、可选简繁转换。
    to_traditional: True 转为繁体，False 转为简体
    """
    if not text or not text.strip():
        return text
    s = full_to_half(text.strip())
    s = remove_special_chars(s)
    s = re.sub(r'\s+', ' ', s).strip()
    try:
        from opencc import OpenCC
        if to_traditional:
            cc = OpenCC('s2t')
            s = cc.convert(s)
        else:
            cc = OpenCC('t2s')
            s = cc.convert(s)
    except Exception:
        pass
    return s


def segment_jieba(text, use_hmm=True, full_mode=False):
    """jieba 分词与词性标注"""
    import jieba
    import jieba.posseg as pseg
    if full_mode:
        words = jieba.cut(text, HMM=False, cut_all=True)
        seg_list = list(words)
        # 全模式无词性，用默认
        pos_list = [{'word': w, 'pos': 'x'} for w in seg_list if w.strip()]
    else:
        words = pseg.cut(text, HMM=use_hmm)
        seg_list = []
        pos_list = []
        for w, flag in words:
            seg_list.append(w)
            pos_list.append({'word': w, 'pos': flag})
    return ' '.join(seg_list), pos_list


def segment_pkuseg(text, model_name='default'):
    """pkuseg 分词与词性标注"""
    try:
        import pkuseg
        seg = pkuseg.pkuseg(model_name=model_name, postag=True)
        words = seg.cut(text)
        seg_list = [w for w, _ in words]
        pos_list = [{'word': w, 'pos': p} for w, p in words]
        return ' '.join(seg_list), pos_list
    except Exception as e:
        return '', [{'word': '', 'pos': ''}]


def segment_thulac(text, seg_only=False, t2s=False):
    """THULAC（清华大学）分词与词性标注"""
    try:
        import thulac
        thu = thulac.thulac(seg_only=seg_only, T2S=t2s)
        # cut(..., text=False) 返回 [(词, 词性), ...]
        result = thu.cut(text, text=False)
        if not result:
            return '', []
        seg_list = [w for w, _ in result]
        pos_list = [{'word': w, 'pos': p} for w, p in result]
        return ' '.join(seg_list), pos_list
    except Exception as e:
        return '', [{'word': '', 'pos': ''}]


def get_pos_color(pos):
    """词性对应颜色：名词红、动词蓝、形容词绿"""
    pos = (pos or '').lower()
    if pos.startswith('n'):
        return '#c62828'
    if pos.startswith('v'):
        return '#1565c0'
    if pos.startswith('a') or pos == 'ad':
        return '#2e7d32'
    return '#616161'


def filter_stopwords_and_count(segmented_text, top_n=5):
    """过滤停用词并统计词频，返回 top N"""
    stop = get_stopwords()
    words = [w.strip() for w in segmented_text.split() if w.strip() and w.strip() not in stop and len(w.strip()) > 1]
    counter = Counter(words)
    top = counter.most_common(top_n)
    return [{'word': w, 'count': c} for w, c in top], dict(counter)


def wordcloud_base64(freq_dict):
    """根据词频生成词云，返回 base64 PNG"""
    if not freq_dict:
        return None
    try:
        from wordcloud import WordCloud
        import matplotlib
        matplotlib.use('Agg')
        # 中文字体：优先系统常见路径
        font_path = None
        for path in [
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simhei.ttf',
            '/System/Library/Fonts/PingFang.ttc',
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        ]:
            if os.path.exists(path):
                font_path = path
                break
        wc = WordCloud(
            font_path=font_path or 'SimHei.ttf',
            width=500,
            height=300,
            background_color='white',
            max_words=80,
            relative_scaling=0.5,
        )
        wc.generate_from_frequencies(freq_dict)
        buf = io.BytesIO()
        wc.to_image().save(buf, format='PNG')
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    except Exception:
        return None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/import-docx', methods=['POST'])
def import_docx():
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'}), 400
    f = request.files['file']
    if not f.filename or not f.filename.lower().endswith('.docx'):
        return jsonify({'error': '请上传 .docx 文件'}), 400
    try:
        doc = Document(io.BytesIO(f.read()))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = '\n'.join(paragraphs)
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json() or {}
    text = (data.get('text') or '').strip()
    method = (data.get('method') or 'jieba').lower()
    params = data.get('params') or {}
    to_traditional = params.get('to_traditional', False)
    top_n = min(20, max(1, int(params.get('top_n', 5))))

    if not text:
        return jsonify({'error': '请输入或导入文本'}), 400

    normalized = normalize_text(text, to_traditional=to_traditional)

    if method == 'jieba':
        use_hmm = params.get('use_hmm', True)
        full_mode = params.get('full_mode', False)
        segmented, pos_list = segment_jieba(normalized, use_hmm=use_hmm, full_mode=full_mode)
    elif method == 'pkuseg':
        try:
            import pkuseg
        except ImportError:
            return jsonify({'error': 'pkuseg 未安装，请执行 pip install numpy 与 pip install pkuseg'}), 400
        model_name = params.get('model_name', 'default')
        try:
            segmented, pos_list = segment_pkuseg(normalized, model_name=model_name)
        except Exception as e:
            return jsonify({'error': 'pkuseg 分析失败: ' + str(e)}), 400
    elif method == 'thulac':
        try:
            import thulac
        except ImportError:
            return jsonify({'error': 'THULAC 未安装，请执行 pip install thulac'}), 400
        seg_only = params.get('seg_only', False)
        t2s = params.get('t2s', False)
        try:
            segmented, pos_list = segment_thulac(normalized, seg_only=seg_only, t2s=t2s)
        except Exception as e:
            return jsonify({'error': 'THULAC 分析失败: ' + str(e)}), 400
    else:
        use_hmm = params.get('use_hmm', True)
        full_mode = params.get('full_mode', False)
        segmented, pos_list = segment_jieba(normalized, use_hmm=use_hmm, full_mode=full_mode)

    top_words, freq_dict = filter_stopwords_and_count(segmented, top_n=top_n)
    pos_with_color = [{'word': p['word'], 'pos': p['pos'], 'color': get_pos_color(p['pos'])} for p in pos_list]
    wc_b64 = wordcloud_base64(freq_dict)

    return jsonify({
        'normalized': normalized,
        'segmented': segmented,
        'top_words': top_words,
        'pos_list': pos_with_color,
        'wordcloud_base64': wc_b64,
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
