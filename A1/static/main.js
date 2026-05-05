(function () {
  const textInput = document.getElementById('textInput');
  const docxFile = document.getElementById('docxFile');
  const btnAnalyze = document.getElementById('btnAnalyze');
  const results = document.getElementById('results');
  const cardsContainer = document.getElementById('cardsContainer');
  const methodTabs = document.getElementById('methodTabs');

  const METHODS = [
    { id: 'jieba', name: 'jieba' },
    { id: 'pkuseg', name: 'pkuseg' },
    { id: 'thulac', name: 'THULAC' }
  ];

  function getParams(method) {
    const toTraditional = document.getElementById('paramToTraditional').value === 'true';
    const topN = Math.max(1, Math.min(20, parseInt(document.getElementById('paramTopN').value, 10) || 5));
    const base = { to_traditional: toTraditional, top_n: topN };
    if (method === 'jieba') {
      base.use_hmm = document.getElementById('jiebaUseHmm').checked;
      base.full_mode = document.getElementById('jiebaFullMode').checked;
    } else if (method === 'pkuseg') {
      base.model_name = document.getElementById('pkusegModel').value;
    } else if (method === 'thulac') {
      base.seg_only = document.getElementById('thulacSegOnly').checked;
      base.t2s = document.getElementById('thulacT2S').checked;
    }
    return base;
  }

  function showToast(msg, isError) {
    const el = document.createElement('div');
    el.className = 'toast ' + (isError ? 'toast-error' : 'toast-ok');
    el.textContent = msg;
    document.body.appendChild(el);
    requestAnimationFrame(function () { el.classList.add('show'); });
    setTimeout(function () {
      el.classList.remove('show');
      setTimeout(function () { el.remove(); }, 300);
    }, 3000);
  }

  docxFile.addEventListener('change', function (e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append('file', file);
    fetch('/api/import-docx', { method: 'POST', body: form })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.text != null) {
          textInput.value = data.text;
          showToast('已导入 Word 文档');
        } else {
          showToast(data.error || '导入失败', true);
        }
      })
      .catch(function () { showToast('上传失败', true); });
    e.target.value = '';
  });

  function renderBlock1(normalized) {
    const div = document.createElement('div');
    div.className = 'block block-normalized';
    div.innerHTML = '<h4>文本规范化</h4><pre class="normalized-text"></pre>';
    div.querySelector('.normalized-text').textContent = normalized || '（无）';
    return div;
  }

  function renderBlock2(segmented, topWords, chartId) {
    const div = document.createElement('div');
    div.className = 'block block-segment';
    div.innerHTML = '<h4>分词结果与词频</h4><pre class="segmented-text"></pre><p class="top-words-label">Top 词频</p><div class="chart-wrap"><canvas id="' + chartId + '"></canvas></div>';
    div.querySelector('.segmented-text').textContent = segmented || '（无）';
    return div;
  }

  function renderBlock3(posList) {
    const div = document.createElement('div');
    div.className = 'block block-pos';
    div.innerHTML = '<h4>词性标注</h4><p class="pos-legend">名词 <span class="n">红</span> / 动词 <span class="v">蓝</span> / 形容词 <span class="a">绿</span></p><div class="pos-text"></div>';
    const container = div.querySelector('.pos-text');
    if (posList && posList.length) {
      posList.forEach(function (item) {
        const span = document.createElement('span');
        span.textContent = item.word;
        span.style.color = item.color || '#616161';
        span.title = item.pos || '';
        container.appendChild(span);
      });
    } else {
      container.textContent = '（无）';
    }
    return div;
  }

  function renderBlock4(wordcloudBase64) {
    const div = document.createElement('div');
    div.className = 'block block-wordcloud';
    div.innerHTML = '<h4>词云</h4><div class="wordcloud-img"></div>';
    const wrap = div.querySelector('.wordcloud-img');
    if (wordcloudBase64) {
      const img = document.createElement('img');
      img.src = 'data:image/png;base64,' + wordcloudBase64;
      img.alt = '词云';
      wrap.appendChild(img);
    } else {
      wrap.textContent = '（无数据或生成失败）';
    }
    return div;
  }

  function drawChart(canvasId, topWords) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !topWords || !topWords.length) return;
    const ctx = canvas.getContext('2d');
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: topWords.map(function (x) { return x.word; }),
        datasets: [{
          label: '词频',
          data: topWords.map(function (x) { return x.count; }),
          backgroundColor: 'rgba(33, 150, 243, 0.7)',
          borderColor: 'rgb(33, 150, 243)',
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { beginAtZero: true }
        }
      }
    });
  }

  function buildCard(methodId, methodName, data) {
    const card = document.createElement('div');
    card.className = 'method-card card';
    card.dataset.method = methodId;
    const chartId = 'chart-' + methodId + '-' + Date.now();
    card.innerHTML = '<h3 class="method-title">' + methodName + '</h3><div class="blocks"></div>';
    const blocks = card.querySelector('.blocks');
    blocks.appendChild(renderBlock1(data.normalized));
    blocks.appendChild(renderBlock2(data.segmented, data.top_words, chartId));
    blocks.appendChild(renderBlock3(data.pos_list));
    blocks.appendChild(renderBlock4(data.wordcloud_base64));
    setTimeout(function () { drawChart(chartId, data.top_words); }, 50);
    return card;
  }

  function runOne(methodId, text) {
    const params = getParams(methodId);
    return fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text, method: methodId, params: params })
    }).then(function (r) {
      if (!r.ok) return r.json().then(function (e) { throw new Error(e.error || '请求失败'); });
      return r.json();
    });
  }

  btnAnalyze.addEventListener('click', function () {
    const text = (textInput.value || '').trim();
    if (!text) {
      showToast('请先输入或导入文本', true);
      return;
    }
    btnAnalyze.disabled = true;
    cardsContainer.innerHTML = '<div class="loading">正在分析…</div>';
    methodTabs.innerHTML = '';

    const promises = METHODS.map(function (m) {
      return runOne(m.id, text).then(function (data) {
        return { method: m, data: data };
      }).catch(function (err) {
        return { method: m, error: err.message };
      });
    });

    Promise.all(promises).then(function (resultsList) {
      cardsContainer.innerHTML = '';
      const resultsTabs = [];
      resultsList.forEach(function (r, i) {
        const tab = document.createElement('button');
        tab.type = 'button';
        tab.className = 'tab-btn' + (i === 0 ? ' active' : '');
        tab.textContent = r.method.name;
        tab.dataset.method = r.method.id;
        tab.dataset.index = String(i);
        methodTabs.appendChild(tab);
        let card;
        if (r.error) {
          card = document.createElement('div');
          card.className = 'method-card card';
          card.dataset.method = r.method.id;
          card.innerHTML = '<h3 class="method-title">' + r.method.name + '</h3><p class="error-msg">' + r.error + '</p>';
          cardsContainer.appendChild(card);
        } else {
          card = buildCard(r.method.id, r.method.name, r.data);
          cardsContainer.appendChild(card);
        }
        resultsTabs.push({ tab: tab, card: card });
        tab.addEventListener('click', function () {
          resultsTabs.forEach(function (x) { x.tab.classList.remove('active'); });
          tab.classList.add('active');
          card.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
      });
      btnAnalyze.disabled = false;
    }).catch(function () {
      showToast('分析失败', true);
      btnAnalyze.disabled = false;
    });
  });
})();
