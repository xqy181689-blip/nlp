/**
 * 主控脚本：维护全局 state，调度 NER / Relations / Graph 三个模块。
 * 联动逻辑：
 *   - 「识别」按钮 → 请求 /api/extract → 更新 state.entities/relations/bioTokens → render()
 *   - 「BIO 标注模式」复选框 → 仅切换 highlight 渲染模式
 *   - 「加载示例」 → 填充 textarea 后自动触发识别
 */
(function () {
    "use strict";

    const state = {
        text: "",
        entities: [],
        relations: [],
        bioTokens: [],
        bioMode: false,
        examples: [],
    };

    const els = {};

    function $(id) { return document.getElementById(id); }

    function setStatus(msg, tone) {
        if (!els.status) return;
        els.status.textContent = msg || "";
        els.status.style.color = tone === "error" ? "#dc2626" : "";
    }

    /** 调度三个模块刷新视图。 */
    function render() {
        if (state.bioMode) {
            window.NER.renderBio(els.highlight, state.bioTokens);
        } else {
            window.NER.renderHighlight(els.highlight, state.text, state.entities);
        }
        window.Relations.render(els.relations, state.relations);
        window.Graph.render(els.graph, state.entities, state.relations, els.graphEmpty);
        els.entityCount.textContent = String(state.entities.length);
        els.relationCount.textContent = String(state.relations.length);
    }

    async function callExtract(text) {
        const res = await fetch("/api/extract", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });
        if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
        }
        return res.json();
    }

    async function handleExtract() {
        const text = els.input.value || "";
        state.text = text;
        if (!text.trim()) {
            state.entities = [];
            state.relations = [];
            state.bioTokens = [];
            setStatus("文本为空，请先输入或加载示例。", "error");
            render();
            return;
        }
        els.btnExtract.disabled = true;
        setStatus("识别中…");
        try {
            const data = await callExtract(text);
            state.entities = data.entities || [];
            state.relations = data.relations || [];
            state.bioTokens = data.bio_tokens || [];
            setStatus(`识别完成：${state.entities.length} 个实体，${state.relations.length} 条关系。`);
            render();
        } catch (err) {
            console.error(err);
            setStatus(`识别失败：${err.message}`, "error");
        } finally {
            els.btnExtract.disabled = false;
        }
    }

    function handleClear() {
        els.input.value = "";
        state.text = "";
        state.entities = [];
        state.relations = [];
        state.bioTokens = [];
        setStatus("");
        render();
    }

    async function loadExamples() {
        try {
            const res = await fetch("/api/examples");
            const data = await res.json();
            state.examples = data.examples || [];
            els.exampleSelect.innerHTML = '<option value="">选择示例…</option>' +
                state.examples.map((ex, i) => `<option value="${i}">${ex.name}</option>`).join("");
        } catch (err) {
            console.error("加载示例失败", err);
        }
    }

    function handleLoadExample() {
        const idx = els.exampleSelect.value;
        let example;
        if (idx === "" || idx === null) {
            example = state.examples[0];
        } else {
            example = state.examples[Number(idx)];
        }
        if (!example) {
            setStatus("暂无可用示例。", "error");
            return;
        }
        els.input.value = example.text;
        handleExtract();
    }

    function handleToggleBio(e) {
        state.bioMode = !!e.target.checked;
        if (state.bioMode) {
            window.NER.renderBio(els.highlight, state.bioTokens);
        } else {
            window.NER.renderHighlight(els.highlight, state.text, state.entities);
        }
    }

    function bind() {
        els.input = $("text-input");
        els.btnExtract = $("btn-extract");
        els.btnClear = $("btn-clear");
        els.btnLoad = $("btn-load");
        els.exampleSelect = $("example-select");
        els.toggleBio = $("toggle-bio");
        els.highlight = $("highlight-area");
        els.relations = $("relations-area");
        els.graph = $("graph-area");
        els.graphEmpty = $("graph-empty");
        els.entityCount = $("entity-count");
        els.relationCount = $("relation-count");
        els.status = $("status-info");

        els.btnExtract.addEventListener("click", handleExtract);
        els.btnClear.addEventListener("click", handleClear);
        els.btnLoad.addEventListener("click", handleLoadExample);
        els.toggleBio.addEventListener("change", handleToggleBio);
        els.input.addEventListener("keydown", (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                handleExtract();
            }
        });
        els.exampleSelect.addEventListener("change", () => {
            if (els.exampleSelect.value !== "") handleLoadExample();
        });
    }

    document.addEventListener("DOMContentLoaded", () => {
        bind();
        loadExamples();
        render();
    });
})();
