/**
 * NER 渲染：实体高亮模式 + BIO 序列模式。
 * 暴露全局 window.NER 命名空间。
 */
(function (global) {
    "use strict";

    const TYPE_LABEL = { PER: "PER", ORG: "ORG", LOC: "LOC" };

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    /**
     * 渲染实体高亮：根据 entities 的 start/end 切片原文。
     * @param {HTMLElement} container 渲染目标容器
     * @param {string} text 原文
     * @param {Array<{text:string,type:string,start:number,end:number}>} entities
     */
    function renderHighlight(container, text, entities) {
        if (!container) return;
        if (!text) {
            container.innerHTML = '<div class="empty-state">请在上方输入文本并点击「识别」。</div>';
            return;
        }

        const sorted = (entities || []).slice().sort((a, b) => a.start - b.start);
        let cursor = 0;
        let html = "";
        for (const ent of sorted) {
            if (ent.start < cursor) continue; // 防御重叠
            if (ent.start > cursor) {
                html += escapeHtml(text.slice(cursor, ent.start));
            }
            const surface = escapeHtml(text.slice(ent.start, ent.end));
            const tag = TYPE_LABEL[ent.type] || ent.type;
            html += `<span class="ent ent-${ent.type}" title="${tag}">${surface}<span class="ent-tag">${tag}</span></span>`;
            cursor = ent.end;
        }
        if (cursor < text.length) {
            html += escapeHtml(text.slice(cursor));
        }
        container.innerHTML = html;
    }

    /**
     * 渲染 BIO 序列：每个 token 上方显示文字、下方显示 BIO 标签。
     * @param {HTMLElement} container
     * @param {Array<{token:string,tag:string}>} bioTokens
     */
    function renderBio(container, bioTokens) {
        if (!container) return;
        if (!bioTokens || !bioTokens.length) {
            container.innerHTML = '<div class="empty-state">暂无 BIO 序列。</div>';
            return;
        }
        const parts = ['<div class="bio-stream">'];
        for (const item of bioTokens) {
            const tag = item.tag || "O";
            const klass = tag === "O" ? "tag-O" : "tag-" + tag.split("-")[1];
            parts.push(
                `<span class="bio-token ${klass}">` +
                    `<span class="token-text">${escapeHtml(item.token)}</span>` +
                    `<span class="token-tag">${escapeHtml(tag)}</span>` +
                `</span>`
            );
        }
        parts.push("</div>");
        container.innerHTML = parts.join("");
    }

    global.NER = { renderHighlight, renderBio };
})(window);
