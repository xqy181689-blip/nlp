/**
 * 关系三元组表格渲染。
 * 暴露全局 window.Relations 命名空间。
 */
(function (global) {
    "use strict";

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    /**
     * @param {HTMLElement} container 渲染目标
     * @param {Array<{source:string,source_type:string,target:string,target_type:string,relation:string}>} relations
     */
    function render(container, relations) {
        if (!container) return;
        if (!relations || !relations.length) {
            container.innerHTML = '<div class="empty-state">未抽取到关系，请先识别文本。</div>';
            return;
        }
        const head = `
            <table class="rel-table">
                <thead>
                    <tr>
                        <th>主体 (Subject)</th>
                        <th>关系 (Predicate)</th>
                        <th>客体 (Object)</th>
                    </tr>
                </thead>
                <tbody>`;
        const rows = relations.map(r => `
            <tr>
                <td><span class="rel-ent t-${r.source_type || ""}">${escapeHtml(r.source)}</span></td>
                <td><span class="rel-pill">${escapeHtml(r.relation)}</span></td>
                <td><span class="rel-ent t-${r.target_type || ""}">${escapeHtml(r.target)}</span></td>
            </tr>`).join("");
        container.innerHTML = head + rows + "</tbody></table>";
    }

    global.Relations = { render };
})(window);
