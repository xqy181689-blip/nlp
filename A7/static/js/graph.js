/**
 * 知识图谱可视化（vis-network）。
 * - entities → nodes（按类型染色 / 大小区分）
 * - relations → directed edges（带关系标签 + 单向箭头）
 * 暴露全局 window.Graph 命名空间。
 */
(function (global) {
    "use strict";

    const TYPE_STYLE = {
        PER: { color: "#8b5cf6", border: "#6d28d9", size: 26 },
        ORG: { color: "#f97316", border: "#c2410c", size: 22 },
        LOC: { color: "#10b981", border: "#15803d", size: 20 },
    };
    const DEFAULT_STYLE = { color: "#94a3b8", border: "#475569", size: 18 };

    let network = null;
    let nodesDataSet = null;
    let edgesDataSet = null;

    function nodeId(text, type) {
        return `${type}::${text}`;
    }

    /**
     * 将实体 / 关系数据转换为 vis-network 可消费的 nodes / edges。
     * @param {Array} entities
     * @param {Array} relations
     */
    function toGraphData(entities, relations) {
        const seen = new Map();
        const nodes = [];
        const addNode = (text, type) => {
            const id = nodeId(text, type);
            if (seen.has(id)) return id;
            const style = TYPE_STYLE[type] || DEFAULT_STYLE;
            nodes.push({
                id,
                label: text,
                group: type,
                shape: "dot",
                size: style.size,
                color: { background: style.color, border: style.border, highlight: { background: style.color, border: style.border } },
                font: { color: "#1f2937", size: 14, face: "Inter, PingFang SC, Microsoft YaHei, sans-serif" },
                title: `${text}\n类型: ${type}`,
            });
            seen.set(id, true);
            return id;
        };

        (entities || []).forEach(e => addNode(e.text, e.type));

        const edges = [];
        const edgeKey = new Set();
        (relations || []).forEach(r => {
            const fromId = addNode(r.source, r.source_type);
            const toId = addNode(r.target, r.target_type);
            const key = `${fromId}->${toId}::${r.relation}`;
            if (edgeKey.has(key)) return;
            edgeKey.add(key);
            edges.push({
                from: fromId,
                to: toId,
                label: r.relation,
                arrows: { to: { enabled: true, scaleFactor: 0.8 } },
                color: { color: "#94a3b8", highlight: "#4f46e5" },
                font: { color: "#475569", size: 12, align: "middle", strokeWidth: 4, strokeColor: "#ffffff" },
                smooth: { type: "dynamic" },
            });
        });

        return { nodes, edges };
    }

    /**
     * 渲染或刷新图谱。
     * @param {HTMLElement} container vis-network 挂载容器
     * @param {Array} entities
     * @param {Array} relations
     * @param {HTMLElement|null} emptyHint 空数据提示元素
     */
    function render(container, entities, relations, emptyHint) {
        if (!container) return;
        const { nodes, edges } = toGraphData(entities, relations);

        if (emptyHint) {
            emptyHint.classList.toggle("show", nodes.length === 0);
        }

        if (typeof vis === "undefined") {
            container.innerHTML = '<div class="empty-state">vis-network 未加载，请检查网络连接。</div>';
            return;
        }

        if (!network) {
            nodesDataSet = new vis.DataSet(nodes);
            edgesDataSet = new vis.DataSet(edges);
            const options = {
                interaction: {
                    dragNodes: true,
                    dragView: true,
                    zoomView: true,
                    hover: true,
                    tooltipDelay: 150,
                },
                physics: {
                    enabled: true,
                    stabilization: { iterations: 200, fit: true },
                    barnesHut: {
                        gravitationalConstant: -8000,
                        centralGravity: 0.3,
                        springLength: 140,
                        springConstant: 0.04,
                        damping: 0.4,
                    },
                },
                nodes: { borderWidth: 2, shadow: true },
                edges: { width: 1.5, shadow: false, arrowStrikethrough: false },
                layout: { improvedLayout: true },
            };
            network = new vis.Network(container, { nodes: nodesDataSet, edges: edgesDataSet }, options);
        } else {
            nodesDataSet.clear();
            edgesDataSet.clear();
            nodesDataSet.add(nodes);
            edgesDataSet.add(edges);
            if (nodes.length > 0) {
                network.fit({ animation: { duration: 400, easingFunction: "easeInOutQuad" } });
            }
        }
    }

    global.Graph = { render, toGraphData };
})(window);
