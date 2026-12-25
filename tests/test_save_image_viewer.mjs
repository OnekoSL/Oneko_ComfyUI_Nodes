import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../web/save_image.js", import.meta.url), "utf8");

function viewer(storage, capacity = Infinity) {
    let extension;
    const buttons = [{}, {}], fields = {};
    const host = {
        querySelectorAll: () => buttons,
        querySelector: name => fields[name] = {
            classList: { toggle() {} }, removeAttribute() {}, replaceChildren() {},
        },
        addEventListener() {}, focus() {},
    };
    const graph = { id: "workflow" };
    graph.rootGraph = graph;
    const node = {
        id: 1, graph, comfyClass: "OnekoSaveImage", inputs: [],
        widgets: [{ name: "filename_prefix", value: "serie" }],
        addDOMWidget: () => ({}), setSize() {},
    };
    graph.nodes = [node];
    vm.runInNewContext(source.replace(/^import .*$/gm, ""), {
        app: { rootGraph: graph, nodeOutputs: {}, registerExtension(ext) { extension = ext; } },
        api: { apiURL: path => path }, document: { createElement: () => host },
        Image: class {}, URLSearchParams,
        sessionStorage: {
            getItem: key => storage.get(key) ?? null,
            setItem(key, value) {
                if (JSON.parse(value).length > capacity) throw new DOMException("full", "QuotaExceededError");
                storage.set(key, value);
            },
        },
    });
    extension.nodeCreated(node);
    extension.afterLoadGraph();
    return { node, fields, back: buttons[0], next: buttons[1] };
}

function batch(start, length) {
    return { images: Array.from({ length }, (_, i) => ({
        filename: (start + i) + ".png", subfolder: "", type: "output",
        metadata: { width: 8, height: 8 },
        oneko: { workflow_id: "workflow", prefix: "serie", bytes: 125, sidecars: [], attempt: 1 },
    })) };
}

test("the viewer keeps all files across frame 50, repeated events, batches and reloads", () => {
    const storage = new Map();
    const { node, fields } = viewer(storage);
    for (let i = 1; i <= 51; i++) node.onExecuted(batch(i, 1));
    assert.equal(fields.span.textContent, "Verlauf 51 / 51");
    node.onExecuted(batch(52, 60));
    node.onExecuted(batch(52, 60));
    const restored = viewer(storage);
    assert.equal(restored.fields.span.textContent, "Verlauf 111 / 111");
    for (let i = 111; i > 1; i--) restored.back.onclick();
    assert.equal(restored.fields.a.textContent, "1.png");
    assert.equal(restored.back.disabled, true);
    restored.next.onclick();
    assert.equal(restored.fields.a.textContent, "2.png");
});

test("a full session cache keeps recent paths without truncating the live viewer", () => {
    const storage = new Map();
    const { node, fields } = viewer(storage, 10);
    node.onExecuted(batch(1, 80));
    assert.equal(fields.span.textContent, "Verlauf 80 / 80");
    const restored = viewer(storage, 10);
    assert.equal(restored.fields.a.textContent, "80.png");
    assert.equal(restored.fields.span.textContent, "Verlauf 10 / 10");
});
