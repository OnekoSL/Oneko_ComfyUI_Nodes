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

test("the viewer labels and keeps the latest ten across batches, repeated events and reloads", () => {
    const storage = new Map();
    const { node, fields } = viewer(storage);
    for (let i = 1; i <= 51; i++) node.onExecuted(batch(i, 1));
    assert.equal(fields.span.textContent, "Letzte 10 Bilder · 10 / 10");
    assert.equal(fields.a.textContent, "51.png");
    node.onExecuted(batch(52, 60));
    node.onExecuted(batch(52, 60));
    const restored = viewer(storage);
    assert.equal(restored.fields.span.textContent, "Letzte 10 Bilder · 10 / 10");
    assert.equal(restored.fields.a.textContent, "111.png");
    for (let i = 0; i < 9; i++) restored.back.onclick();
    assert.equal(restored.fields.a.textContent, "102.png");
    assert.equal(restored.back.disabled, true);
    restored.next.onclick();
    assert.equal(restored.fields.a.textContent, "103.png");
});

test("old session data is trimmed on reload", () => {
    const storage = new Map([['oneko.saved:["workflow",1,"serie"]', JSON.stringify(batch(1, 150).images)]]);
    assert.equal(viewer(storage).fields.a.textContent, "150.png");
    assert.equal(JSON.parse([...storage.values()][0]).length, 10);
});

test("a full session cache keeps recent paths without truncating the live viewer", () => {
    const storage = new Map();
    const { node, fields } = viewer(storage, 5);
    node.onExecuted(batch(1, 80));
    assert.equal(fields.span.textContent, "Letzte 10 Bilder · 10 / 10");
    const restored = viewer(storage, 5);
    assert.equal(restored.fields.a.textContent, "80.png");
    assert.equal(restored.fields.span.textContent, "Letzte 10 Bilder · 5 / 5");
});
