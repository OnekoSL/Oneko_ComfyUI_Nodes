import assert from "node:assert/strict";
import test from "node:test";
import { migrateReferenceInputs, preserveReferenceRoles } from "../web/ollama_reference_roles.mjs";

test("resizing preserves roles by socket and loading restores the saved graph's values", () => {
    let activeCount = 2;
    let loading = false;
    const node = { widgets: [] };
    const selector = {
        name: "references",
        get value() { return activeCount; },
        set value(next) {
            activeCount = next;
            node.widgets = [selector, ...Array.from({ length: next }, (_, index) => ({
                name: `references.role_${index + 1}`, value: loading ? "loaded" : "",
            }))];
        },
    };
    selector.value = 2;
    preserveReferenceRoles(node, () => loading);
    node.widgets[1].value = "Motiv links";
    node.widgets[2].value = "nur Licht";
    selector.value = 3;
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), ["Motiv links", "nur Licht", ""]);
    selector.value = 1;
    assert.equal(node.widgets[1].value, "Motiv links");
    loading = true;
    selector.value = 2;
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), ["loaded", "loaded"]);
});

test("old single-output workflows keep every sampling field, custom descriptions and prompt link", () => {
    const outputs = ["prompt", "word_salad", "style_anchor", "left", "right", "top", "bottom"]
        .map(name => ({ name, type: "STRING" }));
    const settings = [901, "randomize", "http://localhost:11434", "32768", 0.77, 0.84, 36, "Kompakt"];
    const legacy = {
        widgets_values: ["Ein Bild", "model", "moss_image", "4 Bilder",
            "Person links", "Person mittig", "Person rechts", "alt\nzweite Rolle", ...settings],
        outputs: [{ ...outputs[0], links: [42] }],
        size: [641, 588],
    };
    const migrated = migrateReferenceInputs(legacy, outputs);
    assert.deepEqual(migrated.widgets_values.slice(4), [
        "Person", "Links", "Person", "Mitte", "Person", "Rechts", "alt\nzweite Rolle", "Automatisch", ...settings,
    ]);
    assert.deepEqual(migrated.outputs[0].links, [42]);
    assert.deepEqual(migrated.outputs.map(item => item.name), outputs.map(item => item.name));
    assert.equal(migrateReferenceInputs(migrated, outputs), migrated);
    assert.equal(legacy.outputs.length, 1);
    const named = migrateReferenceInputs({
        widgets_values_named: { references: "1 Bild", "references.role_1": "Person rechts" },
        outputs: legacy.outputs,
    }, outputs);
    assert.equal(named.widgets_values_named["references.role_1"], "Person");
    assert.equal(named.widgets_values_named["references.position_1"], "Rechts");
});

test("resizing preserves all surviving role and position pairs and the scene height", () => {
    let count = 0;
    const node = {
        widgets: [], size: [640, 740],
        computeSize() { return [640, 500 + count * 48]; },
        setSize(size) { this.size = size; },
    };
    const selector = {
        name: "references",
        get value() { return count; },
        set value(next) {
            count = next;
            node.widgets = [selector];
            for (let n = 1; n <= next; n++) {
                node.widgets.push({ name: "references.role_" + n, value: "Motiv" },
                    { name: "references.position_" + n, value: "Automatisch" });
            }
        },
    };
    selector.value = 2;
    preserveReferenceRoles(node, () => false);
    node.widgets[1].value = "Person";
    node.widgets[2].value = "Links";
    node.widgets[3].value = "Kleidung";
    node.widgets[4].value = "Links";
    selector.value = 16;
    assert.equal(node.widgets.length, 33);
    assert.equal(node.widgets[32].label, "Position für Bild 16");
    selector.value = 2;
    assert.deepEqual(node.size, [640, 740]);
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), ["Person", "Links", "Kleidung", "Links"]);
});

test("labels match the image number and legacy roles stay local to their own menu", () => {
    const choices = ["Motiv", "Style", "Person rechts"];
    const node = {
        inputs: [{ name: "references.image_1" }, { name: "references.image_2" }],
        widgets: [
            { name: "references", value: "2 Bilder" },
            { name: "references.role_1", value: "Motiv", options: { values: choices } },
            { name: "references.role_2", value: "Style", options: { values: choices } },
        ],
        onConfigure(value) { this.widgets[1].value = value; },
    };
    preserveReferenceRoles(node, () => false);
    node.onConfigure("Kleidung der Person im Vordergrund");
    assert.deepEqual(node.inputs.map(input => input.label), ["Bild 1", "Bild 2"]);
    assert.deepEqual(node.widgets.slice(1).map(w => w.label), ["Rolle für Bild 1", "Rolle für Bild 2"]);
    assert.deepEqual(node.widgets[1].options.values, ["Kleidung der Person im Vordergrund", ...choices]);
    assert.deepEqual(node.widgets[2].options.values, ["Motiv", "Style", "Person rechts"]);
});

test("temporary values while a graph is loading do not become role options", () => {
    const node = { widgets: [] };
    const count = {
        name: "references",
        get value() { return "2 Bilder"; },
        set value(next) {
            node.widgets = [count, {
                name: "references.role_1", value: "Ausführlich", options: { values: ["Motiv", "Style"] },
            }];
        },
    };
    node.widgets = [count];
    preserveReferenceRoles(node, () => true);
    count.value = "2 Bilder";
    node.widgets[1].value = "Style";
    node.onConfigure();
    assert.deepEqual(node.widgets[1].options.values, ["Motiv", "Style"]);
});
