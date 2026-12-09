import assert from "node:assert/strict";
import test from "node:test";
import { preserveReferenceRoles } from "../web/ollama_reference_roles.mjs";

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
