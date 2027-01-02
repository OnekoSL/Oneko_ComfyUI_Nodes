import assert from "node:assert/strict";
import { test } from "node:test";
import { installOllamaClipFilter } from "../web/ollama_clip_filter.mjs";

function setup() {
    const choices = ["[Anima] q:1", "[MOSS] q:2", "[MOSS] q:3", "[Krea 2] q:4"];
    const model = { name: "model", value: choices[2], options: { values: choices } };
    const profile = { name: "profile", value: "moss_image" };
    const node = { type: "OnekoOllamaCLIPLoader", widgets: [profile, model] };
    installOllamaClipFilter(node);
    installOllamaClipFilter(node);
    return { choices, model, change(value) { profile.value = value; profile.callback(value); } };
}

test("Ollama CLIP retains saved selection, filters on profile change and restores all models", () => {
    const { choices, model, change } = setup();
    assert.equal(model.value, choices[2]);
    assert.deepEqual(model.options.values, choices.slice(1, 3));
    change("krea2");
    assert.equal(model.value, choices[3]);
    change("anima");
    assert.deepEqual(model.options.values, [choices[0]]);
    assert.equal(model.value, choices[0]);
    change("auto");
    assert.deepEqual(model.options.values, choices);
    assert.equal(model.value, choices[0]);
});

test("Ollama CLIP can refresh models while filtered and does not silently use the wrong architecture", () => {
    const { model, change } = setup();
    model.options.values = ["[Anima] other:1"];
    change("krea2");
    assert.deepEqual(model.options.values, []);
    assert.match(model.value, /Kein passendes Modell/);
    change("auto");
    assert.equal(model.value, "[Anima] other:1");
});
