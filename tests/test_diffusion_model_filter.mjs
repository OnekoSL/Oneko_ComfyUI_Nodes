import assert from "node:assert/strict";
import { test } from "node:test";
import { installDiffusionModelFilter } from "../web/diffusion_model_filter.mjs";

const ANIMA = "ANIMA\\anidreamTrueyiff_v10.safetensors";
const MOSS_A = "MOSS\\Hooch_Moss_v10.safetensors";
const MOSS_B = "MOSS\\chiaroscuro_moss_v10.safetensors";
const MISSING = "MOSS\\juggernaut_moss_turbo_v1_bf16.safetensors";

function fixture({ mode = "increment-wrap", query = "MOSS", current = MISSING } = {}) {
    const calls = [];
    const control = {
        name: "control_after_generate", type: "combo", value: mode,
        beforeQueued(...args) { calls.push(["before", this, args]); },
        afterQueued() { calls.push(["after", this]); },
    };
    const filter = { name: "control_filter_list", type: "string", value: query };
    const model = {
        name: "unet_name", type: "combo", value: current,
        options: { values: [ANIMA, MOSS_A, MOSS_B] }, linkedWidgets: [control, filter],
        callback(value) { calls.push(["selected", value]); },
    };
    const node = {
        comfyClass: "OnekoDiffusionClipVaeCyclerLoader", inputs: [],
        widgets: [model, control, filter], properties: {},
        graph: { setDirtyCanvas() { calls.push(["dirty"]); } },
    };
    return { node, model, control, filter, calls };
}

test("active MOSS filter prevents an unfiltered first-option fallback", () => {
    const { node, model, control } = fixture();
    const originalAfter = control.afterQueued;
    installDiffusionModelFilter(node);
    assert.deepEqual(model.options.values, [MOSS_A, MOSS_B]);
    model.value = model.options.values[0];
    assert.equal(model.value, MOSS_A);
    assert.equal(control.afterQueued, originalAfter);
});

test("a restored missing model is replaced only inside its filter", () => {
    const { node, model } = fixture();
    installDiffusionModelFilter(node)(false);
    assert.equal(model.value, MOSS_A);
});

test("an ANIMA selection cannot enter a filtered prompt", () => {
    const { node, model, control, calls } = fixture({ current: ANIMA });
    installDiffusionModelFilter(node);
    control.beforeQueued("queue-context");
    assert.deepEqual(calls[0], ["before", control, ["queue-context"]]);
    assert.equal(model.serializeValue(), MOSS_A);
    assert.equal(model.value, MOSS_A);
});

test("serialization also repairs changes made after the queue callback", () => {
    const { node, model } = fixture({ current: MOSS_B });
    installDiffusionModelFilter(node);
    model.value = ANIMA;
    assert.equal(model.serializeValue(), MOSS_A);
});

test("inventory refresh retains filtering and can remove the selected model", () => {
    const { node, model } = fixture({ current: MOSS_A });
    installDiffusionModelFilter(node);
    model.options.values = [ANIMA, MOSS_B];
    assert.deepEqual(model.options.values, [MOSS_B]);
    assert.equal(model.serializeValue(), MOSS_B);
});

test("clearing or changing the filter uses the complete refreshed inventory", () => {
    const { node, model, filter } = fixture();
    installDiffusionModelFilter(node);
    model.options.values = [ANIMA, MOSS_B];
    filter.value = "";
    assert.deepEqual(model.options.values, [ANIMA, MOSS_B]);
    filter.value = "ANIMA";
    assert.deepEqual(model.options.values, [ANIMA]);
    assert.equal(model.serializeValue(), ANIMA);
});

test("substring filters ignore case and regex filters retain Core semantics", () => {
    const { node, model, filter } = fixture({ query: "moss" });
    installDiffusionModelFilter(node);
    assert.deepEqual(model.options.values, [MOSS_A, MOSS_B]);
    filter.value = "/^MOSS[\\\\/].*chiaroscuro/";
    assert.deepEqual(model.options.values, [MOSS_B]);
    assert.equal(model.serializeValue(), MOSS_B);
});

test("no matches blocks both queueing and serialization without falling back", () => {
    const { node, model, control } = fixture();
    const restore = installDiffusionModelFilter(node);
    model.options.values = [ANIMA];
    assert.deepEqual(model.options.values, []);
    assert.doesNotThrow(() => restore(false));
    assert.throws(() => control.beforeQueued(), /Kein verfügbares Modell.*MOSS/);
    assert.throws(() => model.serializeValue(), /Kein verfügbares Modell/);
    assert.equal(model.value, MISSING);
});

test("invalid regex is harmless to rendering but blocks queueing", () => {
    const { node, model, control } = fixture({ query: "/[/" });
    const restore = installDiffusionModelFilter(node);
    assert.deepEqual(model.options.values, []);
    assert.doesNotThrow(() => restore(false));
    assert.throws(() => control.beforeQueued(), /reguläre Ausdruck.*ungültig/);
    assert.throws(() => model.serializeValue(), /reguläre Ausdruck.*ungültig/);
});

test("fixed mode retains the native unfiltered choice", () => {
    const { node, model, control } = fixture({ mode: "fixed", current: ANIMA });
    installDiffusionModelFilter(node);
    assert.deepEqual(model.options.values, [ANIMA, MOSS_A, MOSS_B]);
    assert.equal(model.serializeValue(), ANIMA);
    control.value = "increment-wrap";
    assert.equal(model.serializeValue(), MOSS_A);
});

test("connected model inputs retain their native behavior", () => {
    const { node, model } = fixture({ current: ANIMA });
    node.inputs.push({ name: "unet_name", widget: { name: "unet_name" }, link: 0 });
    installDiffusionModelFilter(node);
    assert.deepEqual(model.options.values, [ANIMA, MOSS_A, MOSS_B]);
    assert.equal(model.serializeValue(), ANIMA);
});

test("valid selections and existing serializers are preserved", async () => {
    const { node, model, calls } = fixture({ current: MOSS_B });
    const args = [{ widgets_values: [] }, 0];
    model.serializeValue = async function (...received) {
        assert.equal(this, model);
        assert.deepEqual(received, args);
        return this.value;
    };
    installDiffusionModelFilter(node);
    assert.equal(await model.serializeValue(...args), MOSS_B);
    assert.deepEqual(calls, []);
});

test("repeated setup keeps hooks, widget order, names and saved values intact", () => {
    const { node, model, control, calls } = fixture({ current: MOSS_B });
    const original = JSON.stringify(node.widgets.map(w => [w.name, w.type, w.value]));
    const restore = installDiffusionModelFilter(node);
    const before = control.beforeQueued;
    assert.equal(installDiffusionModelFilter(node), restore);
    assert.equal(control.beforeQueued, before);
    assert.equal(JSON.stringify(node.widgets.map(w => [w.name, w.type, w.value])), original);
    control.beforeQueued();
    assert.equal(calls.filter(([event]) => event === "before").length, 1);
    assert.equal(model.value, MOSS_B);
});

test("other loaders are not modified", () => {
    const { node, model } = fixture();
    node.comfyClass = "NukunDiffusionClipVaeCyclerLoader";
    const options = Object.getOwnPropertyDescriptor(model.options, "values");
    assert.equal(installDiffusionModelFilter(node), null);
    assert.deepEqual(Object.getOwnPropertyDescriptor(model.options, "values"), options);
    assert.equal(model.serializeValue, undefined);
});
