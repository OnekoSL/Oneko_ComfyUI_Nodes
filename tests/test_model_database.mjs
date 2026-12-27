import assert from "node:assert/strict";
import { test } from "node:test";
import { entryFields, installDatabaseButton, selectedModel } from "../web/model_database.mjs";

test("the editor uses category and folder, including from the connected loader", () => {
    const node = { widgets: [{ name: "unet_name", value: "MOSS\\new.safetensors" }] };
    const auto = { inputs: [{ name: "model" }], getInputNode: () => node };
    assert.equal(selectedModel(auto), "diffusion_models/MOSS/new.safetensors");
    node.widgets = [{ name: "ckpt_name", value: "MOSS\\new.safetensors" }];
    assert.equal(selectedModel(node), "checkpoints/MOSS/new.safetensors");
    node.inputs = [{ name: "ckpt_name", link: 1 }];
    assert.equal(selectedModel(auto), "");
});

test("file settings and free type defaults preserve numeric zero and omit blank values", () => {
    const form = [["model_type", "  New FineTune 2.0  "], ["steps", "12"], ["cfg", "0"],
        ["shift", "3.25"], ["sampler_name", "euler"], ["sampler_name_2", ""], ["switch_step", " "]];
    const common = { steps: 12, cfg: 0, shift: 3.25, sampler_name: "euler" };
    assert.deepEqual(entryFields(form, "models"), { ...common, model_type: "New FineTune 2.0" });
    assert.deepEqual(entryFields(form, "model_types"), common);
});

test("editing only CFG does not pin prefilled values or lose manual fields", () => {
    const defaults = { model_type: "MOSS", variant: "standard", steps: 30, cfg: 3, sampler_name: "euler" };
    const form = Object.entries(defaults).map(([field, value]) => [field, String(value)]);
    assert.deepEqual(entryFields(form, "models", defaults), {});
    form.find(([name]) => name === "cfg")[1] = "0";
    assert.deepEqual(entryFields(form, "models", defaults), { cfg: 0 });
    delete defaults.steps; // Already manual, even though its value happens to match the first run.
    assert.deepEqual(entryFields(form, "models", defaults), { cfg: 0, steps: 30 });
});

test("install the editor once without serializing buttons or changing cycled model values", () => {
    for (const type of ["OnekoDiffusionClipVaeCyclerLoader", "OnekoCheckpointCyclerLoader", "OnekoAutoSamplerSettings"]) {
        const widgets = [{ name: "unet_name", value: "next.safetensors" }];
        const node = { type, widgets, onExecuted: () => "ok", addWidget(kind, name, value, click, options) {
            const button = { kind, name, value, click, options };
            this.widgets.push(button);
            return button;
        }};
        let last;
        installDatabaseButton(node, (data) => { last = data; });
        installDatabaseButton(node, () => assert.fail());
        assert.equal(widgets.length, 2);
        assert.equal(widgets[1].serialize, false);
        const settings = { Datei: "previous.safetensors", Modell: "Test", Variante: "Turbo" };
        assert.equal(node.onExecuted({ oneko_sampling: [JSON.stringify(settings)] }), "ok");
        widgets[1].click();
        assert.deepEqual(last, settings);
        assert.match(widgets[1].label, /Test · Turbo/);
        assert.equal(widgets[0].value, "next.safetensors");
    }
    installDatabaseButton({ type: "UNETLoader", addWidget: () => assert.fail() }, () => {});
});
