import assert from "node:assert/strict";
import test from "node:test";
import { migrateReferenceInputs, preserveReferenceRoles, showReferenceHelp } from "../web/ollama_reference_roles.mjs";

const roles = ["Motiv", "Hintergrund", "Style", "Szene", "Person", "Farbpalette",
    "Licht", "Gesicht", "Gesichtsausdruck", "Pose", "Kleidung", "Kameraperspektive", "Bildaufbau"];

test("output warning follows mode, restored connections and disconnected cables", async t => {
    globalThis.LGraphBadge = class { constructor(options) { Object.assign(this, options); } };
    t.after(() => { delete globalThis.LGraphBadge; });
    const mode = { name: "output_mode", value: "Präprompt" };
    const other = { text: "other" };
    const node = {
        widgets: [{ name: "references" }, mode], badges: [other],
        outputs: [{ name: "prompt", links: [0] }, { name: "word_salad", links: [] }],
        onConnectionsChange() { return 42; },
    };
    preserveReferenceRoles(node, () => false);
    assert.match(node.badges[1].text, /prompt inaktiv → Prompt/);
    assert.equal(node.onConnectionsChange(), 42);
    node.outputs[1].links.push(1);
    await Promise.resolve();
    assert.match(node.badges[1].text, /Beides/);
    mode.value = "Beides";
    mode.callback(mode.value);
    assert.deepEqual(node.badges, [other]);
    mode.value = "Prompt";
    mode.callback(mode.value);
    assert.match(node.badges[1].text, /word_salad inaktiv → Beides/);
    node.outputs[0].links = null;
    node.onConfigure();
    await Promise.resolve();
    assert.match(node.badges[1].text, /Präprompt wählen/);
    node.outputs[1].links = [];
    node.onConnectionsChange();
    await Promise.resolve();
    assert.deepEqual(node.badges, [other]);
    assert.equal(mode.value, "Prompt");
});

test("incomplete outputs are flagged until the next run without replacing wiring warnings", t => {
    globalThis.LGraphBadge = class { constructor(options) { Object.assign(this, options); } };
    t.after(() => { delete globalThis.LGraphBadge; });
    const node = {
        widgets: [{ name: "references" }, { name: "output_mode", value: "Prompt" }], badges: [],
        outputs: [{ name: "prompt", links: [0] }, { name: "word_salad", links: [1] }],
        onExecuted(message) { assert.equal(this, node); return message; },
    };
    preserveReferenceRoles(node, () => false);
    const output = { reference_warnings: ["Prompt übersprungen (dress fehlt)"] };
    assert.equal(node.onExecuted(output), output);
    node.onExecuted(output);
    assert.equal(node.badges.length, 2);
    assert.match(node.badges[1].text, /Prompt übersprungen.*dress/);
    node.onExecuted({ reference_warnings: [] });
    assert.equal(node.badges.length, 1);
    assert.match(node.badges[0].text, /word_salad inaktiv/);
});

function settingsNode(values) {
    const widgets = Object.entries({ references: "2 Bilder", ...values }).map(([name, value]) => ({ name, value }));
    const node = { widgets };
    const fields = Object.fromEntries(widgets.map(widget => [widget.name, widget]));
    preserveReferenceRoles(node, () => false);
    function select(name, value) {
        fields[name].value = value;
        fields[name].callback(value);
    }
    return { fields, select, node };
}

test("sampling hints show the current values, interaction and defaults without changing the controls", () => {
    const defaults = { temperature: 1, top_p: 0.95, top_k: 64 };
    const { fields, select, node } = settingsNode(defaults);
    for (const [name, value] of Object.entries(defaults)) {
        assert.equal(fields[name].value, value);
        assert.match(fields[name].tooltip, /Oneko-Standard/);
    }
    assert.match(fields.top_p.tooltip, /95 %/);
    select("top_p", 0.8);
    assert.match(fields.top_p.tooltip, /80 %/);
    select("top_k", 1);
    assert.match(fields.temperature.tooltip, /nur eine Wahl/);
    assert.match(fields.top_p.tooltip, /keinen Spielraum/);
    select("top_k", 0);
    assert.match(fields.top_k.tooltip, /entfällt/);
    assert.doesNotMatch(fields.temperature.tooltip, /nur eine Wahl/);
    select("temperature", 0);
    assert.match(fields.top_k.tooltip, /temperature 0/);
    assert.match(fields.top_p.tooltip, /temperature 0/);
    fields.temperature.value = 1.25;
    fields.top_p.value = 1;
    node.onConfigure();
    assert.match(fields.temperature.tooltip, /1,25/);
    assert.match(fields.top_p.tooltip, /entfällt/);
    assert.equal(fields.top_k.value, 0);
});

test("profile and output affect the detail and fill hints, including after loading a workflow", () => {
    const { fields, select, node } = settingsNode({
        target_profile: "z_image", detail_level: "Ausführlich", output_mode: "Prompt", fill_mode: "Nur Vorgaben",
        instruction: "", ollama_model: "my-model", ollama_url: "http://localhost:11434", context_length: "8192",
        seed: 0, control_after_generate: "fixed", other_extension: "unchanged",
    });
    assert.match(fields.detail_level.tooltip, /110–170 Wörter/);
    assert.match(fields.fill_mode.tooltip, /ohne Wirkung/);
    select("target_profile", "illustrious");
    assert.match(fields.detail_level.tooltip, /20–35 Tags/);
    select("output_mode", "Präprompt");
    assert.match(fields.detail_level.tooltip, /keine feste Wortzahl/);
    assert.doesNotMatch(fields.fill_mode.tooltip, /ohne Wirkung/);
    fields.output_mode.value = "Beides";
    fields.detail_level.value = "Kompakt";
    node.onConfigure();
    assert.match(fields.detail_level.tooltip, /8–14 Tags/);
    assert.match(fields.ollama_model.tooltip, /Vision/);
    assert.match(fields.context_length.tooltip, /8192/);
    assert.match(fields.ollama_url.tooltip, /Referenzbilder/);
    assert.match(fields.seed.tooltip, /Bildgenerator/);
    assert.match(fields.instruction.tooltip, /Vorrang/);
    assert.equal(fields.other_extension.tooltip, undefined);
    assert.equal(fields.other_extension.callback, undefined);
});

test("regional target explains the shared SDXL encoders and the tag convention", () => {
    const { fields, select } = settingsNode({target_profile: "Automatisch", detail_level: "Kompakt"});
    assert.match(fields.target_profile.tooltip, /CLIP-L und CLIP-G ergeben SDXL/);
    select("target_profile", "Pony V6");
    assert.match(fields.target_profile.tooltip, /score_8_up/);
    assert.match(fields.detail_level.tooltip, /8–14 Tags/);
    select("target_profile", "Illustrious XL");
    assert.match(fields.target_profile.tooltip, /Booru-Tags/);
    select("target_profile", "SDXL");
    assert.doesNotMatch(fields.detail_level.tooltip, /8–14 Tags/);
});

test("each role explains its features and use, without changing values or replacing callbacks", () => {
    let calls = 0;
    const rendered = [];
    const widget = {
        name: "references.role_1", value: "Motiv", tooltip: "Freie Rolle", widgetId: "id",
        options: { values: [...roles] },
        setNodeId(id) { rendered.push([id, this.tooltip]); },
        callback(value, extra) {
            assert.equal(this, widget);
            assert.equal(value, this.value);
            calls++;
            return extra;
        },
    };
    const other = { name: "references.role_2", value: "Hintergrund" };
    const node = { id: 8, widgets: [{ name: "references" }, widget, other] };
    preserveReferenceRoles(node, () => false);
    assert.match(widget.tooltip, /Hauptmotiv/);
    assert.match(other.tooltip, /Umgebung/);
    const callback = widget.callback;
    node.onConfigure();
    assert.equal(widget.callback, callback);
    for (const role of roles) {
        widget.value = role;
        assert.equal(widget.callback(role, 42), 42);
        const [title, features, usage] = widget.tooltip.split("\n\n");
        assert.equal(title, role);
        assert.ok(features.trim() && usage.trim());
        if (role === "Hintergrund") assert.match(features, /Tageszeit/);
        if (role === "Gesichtsausdruck") {
            assert.match(features, /Stärke/);
            assert.match(features, /Augenformen/);
            assert.match(usage, /Position/);
        }
        if (role === "Style") {
            assert.match(usage, /Handlung/);
            assert.match(features, /Bildmedium.*Zeichentechnik.*Ornamentik.*Formensprache/);
        }
        if (role === "Person") assert.match(features, /Vorrang/);
        assert.deepEqual(rendered.at(-1), [node.id, widget.tooltip]);
        assert.equal(widget.value, role);
        assert.match(other.tooltip, /^Hintergrund/);
    }
    assert.equal(calls, roles.length);
    assert.deepEqual(widget.options.values, roles);
    widget.value = "Eigene Beschreibung";
    node.onConfigure();
    assert.equal(widget.tooltip, "Freie Rolle");
});

test("canvas hints belong only to the opening widget, even for identical options on other nodes", () => {
    const menus = [];
    const doc = { createElement: () => ({}), querySelectorAll: () => menus };
    const menu = () => ({ ownerDocument: doc, matches: () => true });
    const unrelated = menu();
    menus.push(unrelated);
    const combo = (name, value) => ({ name, value, type: "combo", onClick() {
        const opened = menu();
        menus.push(opened);
        return opened;
    } });
    const role = combo("references.role_1", "Motiv");
    const seedMode = combo("control_after_generate", "fixed");
    const node = { widgets: [{ name: "references" }, role, seedMode] };
    preserveReferenceRoles(node, () => false);
    // A browser without Popover support uses the same descriptions as a native title.
    function hover(menu, value, enabled = true) {
        const item = { dataset: { value }, closest: () => menu, contains: () => false };
        showReferenceHelp({ target: { closest: () => item } }, () => enabled);
        return item.title;
    }
    const event = { e: { target: { ownerDocument: doc } } };
    const own = role.onClick(event);
    assert.match(hover(own, "Pose"), /Körperhaltung/);
    assert.equal(hover(own, "Pose", false), undefined);
    assert.equal(hover(own, "Eigene Rolle"), undefined);
    assert.equal(hover(unrelated, "Pose"), undefined);
    assert.match(hover(seedMode.onClick(event), "increment"), /Erhöht/);
    assert.equal(hover(unrelated, "increment"), undefined);
});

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
    assert.match(node.widgets[1].tooltip, /^Person/);
    assert.match(node.widgets[3].tooltip, /^Kleidung/);
    assert.match(node.widgets[31].tooltip, /^Motiv/);
    assert.match(node.widgets[32].tooltip, /^Automatisch/);
    assert.equal(node.widgets[32].label, "Position für Bild 16");
    selector.value = 2;
    assert.deepEqual(node.size, [640, 740]);
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), ["Person", "Links", "Kleidung", "Links"]);
});

test("style switches survive a reference count change without overriding loaded values", () => {
    let loading = false;
    let count = 0;
    const node = {};
    const selector = {
        name: "references",
        get value() { return count; },
        set value(next) {
            count = next;
            node.widgets = [selector, { name: "style_medium", value: true },
                { name: "style_technique", value: true }, { name: "style_ornaments", value: false },
                { name: "style_shape_language", value: false }];
        },
    };
    selector.value = 1;
    preserveReferenceRoles(node, () => loading);
    for (const widget of node.widgets.slice(1)) widget.value = !widget.value;
    selector.value = 4;
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), [false, false, true, true]);
    loading = true;
    selector.value = 2;
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), [true, true, false, false]);
});

test("regional Sculpt retains independent settings and labels when the image count changes", () => {
    let count = 0;
    const node = { comfyDynamic: { dynamicCombo: { sculpt: { inputSpec: ["COMFY_DYNAMICCOMBO_V3", {
        options: [{ key: "Manuell", inputs: { optional: {
            positive_enabled: ["BOOLEAN", { display_name: "Positiv · Sculpt" }],
            negative_intensity: ["FLOAT", { display_name: "Negativ · Intensität" }],
        } } }],
    }] } } } };
    const mode = {
        name: "sculpt",
        get value() { return this.saved; },
        set value(next) {
            this.saved = next;
            node.widgets = [selector, mode];
            if (next === "Manuell") node.widgets.push({ name: "sculpt.positive_enabled", value: true },
                { name: "sculpt.negative_intensity", value: 1 });
        },
    };
    const selector = {
        name: "references",
        get value() { return count; },
        set value(next) { count = next; mode.value = "Aus"; },
    };
    selector.value = 1;
    preserveReferenceRoles(node, () => false);
    mode.value = "Manuell";
    mode.callback();
    assert.equal(mode.label, "CLIP Sculpt");
    assert.equal(node.widgets[2].label, "Positiv · Sculpt");
    node.widgets[2].value = false;
    node.widgets[3].value = 2.25;
    selector.value = 4;
    assert.deepEqual(node.widgets.slice(1).map(w => w.value), ["Manuell", false, 2.25]);
    assert.equal(node.widgets[3].label, "Negativ · Intensität");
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
