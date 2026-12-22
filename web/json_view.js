import { app } from "../../../scripts/app.js";

function element(tag, className, text = "") {
    const el = document.createElement(tag);
    el.className = className;
    el.textContent = text;
    return el;
}

function treeRow(key, value, depth = 0) {
    const array = Array.isArray(value);
    const group = value !== null && typeof value === "object";
    const inline = array && value.length <= 8 && value.every(n => typeof n === "number" || typeof n === "bigint");
    const name = element("span", "key", key === "" ? '""' : key);
    if (!group || inline) {
        const row = element("div", "leaf");
        if (depth) row.append(name, ": ");
        const text = inline ? "[" + value.join(", ") + "]" : String(value);
        const type = inline ? "number" : typeof value;
        row.append(element("span", type, text === "" ? '""' : text));
        return row;
    }

    const keys = Object.keys(value);
    const details = element("details", "branch");
    const summary = element("summary", "heading");
    const label = value.label ?? value.name;
    const count = array ? "[" + keys.length + "]" : "{" + keys.length + "}";
    summary.append(name, element("span", "count", count));
    if (typeof label === "string") summary.append(element("span", "label", label));
    details.append(summary);
    const populate = () => {
        if (!details.open || details.childElementCount > 1) return;
        const children = element("div", "children");
        let index = 0;
        const more = element("button", "", "Weitere anzeigen");
        const nextPage = () => {
            more.remove();
            const end = Math.min(index + 100, keys.length);
            while (index < end) {
                const k = keys[index++];
                children.append(treeRow(array ? "[" + k + "]" : k, value[k], depth + 1));
            }
            if (index < keys.length) children.append(more);
        };
        more.onclick = nextPage;
        nextPage();
        details.append(children);
    };
    details.open = depth === 0 || (depth === 1 && keys.length <= 50);
    if (details.open) populate();
    else details.ontoggle = populate;
    return details;
}

function createViewer(node) {
    const host = element("div", "oneko-json");
    const style = element("style", "", `
        .oneko-json {
            display: flex; flex-direction: column; min-height: 0; overflow: hidden;
            background: #1c1f24; color: #dce1e8; border-radius: 6px; color-scheme: dark;
            font: 13px/1.5 Consolas, monospace; text-align: left;
        }
        .oneko-json .tools:not([hidden]) { display: flex; gap: 5px; padding: 7px; background: #262a31; }
        .oneko-json :is(button, select) {
            font: 12px system-ui; padding: 4px 8px; border: 0; border-radius: 4px;
            background: #353b45; color: #e1e6ee; cursor: pointer;
        }
        .oneko-json button:hover { background: #454d5b; }
        .oneko-json button[aria-pressed=true] { color: #b7e5ff; background: #294960; }
        .oneko-json .copy { margin-left: auto; }
        .oneko-json .view {
            flex: 1; overflow: auto; overscroll-behavior: contain; padding: 8px;
            white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; cursor: text;
        }
        .oneko-json .heading { display: list-item; cursor: pointer; padding: 3px; user-select: none; }
        .oneko-json .heading:hover { background: #2b333d; }
        .oneko-json .children { margin-left: 8px; border-left: 1px solid #414957; padding-left: 9px; }
        .oneko-json .leaf { padding: 3px 4px; }
        .oneko-json .key { color: #92ceff; font-weight: bold; }
        .oneko-json .count { color: #a4afbf; margin: 0 8px; }
        .oneko-json :is(.number, .bigint) { color: #ffcd8b; }
        .oneko-json :is(.boolean, .object) { color: #daaaff; }
        .oneko-json .label { color: #a0e5c4; }
        .oneko-json .error { color: #ffb79c; margin-bottom: 8px; }
    `);
    const tools = element("div", "tools");
    const tree = element("button", "", "Baum");
    const original = element("button", "", "Original");
    const entry = element("select", "");
    entry.title = "Ergebnis";
    const copy = element("button", "copy", "Kopieren");
    copy.title = "Originaltext kopieren";
    const view = element("div", "view", "STRING verbinden und Workflow ausführen.");
    tools.append(tree, original, entry, copy);
    tools.hidden = true;
    host.append(style, tools, view);
    host.addEventListener("wheel", event => event.stopPropagation(), { passive: true });

    let texts = [];
    let raw = false;
    const current = () => texts[entry.selectedIndex];
    function render() {
        tree.setAttribute("aria-pressed", String(!raw));
        original.setAttribute("aria-pressed", String(raw));
        view.scrollTop = 0;
        const text = current();
        if (raw) {
            view.textContent = text;
            return;
        }
        let value;
        try {
            value = JSON.parse(text, (key, v, context) => {
                if (typeof v === "number" && !Number.isSafeInteger(v) && /^-?\d+$/.test(context?.source)) {
                    return BigInt(context.source);
                }
                return v;
            });
        } catch (error) {
            view.replaceChildren(element("div", "error", "Ungültiges JSON · " + error.message), text);
            return;
        }
        view.replaceChildren(treeRow("JSON", value));
    }
    tree.onclick = () => { raw = false; render(); };
    original.onclick = () => { raw = true; render(); };
    entry.onchange = render;
    copy.onclick = async () => {
        try {
            await navigator.clipboard.writeText(current());
            copy.textContent = "Kopiert";
        } catch {
            copy.textContent = "Fehler";
        }
        setTimeout(() => { copy.textContent = "Kopieren"; }, 1500);
    };

    const widget = node.addDOMWidget("json_view", "oneko_json_view", host, { serialize: false });
    widget.serialize = false;
    widget.computeLayoutSize = () => ({ minWidth: 300, minHeight: 150 });
    node.setSize([540, 480]);
    return (values) => {
        if (!values?.length) return;
        texts = values;
        entry.replaceChildren(...texts.map((_, i) => new Option((i + 1) + " / " + texts.length)));
        entry.hidden = texts.length === 1;
        tools.hidden = false;
        render();
    };
}

app.registerExtension({
    name: "Oneko.JSONView",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "OnekoJSONView") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const show = createViewer(this);
            const executed = this.onExecuted;
            this.onExecuted = function (message) {
                executed?.apply(this, arguments);
                show(message.json_view);
            };
            return result;
        };
    },
});
