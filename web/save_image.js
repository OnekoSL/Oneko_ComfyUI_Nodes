import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const viewers = new WeakMap();
const historyLimit = 10;

function prefixFor(node) {
    const slot = node.inputs.findIndex(input => input.name === "filename_prefix");
    const source = slot >= 0 && node.getInputNode(slot);
    if (source && (source.type !== "BetterString" || source.inputs.some((_, i) => source.isInputConnected(i)))) {
        return "link:" + source.id;
    }
    const widget = (source || node).widgets.find(w => w.name === (source ? "string" : "filename_prefix"));
    return String(widget?.value ?? "").trim().replaceAll("\\", "/");
}

function pathOf(item) {
    return item.subfolder ? item.subfolder + "/" + item.filename : item.filename;
}

function createViewer(node) {
    const host = document.createElement("div");
    host.className = "oneko-saved";
    host.tabIndex = 0;
    host.innerHTML = `
        <style>
            .oneko-saved { display:flex; flex-direction:column; min-height:0; overflow:hidden;
                border-radius:8px; background:#1b1e22; color:#e4e9ef; font:13px/1.35 system-ui; }
            .oneko-saved:focus-visible { outline:2px solid #78b9ce; outline-offset:-2px; }
            .oneko-saved header, .oneko-saved footer { display:flex; align-items:center; gap:7px; padding:7px 10px; }
            .oneko-saved header { background:#252930; }
            .oneko-saved strong { flex:1; color:#95e0ba; font-weight:600; }
            .oneko-saved strong.warn { color:#ffbb88; }
            .oneko-saved button { border:0; background:#3a414c; color:inherit; border-radius:5px;
                padding:3px 9px; font:600 16px system-ui; cursor:pointer; }
            .oneko-saved button:hover { background:#4d5a69; }
            .oneko-saved button:disabled { opacity:.35; cursor:default; }
            .oneko-saved section { display:grid; place-items:center; flex:1; min-height:0;
                grid-template: minmax(0,1fr) / minmax(0,1fr); background:#121518; color:#aab5c2; }
            .oneko-saved img { height:100%; width:100%; object-fit:contain; }
            .oneko-saved footer { justify-content:space-between; flex-wrap:wrap; }
            .oneko-saved a { color:#a8dbff; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
            .oneko-saved small { font-size:12px; color:#bcc6d1; font-variant-numeric:tabular-nums; }
        </style>
        <header><strong role="status">Bereit</strong>
            <button type="button" aria-label="Vorheriges Bild" title="Vorheriges Bild (←)">←</button>
            <span title="Nur die Vorschau ist begrenzt. Alle Dateien bleiben im Ausgabeordner."></span>
            <button type="button" aria-label="Nächstes Bild" title="Nächstes Bild (→)">→</button>
        </header>
        <section></section>
        <footer><a target="_blank" rel="noopener"></a><small></small></footer>`;
    const [back, next] = host.querySelectorAll("button");
    const status = host.querySelector("strong");
    const position = host.querySelector("span");
    const stage = host.querySelector("section");
    const file = host.querySelector("a");
    const info = host.querySelector("small");
    let history = [], index = -1, key, lastOutput;

    function report(text, warning = false) {
        status.textContent = text;
        status.classList.toggle("warn", warning);
    }

    function show(i, retryLoad = true) {
        index = i;
        back.disabled = i <= 0;
        next.disabled = i >= history.length - 1;
        position.textContent = "Letzte " + historyLimit + " Bilder · " + (i + 1) + " / " + history.length;
        const item = history[i];
        if (!item) {
            report("Bereit");
            stage.textContent = "Hier erscheint das gespeicherte Bild.";
            file.removeAttribute("href");
            file.textContent = info.textContent = "";
            return;
        }

        const { filename, subfolder, metadata, oneko } = item;
        const query = new URLSearchParams({ filename, subfolder, type: "output", t: Date.now() });
        file.href = api.apiURL("/view?" + query);
        file.textContent = pathOf(item);
        file.title = file.textContent + " öffnen";
        const bytes = oneko.bytes;
        const size = bytes < 1024 ? bytes + " B" : bytes < 1048576 ?
            (bytes / 1024).toFixed(1) + " KiB" : (bytes / 1048576).toFixed(2) + " MiB";
        info.textContent = metadata.width + " × " + metadata.height + " · " + size;
        if (oneko.sidecars.length) info.textContent += " · + JSON";
        info.title = oneko.sidecars.join(", ");
        report("Vorschau lädt …");
        const image = new Image();
        image.alt = filename;
        image.draggable = false;
        image.onload = () => {
            if (stage.firstChild !== image) return;
            report("✓ Gespeichert und geprüft" + (oneko.attempt > 1 ? " · Versuch " + oneko.attempt : ""));
        };
        image.onerror = () => {
            if (stage.firstChild !== image) return;
            if (retryLoad) {
                setTimeout(() => {
                    if (stage.firstChild === image) show(i, false);
                }, 650);
                return;
            }
            report("Vorschau nicht verfügbar", true);
            const retry = document.createElement("button");
            retry.textContent = "Erneut laden";
            retry.onclick = () => show(index);
            stage.replaceChildren(retry);
        };
        stage.replaceChildren(image);
        image.src = file.href;
    }

    function restore() {
        const scope = JSON.stringify([node.graph.id, node.id, prefixFor(node)]);
        if (key === scope) return;
        key = scope;
        history = [];
        try {
            const cached = JSON.parse(sessionStorage.getItem("oneko.saved:" + key));
            if (Array.isArray(cached)) {
                history = cached.slice(-historyLimit);
                if (cached.length > historyLimit) remember();
            }
        } catch { /* Storage is optional in private sessions. */ }
        show(history.length - 1);
    }

    function remember() {
        // A nearly full session cache may have room for fewer than ten paths.
        let entries = history;
        while (entries.length) {
            try {
                sessionStorage.setItem("oneko.saved:" + key, JSON.stringify(entries));
                return;
            } catch (error) {
                if (error.name !== "QuotaExceededError") return;
                entries = entries.slice(Math.ceil(entries.length / 2));
            }
        }
    }

    function accept(output) {
        const items = output?.images?.filter(item => item?.oneko && item.type === "output");
        if (!items?.length || !node.graph) return;
        const workflow = items[0].oneko.workflow_id;
        if (workflow && workflow !== node.graph.rootGraph.id) return;
        const prefix = prefixFor(node);
        if (!prefix.startsWith("link:") && items[0].oneko.prefix !== prefix) return;
        restore();
        const incoming = new Set(items.map(pathOf));
        history = history.filter(item => !incoming.has(pathOf(item))).concat(items).slice(-historyLimit);
        remember();
        show(history.length - 1);
    }

    function move(step) {
        if (history[index + step]) {
            host.focus({ preventScroll: true });
            show(index + step);
        }
    }
    back.onclick = () => move(-1);
    next.onclick = () => move(1);
    host.addEventListener("keydown", event => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        event.stopPropagation();
        move(event.key === "ArrowLeft" ? -1 : 1);
    });
    stage.onpointerdown = () => host.focus({ preventScroll: true });
    const widget = node.addDOMWidget("oneko_saved", "oneko_saved", host, { serialize: false, hideOnZoom: false });
    widget.serialize = false;
    widget.computeLayoutSize = () => ({ minWidth: 360, minHeight: 260 });
    node.setSize([520, 600]);
    show(-1);

    // This instance uses its own file viewer instead of a second LiteGraph image grid.
    node.onDrawBackground = () => {
        const output = app.nodeOutputs[node.id];
        if (output !== lastOutput && node.graph === app.rootGraph) {
            lastOutput = output;
            accept(output);
        }
    };
    node.onExecuted = output => {
        lastOutput = app.nodeOutputs[node.id];
        accept(output);
    };
    function recover(output) {
        const latest = output.images.at(-1);
        if (!history.length || pathOf(history.at(-1)) !== pathOf(latest)) accept(output);
    }
    return { restore, report, recover };
}

app.registerExtension({
    name: "Oneko.SaveImage",
    nodeCreated(node) {
        if (node.comfyClass === "OnekoSaveImage") viewers.set(node, createViewer(node));
    },
    afterLoadGraph() {
        for (const node of app.rootGraph.nodes) viewers.get(node)?.restore();
    },
    setup() {
        // A background tab can miss the canvas callback even when its socket receives the result.
        api.addEventListener("executed", ({ detail }) => {
            const image = detail.output?.images?.[0];
            if (!image?.oneko?.workflow_id || image.oneko.workflow_id !== app.rootGraph.id) return;
            const node = app.rootGraph.getNodeById(detail.display_node || detail.node);
            queueMicrotask(() => viewers.get(node)?.recover(detail.output));
        });
        api.addEventListener("execution_error", ({ detail }) => {
            if (detail.node_type !== "OnekoSaveImage") return;
            const graph = app.rootGraph;
            if (detail.workflow_id && detail.workflow_id !== graph.id) return;
            viewers.get(graph.getNodeById(detail.node_id))?.report("Speichern fehlgeschlagen", true);
        });
    },
});
