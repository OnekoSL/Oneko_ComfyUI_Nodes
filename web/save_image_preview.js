import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// Copies of a workflow in different browser tabs can share both graph and node IDs.
function prefixFor(node) {
    const slot = node.inputs.findIndex(input => input.name === "filename_prefix");
    const source = slot >= 0 && node.getInputNode(slot);
    if (source?.type !== "BetterString" || source.inputs.some(input => input.link != null)) return;
    const value = source.widgets?.find(widget => widget.name === "string")?.value;
    if (typeof value === "string" && value && !value.includes("%")) return value.replaceAll("\\", "/");
}

function matches(image, prefix) {
    if (image?.type !== "output") return false;
    const folder = image.subfolder?.replaceAll("\\", "/");
    const path = folder ? folder + "/" + image.filename : image.filename;
    return path?.startsWith(prefix + "_") && /^\d{5,}_\.png$/.test(path.slice(prefix.length + 1));
}

async function restorePreview() {
    const graph = app.rootGraph;
    if (document.hidden || !graph?.id || !graph.nodes.some(node => node.type.startsWith("Oneko"))) return;
    const saves = graph.nodes.filter(node => node.type === "SaveImage");
    if (saves.length !== 1) return;
    const [node] = saves;
    if (node.imgs?.length || node.flags.collapsed || node.mode !== 0) return;
    const prefix = prefixFor(node);
    if (!prefix) return;

    const previous = app.nodeOutputs[node.id];
    let output = previous;
    if (!matches(previous?.images?.[0], prefix)) {
        const query = new URLSearchParams({ workflow_id: graph.id, status: "completed", limit: 32 });
        const response = await api.fetchApi("/jobs?" + query);
        if (!response.ok) return;
        const { jobs } = await response.json();
        const job = jobs.find(({ preview_output: image }) =>
            image?.nodeId === String(node.id) && matches(image, prefix));
        if (!job) return;
        const detail = await api.fetchApi("/jobs/" + encodeURIComponent(job.id));
        if (!detail.ok) return;
        output = (await detail.json()).outputs?.[node.id];
        if (!output?.images?.length || !output.images.every(image => matches(image, prefix))) return;
    }

    // Let a newer execution or a tab change win over a pending history request.
    if (graph !== app.rootGraph || graph.getNodeById(node.id) !== node || prefixFor(node) !== prefix ||
        node.imgs?.length || app.nodeOutputs[node.id] !== previous) return;
    app.nodeOutputs[node.id] = { ...output, images: [...output.images] };
    graph.setDirtyCanvas(true, true);
}

let timer;
function scheduleRestore() {
    clearTimeout(timer);
    if (!document.hidden) {
        timer = setTimeout(() => restorePreview().catch(error =>
            console.warn("Oneko: Vorschau konnte nicht geladen werden", error)), 1000);
    }
}

app.registerExtension({
    name: "Oneko.SaveImagePreview",
    setup() {
        document.addEventListener("visibilitychange", scheduleRestore);
        api.addEventListener("execution_success", scheduleRestore);
        api.addEventListener("reconnected", scheduleRestore);
    },
    afterLoadGraph: scheduleRestore,
});
