import { app } from "../../../scripts/app.js";
import { installOllamaClipFilter } from "./ollama_clip_filter.mjs";

app.registerExtension({
    name: "Oneko.OllamaClipFilter",
    nodeCreated: installOllamaClipFilter,
    loadedGraphNode: installOllamaClipFilter,
});
