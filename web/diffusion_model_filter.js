import { app } from "../../../scripts/app.js";
import { installDiffusionModelFilter } from "./diffusion_model_filter.mjs?v=20261208-1";

app.registerExtension({
    name: "Oneko.DiffusionModelFilter",
    nodeCreated: installDiffusionModelFilter,
    loadedGraphNode(node) {
        installDiffusionModelFilter(node)?.(false);
    },
});
