import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { installDatabaseButton, openModelDatabase } from "./model_database.mjs?v=2";

function install(node) {
    installDatabaseButton(node, (last) => openModelDatabase(api, node, last));
}

app.registerExtension({
    name: "Oneko.ModelDatabase",
    nodeCreated: install,
    loadedGraphNode: install,
});
