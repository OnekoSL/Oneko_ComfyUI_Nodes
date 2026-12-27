"""ComfyUI editor for the local sampling database. No client-supplied paths are opened."""

import asyncio

import comfy.samplers
import folder_paths

from . import model_database as db
from .hero_file_browser import _is_local_request

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    web = PromptServer = None


def _inventory():
    data, revision = db.read_database()
    files = [folder + "/" + name.replace("\\", "/")
             for folder in db.MODEL_FOLDERS for name in folder_paths.get_filename_list(folder)]
    return {"revision": revision, "models": data["models"], "model_types": data["model_types"],
            "detected": data.get("detected", {}),
            "type_labels": db.TYPE_LABELS,
            "files": files, "samplers": comfy.samplers.KSampler.SAMPLERS,
            "schedulers": comfy.samplers.KSampler.SCHEDULERS}


async def model_database_request(request):
    headers = {"Cache-Control": "no-store"}
    if not _is_local_request(request):
        return web.json_response({"error": "Der Editor ist nur lokal verfügbar."}, status=403, headers=headers)
    try:
        if request.method == "GET":
            result = await asyncio.to_thread(_inventory)
        else:
            if request.content_type != "application/json" or request.headers.get("Sec-Fetch-Site") == "cross-site":
                raise db.DatabaseError("Ungültige Anfrage an die Modelldatenbank.")
            if request.content_length is None or request.content_length > 16384:
                raise db.DatabaseError("Datenbankeintrag zu groß.")
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {"section", "name", "fields", "revision"}:
                raise db.DatabaseError("Unvollständige Anfrage.")
            revision = await asyncio.to_thread(db.save_entry, **body)
            result = {"revision": revision}
        return web.json_response(result, headers=headers)
    except db.DatabaseError as exc:
        status = 409 if isinstance(exc, db.DatabaseConflict) else 400
        return web.json_response({"error": str(exc)}, status=status, headers=headers)
    except (OSError, ValueError, RecursionError):
        return web.json_response({"error": "Die Modelldatenbank konnte nicht verarbeitet werden."},
                                 status=400, headers=headers)


if web is not None and getattr(PromptServer, "instance", None) is not None:
    routes = PromptServer.instance.routes
    routes.get("/oneko/model-database")(model_database_request)
    routes.post("/oneko/model-database")(model_database_request)
