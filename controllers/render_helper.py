"""Utilidad compartida de renderizado de plantillas para los controladores."""

from __future__ import annotations

from pathlib import Path
import web

from models.sesion_ml import cargar_estado

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"

render = web.template.render(
    str(TEMPLATES_DIR),
    base="template",
    globals={
        "estado_actual": cargar_estado,
        "getattr": getattr,
        "len": len,
        "str": str,
    },
)
