"""Controlador para la carga y validación de archivos CSV (RF01)."""

from __future__ import annotations

from typing import Any
import web

from controllers.render_helper import render
from models.datos_model import ERROR_CSV_MSG, guardar_y_validar_csv
from models.sesion_ml import cargar_estado, reiniciar_desde_dataset


class CargarCSV:
    """Maneja la vista y subida de datasets CSV."""

    def GET(self) -> Any:
        """Renderiza el formulario de carga de CSV."""
        params = web.input(msg="")
        aviso = None
        if params.msg == "sin_dataset":
            aviso = "Primero debe cargar un archivo CSV válido para continuar con el pipeline."
        estado = cargar_estado()
        return render.cargar_csv(error=None, aviso=aviso, estado=estado)

    def POST(self) -> Any:
        """Valida, almacena el CSV y redirige a la exploración de datos."""
        estado = cargar_estado()
        try:
            formulario = web.input(archivo={})
            archivo = formulario.get("archivo")
            if archivo is None or not getattr(archivo, "filename", ""):
                return render.cargar_csv(error=ERROR_CSV_MSG, aviso=None, estado=estado)

            nombre_original: str = str(archivo.filename)
            contenido: bytes = archivo.file.read()
            ruta_guardada, nombre_limpio = guardar_y_validar_csv(nombre_original, contenido)
            reiniciar_desde_dataset(str(ruta_guardada), nombre_limpio)
        except (ValueError, OSError, RuntimeError):
            return render.cargar_csv(error=ERROR_CSV_MSG, aviso=None, estado=estado)
        except Exception:
            return render.cargar_csv(error=ERROR_CSV_MSG, aviso=None, estado=estado)

        raise web.seeother("/explorar_datos")
