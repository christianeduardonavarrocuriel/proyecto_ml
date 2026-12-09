"""Controlador para estadística descriptiva, vista previa y gráficos exploratorios (RF02, RF03)."""

from __future__ import annotations

from typing import Any
import web

from controllers.render_helper import render
from models.datos_model import (
    calcular_estadisticas,
    generar_graficos_exploratorios,
    leer_csv_ruta,
)
from models.sesion_ml import cargar_estado


class ExplorarDatos:
    """Presenta estadísticas descriptivas, primeros 5 registros y gráficos."""

    def GET(self) -> Any:
        """Renderiza la vista de exploración del dataset activo."""
        estado = cargar_estado()
        if not estado.tiene_dataset() or not estado.dataset_path:
            raise web.seeother("/cargar_csv?msg=sin_dataset")

        try:
            df = leer_csv_ruta(estado.dataset_path)
            estadisticas = calcular_estadisticas(df)
            graficos = generar_graficos_exploratorios(df)
            return render.explorar_datos(
                estado=estado,
                estadisticas=estadisticas,
                graficos=graficos,
                error=None,
            )
        except Exception as exc:
            return render.explorar_datos(
                estado=estado,
                estadisticas=None,
                graficos=[],
                error=f"Error al explorar el dataset: {exc}",
            )
