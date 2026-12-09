"""Controlador para inferencia sobre nuevos datos con el Pipeline serializado (RF07)."""

from __future__ import annotations

from typing import Any
import web

from controllers.render_helper import render
from models.modelo_ml import ejecutar_prediccion
from models.sesion_ml import cargar_estado


class Predecir:
    """Genera el formulario dinámico de predicción y muestra los resultados."""

    def GET(self) -> Any:
        """Renderiza el formulario con campos acordes a las variables predictoras (X)."""
        estado = cargar_estado()
        if not estado.tiene_dataset():
            raise web.seeother("/cargar_csv?msg=sin_dataset")
        if not estado.tiene_preprocesamiento():
            raise web.seeother("/preprocesar?msg=sin_preprocesar")
        if not estado.tiene_modelo():
            raise web.seeother("/entrenar?msg=sin_modelo")

        return render.predecir(
            estado=estado,
            resultado=None,
            valores_previos={},
            error=None,
        )

    def POST(self) -> Any:
        """Carga el modelo .pkl, transforma los nuevos datos y ejecuta predict()."""
        estado = cargar_estado()
        if not estado.tiene_modelo() or not estado.modelo_path or not estado.tipo_modelo:
            raise web.seeother("/entrenar?msg=sin_modelo")

        datos_form = web.input()
        valores_previos: dict[str, str] = {
            col: str(datos_form.get(col, "")) for col in estado.columnas_x
        }

        try:
            resultado = ejecutar_prediccion(
                modelo_path=estado.modelo_path,
                columnas_x=estado.columnas_x,
                numericas_x=estado.numericas_x,
                datos_entrada=valores_previos,
                tipo_modelo=estado.tipo_modelo,
            )
            return render.predecir(
                estado=estado,
                resultado=resultado,
                valores_previos=valores_previos,
                error=None,
            )
        except ValueError as exc:
            return render.predecir(
                estado=estado,
                resultado=None,
                valores_previos=valores_previos,
                error=str(exc),
            )
        except Exception as exc:
            return render.predecir(
                estado=estado,
                resultado=None,
                valores_previos=valores_previos,
                error=f"Error al ejecutar la predicción: {exc}",
            )
