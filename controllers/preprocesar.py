"""Controlador para pre-procesamiento, selección de variables X/y y escalado (RF04)."""

from __future__ import annotations

from typing import Any
import pandas as pd
import web

from controllers.render_helper import render
from models.datos_model import leer_csv_ruta
from models.modelo_ml import aplicar_preprocesamiento
from models.sesion_ml import cargar_estado, guardar_estado

ERROR_SELECCION_MSG = (
    "Debe seleccionar al menos una variable independiente (X) y una variable objetivo (y)"
)


def _obtener_info_columnas(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Devuelve metadatos básicos de cada columna para la vista de preprocesamiento."""
    info: list[dict[str, Any]] = []
    for col in df.columns:
        es_num = bool(pd.api.types.is_numeric_dtype(df[col]))
        info.append(
            {
                "nombre": str(col),
                "tipo": "Numérica" if es_num else "Categórica",
                "nulos": int(df[col].isna().sum()),
                "unicos": int(df[col].nunique(dropna=True)),
            }
        )
    return info


class Preprocesar:
    """Configura y ejecuta la transformación de variables predictoras y objetivo."""

    def GET(self) -> Any:
        """Muestra el formulario de selección de variables y escalador."""
        estado = cargar_estado()
        if not estado.tiene_dataset() or not estado.dataset_path:
            raise web.seeother("/cargar_csv?msg=sin_dataset")

        params = web.input(msg="")
        aviso = None
        if params.msg == "sin_preprocesar":
            aviso = "Debe seleccionar las variables (X, y) y aplicar el pre-procesamiento antes de entrenar."

        try:
            df = leer_csv_ruta(estado.dataset_path)
            columnas_info = _obtener_info_columnas(df)
            return render.preprocesar(
                estado=estado,
                columnas_info=columnas_info,
                resumen=None,
                error=None,
                aviso=aviso,
            )
        except Exception as exc:
            return render.preprocesar(
                estado=estado,
                columnas_info=[],
                resumen=None,
                error=f"Error al cargar las columnas del dataset: {exc}",
                aviso=None,
            )

    def POST(self) -> Any:
        """Valida la selección de X/y, aplica ColumnTransformer y persiste el estado."""
        estado = cargar_estado()
        if not estado.tiene_dataset() or not estado.dataset_path:
            raise web.seeother("/cargar_csv?msg=sin_dataset")

        df = leer_csv_ruta(estado.dataset_path)
        columnas_info = _obtener_info_columnas(df)

        try:
            datos = web.input(columnas_x=[], columna_y="", escalador="standard")
            columnas_x = [str(c) for c in datos.get("columnas_x", []) if str(c).strip()]
            columna_y = str(datos.get("columna_y", "")).strip()
            escalador = str(datos.get("escalador", "standard")).strip()

            if columna_y and columna_y in columnas_x:
                columnas_x = [c for c in columnas_x if c != columna_y]

            if not columnas_x or not columna_y:
                return render.preprocesar(
                    estado=estado,
                    columnas_info=columnas_info,
                    resumen=None,
                    error=ERROR_SELECCION_MSG,
                    aviso=None,
                )

            if escalador not in ("standard", "minmax"):
                escalador = "standard"

            resumen = aplicar_preprocesamiento(
                ruta_csv=estado.dataset_path,
                columnas_x=columnas_x,
                columna_y=columna_y,
                escalador=escalador,
            )

            estado.columnas_x = columnas_x
            estado.columna_y = columna_y
            estado.escalador = escalador
            estado.preprocesado = True
            estado.dataset_transformado_path = resumen["ruta_transformado"]
            estado.numericas_x = resumen["numericas_x"]
            estado.categoricas_x = resumen["categoricas_x"]
            estado.categorias_x = resumen["categorias_x"]
            estado.modelo_path = None
            estado.modelo_nombre = None
            estado.tipo_modelo = None
            estado.metricas = {}
            estado.grafico_modelo = None
            guardar_estado(estado)

            return render.preprocesar(
                estado=estado,
                columnas_info=columnas_info,
                resumen=resumen,
                error=None,
                aviso=None,
            )
        except ValueError as exc:
            return render.preprocesar(
                estado=estado,
                columnas_info=columnas_info,
                resumen=None,
                error=str(exc),
                aviso=None,
            )
        except Exception as exc:
            return render.preprocesar(
                estado=estado,
                columnas_info=columnas_info,
                resumen=None,
                error=f"Error durante el pre-procesamiento: {exc}",
                aviso=None,
            )
