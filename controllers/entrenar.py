"""Controlador para selección de algoritmo, entrenamiento y evaluación (RF05, RF06)."""

from __future__ import annotations

from typing import Any
import web

from controllers.render_helper import render
from models.modelo_ml import entrenar_y_evaluar
from models.sesion_ml import cargar_estado, guardar_estado


class Entrenar:
    """Gestiona el entrenamiento de Regresión Lineal y Regresión Logística."""

    def GET(self) -> Any:
        """Renderiza la vista de configuración y resultados de entrenamiento."""
        estado = cargar_estado()
        if not estado.tiene_dataset():
            raise web.seeother("/cargar_csv?msg=sin_dataset")
        if not estado.tiene_preprocesamiento():
            raise web.seeother("/preprocesar?msg=sin_preprocesar")

        params = web.input(msg="")
        aviso = None
        if params.msg == "sin_modelo":
            aviso = "Debe entrenar y guardar un modelo antes de realizar predicciones."

        return render.entrenar(
            estado=estado,
            exito=None,
            error=None,
            aviso=aviso,
        )

    def POST(self) -> Any:
        """Ejecuta train_test_split, ajusta el Pipeline, evalúa métricas y serializa en .pkl."""
        estado = cargar_estado()
        if not estado.tiene_dataset():
            raise web.seeother("/cargar_csv?msg=sin_dataset")
        if not estado.tiene_preprocesamiento():
            raise web.seeother("/preprocesar?msg=sin_preprocesar")

        try:
            datos = web.input(tipo_modelo="regresion", porcentaje_train="80", seed="123")
            tipo_modelo = str(datos.get("tipo_modelo", "regresion")).strip()

            try:
                porcentaje_train = int(datos.get("porcentaje_train", 80))
            except ValueError:
                porcentaje_train = 80
            if porcentaje_train < 50 or porcentaje_train > 90:
                raise ValueError("El porcentaje de entrenamiento debe estar entre 50% y 90%.")

            try:
                seed = int(datos.get("seed", 123))
            except ValueError as exc:
                raise ValueError("La semilla (seed) debe ser un número entero válido.") from exc

            test_size = round((100 - porcentaje_train) / 100.0, 2)
            resultado = entrenar_y_evaluar(
                estado=estado,
                tipo_modelo=tipo_modelo,
                test_size=test_size,
                seed=seed,
            )

            estado.modelo_path = resultado["modelo_path"]
            estado.modelo_nombre = resultado["modelo_nombre"]
            estado.tipo_modelo = tipo_modelo
            estado.metricas = resultado["metricas"]
            estado.grafico_modelo = resultado["grafico_modelo"]
            guardar_estado(estado)

            return render.entrenar(
                estado=estado,
                exito="Modelo entrenado y guardado exitosamente",
                error=None,
                aviso=None,
            )
        except ValueError as exc:
            return render.entrenar(
                estado=estado,
                exito=None,
                error=str(exc),
                aviso=None,
            )
        except Exception as exc:
            return render.entrenar(
                estado=estado,
                exito=None,
                error=f"Error al entrenar el modelo: {exc}",
                aviso=None,
            )
