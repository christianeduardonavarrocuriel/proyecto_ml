from __future__ import annotations

import os
from pathlib import Path
import web

from controllers.cargar_csv import CargarCSV
from controllers.entrenar import Entrenar
from controllers.explorar_datos import ExplorarDatos
from controllers.predecir import Predecir
from controllers.preprocesar import Preprocesar
from models.sesion_ml import asegurar_directorios

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

urls: tuple[str, ...] = (
    "/", "controllers.cargar_csv.CargarCSV",
    "/cargar_csv", "controllers.cargar_csv.CargarCSV",
    "/explorar_datos", "controllers.explorar_datos.ExplorarDatos",
    "/preprocesar", "controllers.preprocesar.Preprocesar",
    "/entrenar", "controllers.entrenar.Entrenar",
    "/predecir", "controllers.predecir.Predecir",
)

asegurar_directorios()
app = web.application(urls, globals())

if __name__ == "__main__":
    app.run()