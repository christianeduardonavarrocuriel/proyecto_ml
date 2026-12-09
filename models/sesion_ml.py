"""Gestión persistente del estado de la sesión del pipeline de Machine Learning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
CSV_DIR = STATIC_DIR / "csv"
MODELOS_DIR = STATIC_DIR / "modelos"
GRAFICOS_DIR = STATIC_DIR / "graficos"
STATE_FILE = STATIC_DIR / "estado_sesion.json"


def asegurar_directorios() -> None:
    """Crea los directorios de almacenamiento requeridos si no existen."""
    for directory in (STATIC_DIR, CSV_DIR, MODELOS_DIR, GRAFICOS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class EstadoSesion:
    """Representa el estado actual del flujo de trabajo de ciencia de datos."""

    dataset_path: Optional[str] = None
    dataset_nombre: Optional[str] = None
    dataset_transformado_path: Optional[str] = None
    columnas_x: list[str] = field(default_factory=list)
    columna_y: Optional[str] = None
    escalador: Optional[str] = None
    preprocesado: bool = False
    modelo_path: Optional[str] = None
    modelo_nombre: Optional[str] = None
    tipo_modelo: Optional[str] = None
    metricas: dict[str, Any] = field(default_factory=dict)
    grafico_modelo: Optional[str] = None
    numericas_x: list[str] = field(default_factory=list)
    categoricas_x: list[str] = field(default_factory=list)
    categorias_x: dict[str, list[str]] = field(default_factory=dict)

    def tiene_dataset(self) -> bool:
        """Verifica si existe un dataset CSV activo en disco."""
        return bool(self.dataset_path and Path(self.dataset_path).is_file())

    def tiene_preprocesamiento(self) -> bool:
        """Verifica si se seleccionaron X, y y se aplicó el preprocesamiento."""
        return bool(
            self.tiene_dataset()
            and self.preprocesado
            and self.columnas_x
            and self.columna_y
        )

    def tiene_modelo(self) -> bool:
        """Verifica si existe un modelo serializado .pkl disponible."""
        return bool(
            self.tiene_preprocesamiento()
            and self.modelo_path
            and Path(self.modelo_path).is_file()
        )


def cargar_estado() -> EstadoSesion:
    """Carga el estado de sesión desde disco o devuelve uno nuevo."""
    asegurar_directorios()
    if not STATE_FILE.is_file():
        return EstadoSesion()
    try:
        raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return EstadoSesion(**raw)
    except (OSError, TypeError, ValueError):
        return EstadoSesion()


def guardar_estado(estado: EstadoSesion) -> None:
    """Persiste el estado de sesión en disco en formato JSON."""
    asegurar_directorios()
    try:
        STATE_FILE.write_text(
            json.dumps(asdict(estado), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise RuntimeError(f"No se pudo guardar el estado de la sesión: {exc}") from exc


def reiniciar_desde_dataset(dataset_path: str, dataset_nombre: str) -> EstadoSesion:
    """Crea un nuevo estado limpio al cargar un nuevo dataset CSV."""
    estado = EstadoSesion(
        dataset_path=dataset_path,
        dataset_nombre=dataset_nombre,
    )
    guardar_estado(estado)
    return estado
