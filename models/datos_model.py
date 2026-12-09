"""Modelo para carga, validación, estadística descriptiva y gráficos exploratorios de CSV."""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.sesion_ml import CSV_DIR, GRAFICOS_DIR, asegurar_directorios

ERROR_CSV_MSG = "Error al leer el archivo CSV. Verifique el formato y la codificación"


def _limpiar_graficos_antiguos(prefijo: str) -> None:
    """Elimina gráficos previos con el prefijo indicado para evitar acumulación."""
    for archivo in GRAFICOS_DIR.glob(f"{prefijo}*.png"):
        try:
            archivo.unlink()
        except OSError:
            pass


def leer_csv_bytes(contenido: bytes) -> tuple[pd.DataFrame, str]:
    """Intenta decodificar y parsear bytes de CSV en UTF-8 o Latin-1."""
    if not contenido or not contenido.strip():
        raise ValueError(ERROR_CSV_MSG)

    for codificacion in ("utf-8", "latin-1"):
        try:
            texto = contenido.decode(codificacion)
            df = pd.read_csv(io.StringIO(texto))
            if df.empty or len(df.columns) == 0:
                continue
            return df, codificacion
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
            continue

    raise ValueError(ERROR_CSV_MSG)


def guardar_y_validar_csv(nombre_original: str, contenido: bytes) -> tuple[Path, str]:
    """Valida extensión, codificación y estructura del CSV y lo guarda en static/csv/."""
    asegurar_directorios()
    nombre_limpio = Path(nombre_original).name
    if not nombre_limpio.lower().endswith(".csv"):
        raise ValueError(ERROR_CSV_MSG)

    df, codificacion = leer_csv_bytes(contenido)
    if df.shape[0] < 2 or df.shape[1] < 2:
        raise ValueError(ERROR_CSV_MSG)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    nombre_destino = f"dataset_{timestamp}_{uid}.csv"
    ruta_destino = CSV_DIR / nombre_destino

    try:
        df.to_csv(ruta_destino, index=False, encoding=codificacion)
    except OSError as exc:
        raise RuntimeError(f"No se pudo guardar el archivo CSV: {exc}") from exc

    return ruta_destino, nombre_limpio


def leer_csv_ruta(ruta: str | Path) -> pd.DataFrame:
    """Lee un archivo CSV existente desde disco probando UTF-8 y Latin-1."""
    ruta_path = Path(ruta)
    if not ruta_path.is_file():
        raise FileNotFoundError("El archivo CSV activo no se encuentra en el servidor.")

    for codificacion in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(ruta_path, encoding=codificacion)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue

    raise ValueError(ERROR_CSV_MSG)


def _formatear_numero(valor: Any) -> str:
    """Formatea valores numéricos para las tablas estadísticas."""
    if valor is None or pd.isna(valor):
        return "N/A"
    return f"{float(valor):.4f}".rstrip("0").rstrip(".")


def calcular_estadisticas(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula métricas descriptivas y extrae los primeros 5 registros del DataFrame."""
    resumen_columnas: list[dict[str, Any]] = []

    for col in df.columns:
        serie = df[col]
        es_numerica = pd.api.types.is_numeric_dtype(serie)
        no_nulos = int(serie.notna().sum())
        nulos = int(serie.isna().sum())

        moda_serie = serie.mode(dropna=True)
        moda = str(moda_serie.iloc[0]) if not moda_serie.empty else "N/A"

        if es_numerica and no_nulos > 0:
            media = _formatear_numero(serie.mean())
            desv_std = _formatear_numero(serie.std()) if no_nulos > 1 else "0"
            minimo = _formatear_numero(serie.min())
            maximo = _formatear_numero(serie.max())
        else:
            media = "N/A"
            desv_std = "N/A"
            minimo = "N/A"
            maximo = "N/A"

        resumen_columnas.append(
            {
                "nombre": str(col),
                "tipo": str(serie.dtype),
                "es_numerica": es_numerica,
                "no_nulos": no_nulos,
                "nulos": nulos,
                "media": media,
                "desv_std": desv_std,
                "minimo": minimo,
                "maximo": maximo,
                "moda": moda,
            }
        )

    head_df = df.head(5).copy()
    filas_preview: list[list[str]] = []
    for _, fila in head_df.iterrows():
        filas_preview.append(["NaN" if pd.isna(v) else str(v) for v in fila.tolist()])

    return {
        "total_filas": int(df.shape[0]),
        "total_columnas": int(df.shape[1]),
        "nulos_totales": int(df.isna().sum().sum()),
        "resumen_columnas": resumen_columnas,
        "preview_columnas": [str(c) for c in df.columns],
        "preview_filas": filas_preview,
    }


def generar_graficos_exploratorios(df: pd.DataFrame) -> list[dict[str, str]]:
    """Genera gráficos exploratorios PNG en static/graficos/ y devuelve sus rutas."""
    asegurar_directorios()
    _limpiar_graficos_antiguos("exp_")
    graficos: list[dict[str, str]] = []
    uid = uuid.uuid4().hex[:6]

    cols_num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cols_cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

    if cols_num:
        cols_plot = cols_num[:6]
        n = len(cols_plot)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.4 * nrows))
        axes_flat = np.atleast_1d(axes).ravel()

        for idx, col in enumerate(cols_plot):
            ax = axes_flat[idx]
            datos = df[col].dropna()
            ax.hist(datos, bins=18, color="#FE5480", edgecolor="#FFFFFF", alpha=0.9)
            ax.set_title(str(col), fontsize=10, fontweight="bold", color="#2D232E")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        for idx in range(n, len(axes_flat)):
            axes_flat[idx].axis("off")

        fig.tight_layout()
        nombre_hist = f"exp_hist_{uid}.png"
        fig.savefig(GRAFICOS_DIR / nombre_hist, dpi=120, bbox_inches="tight")
        plt.close(fig)
        graficos.append(
            {
                "titulo": "Distribución de Variables Numéricas",
                "ruta": f"/static/graficos/{nombre_hist}",
            }
        )

    if len(cols_num) >= 2:
        corr = df[cols_num[:10]].corr()
        fig, ax = plt.subplots(figsize=(max(5, len(corr.columns) * 0.85), max(4, len(corr.columns) * 0.7)))
        cax = ax.imshow(corr.values, cmap="RdPu", vmin=-1, vmax=1)
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels([str(c)[:14] for c in corr.columns], rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels([str(c)[:14] for c in corr.columns], fontsize=8)
        ax.set_title("Matriz de Correlación", fontsize=11, fontweight="bold", color="#2D232E")

        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                val = corr.iloc[i, j]
                color_txt = "#FFFFFF" if abs(val) > 0.55 else "#2D232E"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color_txt, fontsize=7.5)

        fig.tight_layout()
        nombre_corr = f"exp_corr_{uid}.png"
        fig.savefig(GRAFICOS_DIR / nombre_corr, dpi=120, bbox_inches="tight")
        plt.close(fig)
        graficos.append(
            {
                "titulo": "Mapa de Correlación de Variables Numéricas",
                "ruta": f"/static/graficos/{nombre_corr}",
            }
        )

    if cols_cat:
        col_cat = cols_cat[0]
        conteos = df[col_cat].fillna("NaN").astype(str).value_counts().head(10)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh(conteos.index[::-1], conteos.values[::-1], color="#FE5480", alpha=0.88)
        ax.set_title(f"Frecuencia de Categorías: {col_cat}", fontsize=10, fontweight="bold", color="#2D232E")
        ax.set_xlabel("Registros")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        nombre_cat = f"exp_cat_{uid}.png"
        fig.savefig(GRAFICOS_DIR / nombre_cat, dpi=120, bbox_inches="tight")
        plt.close(fig)
        graficos.append(
            {
                "titulo": f"Distribución Categórica ({col_cat})",
                "ruta": f"/static/graficos/{nombre_cat}",
            }
        )

    return graficos
