"""Modelo de pre-procesamiento, entrenamiento, evaluación, serialización y predicción."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from models.datos_model import leer_csv_ruta
from models.sesion_ml import (
    CSV_DIR,
    GRAFICOS_DIR,
    MODELOS_DIR,
    EstadoSesion,
    asegurar_directorios,
)


def construir_preprocesador(
    df: pd.DataFrame,
    columnas_x: list[str],
    escalador: str,
) -> tuple[ColumnTransformer, list[str], list[str], dict[str, list[str]]]:
    """Construye un ColumnTransformer para variables numéricas y categóricas."""
    numericas: list[str] = []
    categoricas: list[str] = []
    categorias_x: dict[str, list[str]] = {}

    for col in columnas_x:
        if pd.api.types.is_numeric_dtype(df[col]):
            numericas.append(col)
        else:
            categoricas.append(col)
            unicos = sorted(df[col].dropna().astype(str).unique().tolist())
            categorias_x[col] = unicos

    scaler = StandardScaler() if escalador == "standard" else MinMaxScaler()

    transformers: list[tuple[str, Any, list[str]]] = []
    if numericas:
        transformers.append(("num", scaler, numericas))
    if categoricas:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categoricas,
            )
        )

    preprocesador = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocesador, numericas, categoricas, categorias_x


def aplicar_preprocesamiento(
    ruta_csv: str,
    columnas_x: list[str],
    columna_y: str,
    escalador: str,
) -> dict[str, Any]:
    """Aplica el pre-procesamiento sobre X, guarda el dataset transformado y devuelve resumen."""
    asegurar_directorios()
    df = leer_csv_ruta(ruta_csv)

    filas_originales = int(df.shape[0])
    df_limpio = df[columnas_x + [columna_y]].dropna().copy()
    filas_limpias = int(df_limpio.shape[0])

    if filas_limpias < 5:
        raise ValueError(
            "Después de eliminar valores nulos quedan menos de 5 registros válidos para modelar."
        )

    preprocesador, numericas, categoricas, categorias_x = construir_preprocesador(
        df_limpio, columnas_x, escalador
    )
    x_transformado = preprocesador.fit_transform(df_limpio[columnas_x])

    try:
        nombres_salida = [str(n) for n in preprocesador.get_feature_names_out()]
    except AttributeError:
        nombres_salida = [f"feature_{i}" for i in range(x_transformado.shape[1])]

    df_trans = pd.DataFrame(x_transformado, columns=nombres_salida)
    df_trans[columna_y] = df_limpio[columna_y].values

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    ruta_trans = CSV_DIR / f"transformado_{timestamp}_{uid}.csv"
    df_trans.to_csv(ruta_trans, index=False, encoding="utf-8")

    preview_filas = [
        [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        for row in df_trans.head(5).values.tolist()
    ]

    return {
        "ruta_transformado": str(ruta_trans),
        "filas_originales": filas_originales,
        "filas_limpias": filas_limpias,
        "numericas_x": numericas,
        "categoricas_x": categoricas,
        "categorias_x": categorias_x,
        "columnas_salida": list(df_trans.columns),
        "preview_filas": preview_filas,
    }


def entrenar_y_evaluar(
    estado: EstadoSesion,
    tipo_modelo: str,
    test_size: float,
    seed: int,
) -> dict[str, Any]:
    """Entrena el Pipeline completo, evalúa métricas, genera gráfico y serializa en .pkl."""
    asegurar_directorios()
    if not estado.dataset_path or not estado.columna_y or not estado.columnas_x:
        raise ValueError("Faltan datos de configuración del pre-procesamiento.")

    df = leer_csv_ruta(estado.dataset_path)
    df_limpio = df[estado.columnas_x + [estado.columna_y]].dropna().copy()

    x_data = df_limpio[estado.columnas_x]
    y_data = df_limpio[estado.columna_y]

    if tipo_modelo == "regresion":
        if not pd.api.types.is_numeric_dtype(y_data):
            raise ValueError(
                f"La variable objetivo '{estado.columna_y}' no es numérica. "
                "Seleccione Regresión Logística para variables categóricas o elija una columna numérica."
            )
        estimador: Any = LinearRegression()
    elif tipo_modelo == "clasificacion":
        if y_data.nunique() < 2:
            raise ValueError(
                "La variable objetivo debe tener al menos 2 clases distintas para clasificación."
            )
        estimador = LogisticRegression(max_iter=1000, random_state=seed)
    else:
        raise ValueError("Tipo de modelo no soportado.")

    stratify_arg = None
    if tipo_modelo == "clasificacion":
        conteos_clase = y_data.value_counts()
        if (conteos_clase >= 2).all() and len(y_data) * test_size >= len(conteos_clase):
            stratify_arg = y_data

    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_arg,
    )

    escalador = estado.escalador or "standard"
    preprocesador, _, _, _ = construir_preprocesador(df_limpio, estado.columnas_x, escalador)

    pipeline = Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("modelo", estimador),
        ]
    )
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    for old_plot in GRAFICOS_DIR.glob("modelo_*.png"):
        try:
            old_plot.unlink()
        except OSError:
            pass

    uid = uuid.uuid4().hex[:6]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if tipo_modelo == "regresion":
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))
        metricas: dict[str, Any] = {
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
        }

        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        ax.scatter(y_test, y_pred, color="#FE5480", alpha=0.75, edgecolors="#FFFFFF", s=55)
        min_val = float(min(np.min(y_test), np.min(y_pred)))
        max_val = float(max(np.max(y_test), np.max(y_pred)))
        ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="#2D232E", linewidth=1.6, label="Predicción Ideal")
        ax.set_xlabel("Valores Reales", fontsize=10)
        ax.set_ylabel("Valores Predichos", fontsize=10)
        ax.set_title("Valores Reales vs. Predichos (Regresión Lineal)", fontsize=11, fontweight="bold")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        nombre_graf = f"modelo_reg_{uid}.png"
        fig.savefig(GRAFICOS_DIR / nombre_graf, dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        metricas = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
        }

        fig, ax = plt.subplots(figsize=(5.8, 4.6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="RdPu", ax=ax, colorbar=False)
        ax.set_title("Matriz de Confusión (Regresión Logística)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        nombre_graf = f"modelo_clf_{uid}.png"
        fig.savefig(GRAFICOS_DIR / nombre_graf, dpi=120, bbox_inches="tight")
        plt.close(fig)

    nombre_modelo = f"modelo_{tipo_modelo}_{timestamp}_{uid}.pkl"
    ruta_modelo = MODELOS_DIR / nombre_modelo
    joblib.dump(pipeline, ruta_modelo)

    return {
        "modelo_path": str(ruta_modelo),
        "modelo_nombre": nombre_modelo,
        "metricas": metricas,
        "grafico_modelo": f"/static/graficos/{nombre_graf}",
    }


def ejecutar_prediccion(
    modelo_path: str,
    columnas_x: list[str],
    numericas_x: list[str],
    datos_entrada: dict[str, Any],
    tipo_modelo: str,
) -> dict[str, Any]:
    """Carga el Pipeline serializado con joblib y ejecuta la predicción sobre nuevos datos."""
    ruta = Path(modelo_path)
    if not ruta.is_file():
        raise FileNotFoundError("El archivo de modelo serializado (.pkl) no existe.")

    pipeline: Pipeline = joblib.load(ruta)

    fila: dict[str, Any] = {}
    for col in columnas_x:
        valor_raw = datos_entrada.get(col)
        if valor_raw is None or str(valor_raw).strip() == "":
            raise ValueError(f"Debe ingresar un valor válido para '{col}'.")
        if col in numericas_x:
            try:
                fila[col] = float(valor_raw)
            except ValueError as exc:
                raise ValueError(f"El campo '{col}' debe ser un número válido.") from exc
        else:
            fila[col] = str(valor_raw)

    df_entrada = pd.DataFrame([fila], columns=columnas_x)
    prediccion = pipeline.predict(df_entrada)[0]

    probabilidades: list[dict[str, Any]] = []
    if tipo_modelo == "clasificacion" and hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(df_entrada)[0]
        clases = pipeline.classes_
        pares = sorted(
            zip(clases, probs),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        for clase, prob in pares:
            probabilidades.append(
                {
                    "clase": str(clase),
                    "probabilidad": round(float(prob) * 100, 2),
                }
            )

    valor_pred = (
        f"{float(prediccion):.4f}".rstrip("0").rstrip(".")
        if tipo_modelo == "regresion" and isinstance(prediccion, (int, float, np.number))
        else str(prediccion)
    )

    return {
        "prediccion": valor_pred,
        "probabilidades": probabilidades,
        "entrada": fila,
    }
