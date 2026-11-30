"""
modelos.py - carga los 3 modelos predictivos pre-entrenados (Etapa 4a y 4b) y ofrece
funciones simples de inferencia para el tablero.

Precio (regresion, Tec, Modelo C) y clasificacion estadistica (Tec) se cargan con
PredictorTec. Clasificacion con red neuronal (Andes) se carga con el modulo de
Paula (modelos_guardados/paula/predictor.py), sin modificarlo.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_TEC = os.path.join(RUTA_BASE, "modelos_guardados", "tec")
RUTA_PAULA = os.path.join(RUTA_BASE, "modelos_guardados", "paula")


class PredictorTec:
    """Modelos del Tec (regresion lineal sobre log(price) y regresion logistica),
    reproducidos a partir de su cuaderno de la Etapa 4a y cargados aqui ya serializados."""

    # campos de conveniencia que se traducen a las columnas one-hot de la Etapa 2.
    CATEGORICAS = {"zip": "neighbourhood_cleansed", "room_type": "room_type", "prop_type": "property_type_grouped"}

    def __init__(self, carpeta: str = RUTA_TEC):
        with open(os.path.join(carpeta, "metadata_modelos_tec.json"), encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.modelo_precio = joblib.load(os.path.join(carpeta, "modelo_precio_tec.joblib"))
        self.modelo_clasificacion = joblib.load(os.path.join(carpeta, "modelo_clasificacion_tec.joblib"))

    def opciones_categoricas(self) -> dict:
        variables = self.metadata["modelo_precio"]["variables"]
        salida = {}
        for campo, prefijo in self.CATEGORICAS.items():
            opciones = sorted(c[len(prefijo) + 1:] for c in variables if c.startswith(prefijo + "_"))
            if opciones:
                salida[campo] = opciones
        return salida

    def _fila(self, entradas: dict, variables: list[str]) -> pd.DataFrame:
        defaults = self.metadata["valores_por_defecto"]
        fila = pd.DataFrame([{v: defaults.get(v, 0.0) for v in variables}])
        for campo, prefijo in self.CATEGORICAS.items():
            if campo not in entradas:
                continue
            columnas = [c for c in variables if c.startswith(prefijo + "_")]
            if not columnas:
                continue
            fila[columnas] = 0
            objetivo = f"{prefijo}_{entradas[campo]}"
            if objetivo in columnas:
                fila[objetivo] = 1
        for k, v in entradas.items():
            if k in fila.columns:
                fila[k] = v
        return fila

    def predecir_precio(self, entradas: dict) -> dict:
        info = self.metadata["modelo_precio"]
        fila = self._fila(entradas, info["variables"])
        log_pred = self.modelo_precio.predict(fila[info["variables"]].astype(float))[0]
        precio = float(np.exp(log_pred))
        mae = info["metricas_prueba"]["mae_usd"]
        return {
            "precio_estimado": round(precio, 2),
            "rango_tipico": [round(max(precio - mae, 0), 2), round(precio + mae, 2)],
            "mape_modelo_pct": info["metricas_prueba"]["mape_pct"],
        }

    def predecir_clasificacion(self, entradas: dict) -> dict:
        info = self.metadata["modelo_clasificacion"]
        fila = self._fila(entradas, info["variables"])
        proba = float(self.modelo_clasificacion.predict_proba(fila[info["variables"]].astype(float))[:, 1][0])
        umbral = info["umbral"]
        return {
            "probabilidad_recomendado": round(proba, 4),
            "umbral": umbral,
            "decision": "RECOMENDADO" if proba >= umbral else "NO RECOMENDADO",
            "definicion_etiqueta": info["definicion_etiqueta"],
        }


def _cargar_predictor_paula():
    """Importa el modulo de Paula (modelos_guardados/paula/predictor.py) sin copiarlo
    fuera de su carpeta, para no alterar su entrega."""
    if RUTA_PAULA not in sys.path:
        sys.path.insert(0, RUTA_PAULA)
    from predictor import PredictorRecomendados  # noqa: E402
    return PredictorRecomendados(carpeta=RUTA_PAULA)


class Modelos:
    """Punto unico de acceso a los 3 modelos predictivos del tablero."""

    def __init__(self):
        self.tec = PredictorTec()
        self.paula = _cargar_predictor_paula()

    def campos_tablero(self) -> list[str]:
        return self.paula.campos_tablero

    def opciones_categoricas(self) -> dict:
        return self.paula.opciones_categoricas()

    def predecir_todo(self, entradas: dict, escenario: str = "completo") -> dict:
        """Corre los 3 modelos sobre las mismas entradas del formulario."""
        return {
            "precio_tec": self.tec.predecir_precio(entradas),
            "clasificacion_tec": self.tec.predecir_clasificacion(entradas),
            "clasificacion_paula": self.paula.predecir(entradas, escenario=escenario),
        }
