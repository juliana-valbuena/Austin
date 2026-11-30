"""
predictor.py — carga de los modelos serializados de la Etapa 4b y funcion de inferencia.

Pensado para que el tablero en Dash (Etapa 5) y el contenedor de despliegue (Etapa 6) importen
los modelos pre-entrenados desde archivos, sin reentrenar nada.

Archivos que debe acompañar a este modulo (salida del notebook de la Etapa 4b):
    modelo_recomendados_completo.keras   modelo_recomendados_apriori.keras
    preprocesador_completo.joblib        preprocesador_apriori.joblib
    metadata_modelos.json                tabla_comparables.csv

Uso en el tablero:

    from predictor import PredictorRecomendados

    predictor = PredictorRecomendados(carpeta="modelos")

    resultado = predictor.predecir({
        "price": 180, "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1,
        "minimum_nights": 2, "amenities_count": 45, "has_wifi": 1, "has_parking": 0,
        "number_of_reviews": 25, "reviews_per_month": 1.5,
    }, escenario="completo")

    resultado["decision"]                  -> "RECOMENDADO" / "NO RECOMENDADO"
    resultado["probabilidad_recomendado"]  -> 0.0 a 1.0
    resultado["razones"]                   -> {"precio_competitivo": .., "calidad_del_servicio": ..}
    resultado["precio_vs_comparables"]     -> precio / mediana de anuncios comparables

Los modelos son redes multitarea con tres salidas: [precio, calidad, recomendado]. La ultima es el
veredicto y las dos primeras lo explican, que es lo que el tablero debe mostrar al usuario.
"""

from __future__ import annotations

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from tensorflow import keras  # noqa: E402

LAT_CENTRO, LON_CENTRO = 30.2672, -97.7431   # centro de Austin, TX


def ingenieria_caracteristicas(d: pd.DataFrame) -> pd.DataFrame:
    """Reproduce exactamente las variables derivadas del notebook de la Etapa 4b."""
    f = pd.DataFrame(index=d.index)
    f["log_price"] = np.log1p(d["price"])
    f["price_per_person"] = d["price"] / d["accommodates"].clip(lower=1)
    f["price_per_bedroom"] = d["price"] / d["bedrooms"].clip(lower=1)
    f["dist_centro_km"] = np.sqrt(
        ((d["latitude"] - LAT_CENTRO) * 111.32) ** 2
        + ((d["longitude"] - LON_CENTRO) * 111.32 * np.cos(np.radians(LAT_CENTRO))) ** 2
    )
    f["beds_per_bedroom"] = d["beds"] / d["bedrooms"].clip(lower=1)
    f["bath_per_person"] = d["bathrooms"] / d["accommodates"].clip(lower=1)
    f["personas_por_cama"] = d["accommodates"] / d["beds"].clip(lower=1)
    f["amenidades_por_persona"] = d["amenities_count"] / d["accommodates"].clip(lower=1)
    f["amenidades_clave"] = d[["has_wifi", "has_parking", "has_ac", "has_kitchen", "has_washer"]].sum(axis=1)
    f["log_min_nights"] = np.log1p(d["minimum_nights"])
    f["log_max_nights"] = np.log1p(d["maximum_nights"])
    f["log_resenas"] = np.log1p(d["number_of_reviews"])
    f["log_resenas_mes"] = np.log1p(d["reviews_per_month"])
    f["tasa_ocupacion"] = d["estimated_occupancy_l365d"] / 365
    f["ratio_disponibilidad"] = d["availability_365"] / 365
    f["host_multi_anuncio"] = (d["calculated_host_listings_count"] > 1).astype(int)
    f["log_host_anuncios"] = np.log1p(d["calculated_host_listings_count"])
    return f.replace([np.inf, -np.inf], np.nan).fillna(0.0)


class PredictorRecomendados:
    """Clasificador de anuncios recomendados / no recomendados (red neuronal, Etapa 4b)."""

    def __init__(self, carpeta: str = "."):
        self.carpeta = carpeta
        with open(os.path.join(carpeta, "metadata_modelos.json"), encoding="utf-8") as fh:
            self.metadata = json.load(fh)
        self.modelos, self.preprocesadores = {}, {}
        for escenario in ("completo", "apriori"):
            info = self.metadata[f"modelo_{escenario}"]
            self.modelos[escenario] = keras.models.load_model(os.path.join(carpeta, info["archivo"]))
            self.preprocesadores[escenario] = joblib.load(os.path.join(carpeta, info["preprocesador"]))
        ruta_comp = os.path.join(carpeta, "tabla_comparables.csv")
        self.comparables = pd.read_csv(ruta_comp) if os.path.exists(ruta_comp) else None

    # ------------------------------------------------------------------ utilidades
    @property
    def campos_tablero(self) -> list[str]:
        """Campos que conviene pedirle al usuario en el formulario del tablero."""
        return self.metadata["campos_sugeridos_tablero"]

    # Campos de conveniencia que el formulario del tablero usa como texto y que aqui se
    # traducen a las columnas one-hot de la Etapa 2.
    CATEGORICAS = {"zip": "neighbourhood_cleansed", "room_type": "room_type",
                   "prop_type": "property_type_grouped", "host_state": "host_state"}

    def _fila_completa(self, entradas: dict) -> pd.DataFrame:
        """Arma una fila con todas las variables: lo que no venga se llena con la mediana de entrenamiento."""
        defaults = self.metadata["valores_por_defecto"]
        fila = pd.DataFrame([dict(defaults)])
        desconocidos = []
        for campo, prefijo in self.CATEGORICAS.items():
            if campo not in entradas:
                continue
            columnas = [c for c in fila.columns if c.startswith(prefijo + "_")]
            objetivo = f"{prefijo}_{entradas[campo]}"
            if objetivo in columnas:
                fila[columnas] = 0
                fila[objetivo] = 1
            else:
                desconocidos.append(f"{campo}={entradas[campo]} (sin columna {objetivo})")
        desconocidos += [k for k in entradas if k not in fila.columns and k not in self.CATEGORICAS]
        for k, v in entradas.items():
            if k in fila.columns:
                fila[k] = v
        derivadas = ingenieria_caracteristicas(fila)
        for c in derivadas.columns:
            if c in fila.columns:
                fila[c] = derivadas[c].values
        return fila, desconocidos

    def opciones_categoricas(self) -> dict:
        """Valores validos de los campos categoricos, para llenar los desplegables del tablero."""
        variables = self.metadata["modelo_completo"]["variables"]
        salida = {}
        for campo, prefijo in self.CATEGORICAS.items():
            salida[campo] = sorted(c[len(prefijo) + 1:] for c in variables if c.startswith(prefijo + "_"))
        return salida

    def precio_vs_comparables(self, entradas: dict):
        """Precio propuesto / mediana de anuncios comparables (vecindario x tipo x capacidad)."""
        if self.comparables is None:
            return None
        zipc, room, acc = entradas.get("zip"), entradas.get("room_type"), entradas.get("accommodates")
        t = self.comparables
        for llaves, filtro in (
            (["zip", "room_type", "accommodates"], (t["zip"].astype(str) == str(zipc)) &
                                                   (t["room_type"] == room) & (t["accommodates"] == acc)),
            (["zip", "room_type"], (t["zip"].astype(str) == str(zipc)) & (t["room_type"] == room)),
            (["room_type", "accommodates"], (t["room_type"] == room) & (t["accommodates"] == acc)),
        ):
            sel = t[filtro]
            if len(sel) and sel["n_anuncios"].sum() >= 5:
                mediana = float(np.average(sel["mediana_precio"], weights=sel["n_anuncios"]))
                return {"mediana_comparables": round(mediana, 2),
                        "razon": round(entradas["price"] / mediana, 3),
                        "nivel_comparacion": "+".join(llaves),
                        "n_anuncios_comparables": int(sel["n_anuncios"].sum())}
        return None

    # ------------------------------------------------------------------ inferencia
    def predecir(self, entradas: dict, escenario: str = "completo") -> dict:
        if escenario not in self.modelos:
            raise ValueError(f"escenario debe ser 'completo' o 'apriori', no {escenario!r}")
        info = self.metadata[f"modelo_{escenario}"]
        fila, desconocidos = self._fila_completa(entradas)
        X = fila[info["variables"]].astype(float)
        salidas = self.modelos[escenario].predict(
            self.preprocesadores[escenario].transform(X), verbose=0)
        # La red es multitarea: devuelve [precio, calidad, recomendado].
        p_precio, p_calidad, prob = [float(np.asarray(s).ravel()[0]) for s in salidas]
        salida = {
            "escenario": escenario,
            "probabilidad_recomendado": round(prob, 4),
            "umbral": info["umbral"],
            "decision": "RECOMENDADO" if prob >= info["umbral"] else "NO RECOMENDADO",
            "razones": {"precio_competitivo": round(p_precio, 4),
                        "calidad_del_servicio": round(p_calidad, 4)},
            "campos_ignorados": desconocidos,
        }
        comp = self.precio_vs_comparables(entradas)
        if comp:
            salida["precio_vs_comparables"] = comp
        return salida

    def predecir_lote(self, filas: pd.DataFrame, escenario: str = "completo") -> pd.DataFrame:
        """Clasifica muchos anuncios a la vez (para las visualizaciones del tablero)."""
        info = self.metadata[f"modelo_{escenario}"]
        faltantes = [c for c in info["variables"] if c not in filas.columns]
        base = filas.copy()
        for c in faltantes:
            base[c] = self.metadata["valores_por_defecto"][c]
        X = base[info["variables"]].astype(float)
        salidas = self.modelos[escenario].predict(
            self.preprocesadores[escenario].transform(X), verbose=0)
        p_precio, p_calidad, prob = [np.asarray(s).ravel() for s in salidas]
        return pd.DataFrame({"probabilidad_recomendado": prob,
                             "recomendado": (prob >= info["umbral"]).astype(int),
                             "prob_precio_competitivo": p_precio,
                             "prob_calidad_servicio": p_calidad}, index=filas.index)


if __name__ == "__main__":
    predictor = PredictorRecomendados(".")
    ejemplo = {"price": 180, "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1,
               "minimum_nights": 2, "amenities_count": 45, "has_wifi": 1, "has_parking": 0,
               "has_ac": 1, "has_kitchen": 1, "has_washer": 1, "number_of_reviews": 25,
               "reviews_per_month": 1.5, "calculated_host_listings_count": 1,
               "host_tenure_months": 24, "zip": "78704", "room_type": "Entire home/apt"}
    for escenario in ("completo", "apriori"):
        print(escenario, "->", json.dumps(predictor.predecir(ejemplo, escenario), indent=2, ensure_ascii=False))
