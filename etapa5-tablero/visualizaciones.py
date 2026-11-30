"""
visualizaciones.py - las 3 visualizaciones relevantes que pide la Etapa 5, calculadas
sobre el conjunto limpio de la Etapa 2 (datos/listings_clean.csv) y mostradas con
Plotly dentro del tablero. Mismo criterio de diseno usado en la presentacion: barras
horizontales con etiquetas directas, sin lineas de grilla y con una sola categoria
resaltada en color para guiar la atencion.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go

RUTA_DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "listings_clean.csv")

COLOR_RESALTADO = "#C0392B"
COLOR_BASE = "#F5A623"
COLOR_GRIS = "#B0B0B0"
FONDO = "rgba(0,0,0,0)"


def _reconstruir_categorica(df: pd.DataFrame, prefijo: str) -> pd.Series:
    cols = [c for c in df.columns if c.startswith(prefijo + "_")]
    return df[cols].idxmax(axis=1).str.replace(prefijo + "_", "", regex=False)


def _cargar_datos() -> pd.DataFrame:
    df = pd.read_csv(RUTA_DATOS)
    categoricas = pd.DataFrame({
        "room_type": _reconstruir_categorica(df, "room_type"),
        "neighbourhood_cleansed": _reconstruir_categorica(df, "neighbourhood_cleansed"),
    })
    return pd.concat([df, categoricas], axis=1).copy()


def _estilo_base(fig: go.Figure, titulo: str) -> go.Figure:
    fig.update_layout(
        title=titulo,
        plot_bgcolor=FONDO,
        paper_bgcolor=FONDO,
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
        font=dict(size=13),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def grafica_precio_por_tipo(df: pd.DataFrame) -> go.Figure:
    medianas = df.groupby("room_type")["price"].median().sort_values(ascending=True)
    colores = [COLOR_RESALTADO if tipo == "Entire home/apt" else COLOR_BASE for tipo in medianas.index]
    fig = go.Figure(go.Bar(
        x=medianas.values, y=medianas.index, orientation="h",
        marker_color=colores, text=[f"${v:,.0f}" for v in medianas.values],
        textposition="inside", insidetextanchor="end",
    ))
    return _estilo_base(fig, "Precio mediano por tipo de habitación (USD/noche)")


def grafica_precio_vs_comparables(df: pd.DataFrame) -> go.Figure:
    cat = pd.DataFrame({
        "neighbourhood_cleansed": df["neighbourhood_cleansed"],
        "room_type": df["room_type"],
        "accommodates": df["accommodates"],
        "price": df["price"],
    })
    mediana_grupo = cat.groupby(["neighbourhood_cleansed", "room_type", "accommodates"])["price"].transform("median")
    razon = (cat["price"] / mediana_grupo).replace([np.inf, -np.inf], np.nan).dropna()

    bordes = [0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, razon.max()]
    etiquetas = ["0.00–0.50", "0.50–0.75", "0.75–0.90", "0.90–1.00", "1.00–1.10",
                 "1.10–1.25", "1.25–1.50", "1.50–2.00", "2.00–3.00", ">3.00"]
    conteos, _ = np.histogram(razon, bins=bordes)
    indice_max = int(np.argmax(conteos))
    colores = [COLOR_RESALTADO if i == indice_max else COLOR_BASE for i in range(len(conteos))]

    fig = go.Figure(go.Bar(
        x=etiquetas, y=conteos, marker_color=colores,
        text=[f"{c:,}" for c in conteos], textposition="outside",
    ))
    fig.update_xaxes(title="Precio del anuncio ÷ precio de anuncios similares (mismo vecindario, tipo y capacidad)")
    return _estilo_base(fig, "Relación precio vs. anuncios comparables")


def grafica_correlacion_precio(df: pd.DataFrame) -> go.Figure:
    variables = {
        "bathrooms": "Baños", "bedrooms": "Habitaciones", "accommodates": "Capacidad",
        "beds": "Camas", "amenities_count": "Cant. amenidades", "review_scores_rating": "Calificación reseñas",
    }
    grupo_tamano = {"bathrooms", "bedrooms", "accommodates", "beds"}
    correlaciones = df[list(variables.keys())].corrwith(df["price"]).sort_values()
    nombres = [variables[c] for c in correlaciones.index]
    colores = [COLOR_RESALTADO if c in grupo_tamano else COLOR_GRIS for c in correlaciones.index]

    fig = go.Figure(go.Bar(
        x=correlaciones.values, y=nombres, orientation="h",
        marker_color=colores, text=[f"{v:.2f}" for v in correlaciones.values],
        textposition="outside",
    ))
    fig.update_xaxes(title="Correlación con el precio por noche")
    return _estilo_base(fig, "Qué tan relacionado está cada variable con el precio")


def construir_figuras() -> dict:
    df = _cargar_datos()
    return {
        "precio_por_tipo": grafica_precio_por_tipo(df),
        "precio_vs_comparables": grafica_precio_vs_comparables(df),
        "correlacion_precio": grafica_correlacion_precio(df),
    }
