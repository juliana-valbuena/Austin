"""
app.py - Tablero analitico (Dash) del Reto Global Classroom - Airbnb Austin.

Le permite a un anfitrion o huesped ingresar las caracteristicas de un anuncio y
consultar: el precio sugerido por noche, y si el anuncio se clasificaria como
recomendado o no, segun 2 modelos distintos (estadistico del Tec y red neuronal
de Uniandes). Incluye ademas las 3 visualizaciones del analisis exploratorio.

Los 3 modelos se cargan pre-entrenados desde archivo (ver modelos.py); este
archivo no reentrena nada.
"""
from dash import Dash, Input, Output, State, dcc, html

from modelos import Modelos
from visualizaciones import construir_figuras

modelos = Modelos()
opciones = modelos.opciones_categoricas()
figuras = construir_figuras()

app = Dash(__name__)
app.title = "Tablero Airbnb Austin"


def campo_numero(id_campo, etiqueta, valor, min_valor=0, paso=1):
    return html.Div([
        html.Label(etiqueta, className="etiqueta-campo"),
        dcc.Input(id=id_campo, type="number", value=valor, min=min_valor, step=paso,
                  className="entrada-numero"),
    ], className="campo")


def campo_casilla(id_campo, etiqueta, valor_inicial=True):
    return html.Div([
        dcc.Checklist(
            id=id_campo,
            options=[{"label": " " + etiqueta, "value": 1}],
            value=[1] if valor_inicial else [],
            className="casilla",
        ),
    ], className="campo campo-casilla")


def campo_lista(id_campo, etiqueta, opciones_lista, valor):
    return html.Div([
        html.Label(etiqueta, className="etiqueta-campo"),
        dcc.Dropdown(id=id_campo, options=[{"label": o, "value": o} for o in opciones_lista],
                     value=valor, clearable=False, className="entrada-lista"),
    ], className="campo")


app.layout = html.Div([
    html.Div([
        html.H1("Tablero Airbnb Austin, TX"),
        html.P(
            "Para un anfitrión que quiere fijar el precio de su anuncio, o un huésped que quiere "
            "saber si un anuncio tiene una buena relación precio-calidad: ingresa las características "
            "y consulta el precio sugerido y la recomendación.",
            className="subtitulo",
        ),
    ], className="encabezado"),

    dcc.Tabs(id="pestanas", value="consulta", children=[
        dcc.Tab(label="Consulta tu anuncio", value="consulta", children=[
            html.Div([
                html.Div([
                    html.H3("Características del inmueble"),
                    campo_numero("price", "Precio propuesto por noche (USD)", 180, 0, 1),
                    campo_numero("accommodates", "Huéspedes", 4, 1, 1),
                    campo_numero("bedrooms", "Habitaciones", 2, 0, 1),
                    campo_numero("beds", "Camas", 2, 0, 1),
                    campo_numero("bathrooms", "Baños", 1.5, 0, 0.5),
                    campo_numero("minimum_nights", "Noches mínimas", 2, 1, 1),

                    html.H3("Ubicación y tipo"),
                    campo_lista("zip", "Código postal (ZIP)", opciones["zip"], "78704"),
                    campo_lista("room_type", "Tipo de habitación", opciones["room_type"], "Entire home/apt"),
                    campo_lista("prop_type", "Tipo de propiedad", opciones["prop_type"], "Entire rental unit"),

                    html.H3("Amenidades"),
                    campo_numero("amenities_count", "Cantidad total de amenidades", 45, 0, 1),
                    html.Div([
                        campo_casilla("has_wifi", "Wifi", True),
                        campo_casilla("has_parking", "Parqueadero", False),
                        campo_casilla("has_ac", "Aire acondicionado", True),
                        campo_casilla("has_kitchen", "Cocina", True),
                        campo_casilla("has_washer", "Lavadora", True),
                        campo_casilla("has_license", "Licencia registrada", False),
                    ], className="fila-casillas"),

                    html.H3("Reseñas y anfitrión"),
                    campo_numero("number_of_reviews", "Número de reseñas", 25, 0, 1),
                    campo_numero("reviews_per_month", "Reseñas por mes", 1.5, 0, 0.1),
                    campo_numero("review_scores_rating", "Calificación general (1 a 5)", 4.8, 1, 0.01),
                    campo_numero("host_tenure_months", "Antigüedad del anfitrión (meses)", 36, 0, 1),
                    campo_numero("calculated_host_listings_count", "Anuncios del mismo anfitrión", 1, 1, 1),
                    html.Div([
                        html.Label("Escenario para el modelo de red neuronal", className="etiqueta-campo"),
                        dcc.RadioItems(
                            id="escenario",
                            options=[
                                {"label": " Anuncio activo (con historial de reseñas)", "value": "completo"},
                                {"label": " Anuncio nuevo (sin reseñas todavía)", "value": "apriori"},
                            ],
                            value="completo", className="radio-escenario",
                        ),
                    ], className="campo"),

                    html.Button("Calcular", id="boton-calcular", n_clicks=0, className="boton-calcular"),
                ], className="columna-formulario"),

                html.Div(id="resultados", className="columna-resultados"),
            ], className="contenedor-consulta"),
        ]),

        dcc.Tab(label="Visualizaciones", value="visualizaciones", children=[
            html.Div([
                html.Div([
                    dcc.Graph(figure=figuras["precio_por_tipo"]),
                    html.P("Entire home/apt es el tipo dominante, con el 84% de los anuncios totales.",
                           className="pie_grafica"),
                ], className="tarjeta-grafica"),
                html.Div([
                    dcc.Graph(figure=figuras["precio_vs_comparables"]),
                    html.P("El grupo más grande de anuncios cuesta entre 50% y 75% de lo que cuestan "
                           "anuncios parecidos; en total, los anuncios se reparten casi igual entre más "
                           "baratos y más caros que lo típico.", className="pie_grafica"),
                ], className="tarjeta-grafica"),
                html.Div([
                    dcc.Graph(figure=figuras["correlacion_precio"]),
                    html.P("El tamaño del inmueble explica el precio; la calidad percibida del servicio "
                           "casi no influye.", className="pie_grafica"),
                ], className="tarjeta-grafica"),
            ], className="contenedor-visualizaciones"),
        ]),
    ]),
], className="pagina")


def _entero(valores_casilla):
    return 1 if valores_casilla else 0


@app.callback(
    Output("resultados", "children"),
    Input("boton-calcular", "n_clicks"),
    State("price", "value"), State("accommodates", "value"), State("bedrooms", "value"),
    State("beds", "value"), State("bathrooms", "value"), State("minimum_nights", "value"),
    State("zip", "value"), State("room_type", "value"), State("prop_type", "value"),
    State("amenities_count", "value"),
    State("has_wifi", "value"), State("has_parking", "value"), State("has_ac", "value"),
    State("has_kitchen", "value"), State("has_washer", "value"), State("has_license", "value"),
    State("number_of_reviews", "value"), State("reviews_per_month", "value"),
    State("review_scores_rating", "value"),
    State("host_tenure_months", "value"), State("calculated_host_listings_count", "value"),
    State("escenario", "value"),
    prevent_initial_call=False,
)
def calcular(n_clicks, price, accommodates, bedrooms, beds, bathrooms, minimum_nights,
             zip_code, room_type, prop_type, amenities_count,
             has_wifi, has_parking, has_ac, has_kitchen, has_washer, has_license,
             number_of_reviews, reviews_per_month, review_scores_rating,
             host_tenure_months, calculated_host_listings_count, escenario):

    entradas = {
        "price": price, "accommodates": accommodates, "bedrooms": bedrooms, "beds": beds,
        "bathrooms": bathrooms, "minimum_nights": minimum_nights,
        "zip": zip_code, "room_type": room_type, "prop_type": prop_type,
        "amenities_count": amenities_count,
        "has_wifi": _entero(has_wifi), "has_parking": _entero(has_parking), "has_ac": _entero(has_ac),
        "has_kitchen": _entero(has_kitchen), "has_washer": _entero(has_washer),
        "has_license": _entero(has_license),
        "number_of_reviews": number_of_reviews, "reviews_per_month": reviews_per_month,
        "has_reviews": 1 if number_of_reviews and number_of_reviews > 0 else 0,
        "review_scores_rating": review_scores_rating,
        "review_scores_location": review_scores_rating,
        "review_scores_cleanliness": review_scores_rating,
        "host_tenure_months": host_tenure_months,
        "calculated_host_listings_count": calculated_host_listings_count,
    }
    resultado = modelos.predecir_todo(entradas, escenario=escenario or "completo")
    precio = resultado["precio_tec"]
    clf_tec = resultado["clasificacion_tec"]
    clf_paula = resultado["clasificacion_paula"]

    def tarjeta_decision(decision):
        return "RECOMENDADO" if decision == "RECOMENDADO" else "NO RECOMENDADO"

    return [
        html.Div([
            html.H3("Precio sugerido (modelo de regresión, Tec)"),
            html.P(f"${precio['precio_estimado']:,.0f} USD / noche", className="numero-grande"),
            html.P(f"Rango típico: ${precio['rango_tipico'][0]:,.0f} – ${precio['rango_tipico'][1]:,.0f} USD "
                   f"(error promedio del modelo, MAPE {precio['mape_modelo_pct']}%)", className="texto-apoyo"),
        ], className="tarjeta-resultado"),

        html.Div([
            html.H3("Clasificación estadística (Tec)"),
            html.P(tarjeta_decision(clf_tec["decision"]),
                   className=f"etiqueta-decision {'si' if clf_tec['decision']=='RECOMENDADO' else 'no'}"),
            html.P(f"Probabilidad: {clf_tec['probabilidad_recomendado']*100:.1f}% "
                   f"(umbral {clf_tec['umbral']})", className="texto-apoyo"),
        ], className="tarjeta-resultado"),

        html.Div([
            html.H3("Clasificación con red neuronal (Andes)"),
            html.P(tarjeta_decision(clf_paula["decision"]),
                   className=f"etiqueta-decision {'si' if clf_paula['decision']=='RECOMENDADO' else 'no'}"),
            html.P(f"Probabilidad: {clf_paula['probabilidad_recomendado']*100:.1f}% "
                   f"(umbral {clf_paula['umbral']})", className="texto-apoyo"),
            html.P(f"Razones — precio competitivo: {clf_paula['razones']['precio_competitivo']*100:.0f}% · "
                   f"calidad del servicio: {clf_paula['razones']['calidad_del_servicio']*100:.0f}%",
                   className="texto-apoyo"),
            (html.P(f"Precio vs. comparables: {clf_paula['precio_vs_comparables']['razon']:.2f}× "
                    f"(mediana de comparables ${clf_paula['precio_vs_comparables']['mediana_comparables']:,.0f}, "
                    f"{clf_paula['precio_vs_comparables']['n_anuncios_comparables']} anuncios)",
                    className="texto-apoyo")
             if clf_paula.get("precio_vs_comparables") else None),
        ], className="tarjeta-resultado"),
    ]


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
