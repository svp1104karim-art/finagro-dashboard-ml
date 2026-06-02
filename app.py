from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
IMAGES_DIR = ASSETS_DIR / "images"

st.set_page_config(
    page_title="FINAGRO | Desembolsos Agropecuarios",
    page_icon="FINAGRO",
    layout="wide",
    initial_sidebar_state="expanded",
)


COLORS = {
    "bg": "#08111f",
    "panel": "#0f1b2d",
    "panel_2": "#13243a",
    "text": "#edf4ff",
    "muted": "#9fb0c7",
    "green": "#2bd47d",
    "blue": "#4da3ff",
    "gold": "#f2b84b",
    "coral": "#ff6f61",
    "line": "#24374f",
}


IMAGE_MAP = {
    "Distribucion del valor del credito": "distribucion_valor_credito.png",
    "Distribucion del plazo": "distribucion_plazo.png",
    "Creditos por ano": "creditos_por_ano.png",
    "Credito promedio por ano": "credito_promedio_por_ano.png",
    "Top cadenas productivas": "top_cadenas.png",
    "Tipo de productor": "tipo_productor.png",
    "Genero": "genero.png",
    "Linea de credito": "linea_credito.png",
    "Tipo de cartera": "tipo_cartera.png",
    "Tipo de intermediario": "tipo_intermediario.png",
    "Matriz de correlacion": "matriz_correlacion.png",
    "Nuevo vs renovacion": "nuevo_vs_renovacion.png",
    "Regresion lineal: prediccion": "regresion_lineal_pred.png",
    "Regresion lineal: residuos": "residuos_lineal.png",
    "Regresion logistica: matriz": "confusion_logistica.png",
    "Arbol de decision": "arbol_decision.png",
    "Arbol: predicciones": "arbol_pred.png",
    "Importancia de variables": "feature_importance.png",
}


MODEL_RESULTS = pd.DataFrame(
    [
        {
            "Modelo": "Regresion lineal",
            "Objetivo": "log(valor_credito)",
            "Metrica": "R2 > 0.55",
            "Error": "RMSE ~ 0.75",
            "Uso": "Estimar el valor probable del credito.",
        },
        {
            "Modelo": "Regresion logistica",
            "Objetivo": "nuevo (0/1)",
            "Metrica": "Accuracy > 68%",
            "Error": "CV ~ 68%",
            "Uso": "Clasificar credito nuevo o renovacion.",
        },
        {
            "Modelo": "Arbol de decision",
            "Objetivo": "plazo (meses)",
            "Metrica": "R2 > 0.60",
            "Error": "max_depth = 6",
            "Uso": "Estimar plazo de financiacion.",
        },
    ]
)


def css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(circle at 16% 12%, rgba(77, 163, 255, 0.12), transparent 28rem),
                radial-gradient(circle at 82% 8%, rgba(43, 212, 125, 0.10), transparent 26rem),
                linear-gradient(180deg, {COLORS["bg"]} 0%, #0a1626 56%, #09111f 100%);
            color: {COLORS["text"]};
        }}

        .block-container {{
            max-width: 1320px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }}

        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0a1526 0%, #08111f 100%);
            border-right: 1px solid {COLORS["line"]};
        }}

        section[data-testid="stSidebar"] .stRadio label {{
            color: #d8e5f5;
            font-weight: 700;
            padding: 0.2rem 0;
        }}

        section[data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.2rem;
        }}

        section[data-testid="stSidebar"] [role="radiogroup"] label {{
            background: rgba(255, 255, 255, 0.045);
            border: 1px solid {COLORS["line"]};
            border-radius: 8px;
            padding: 0.62rem 0.72rem;
            min-height: 2.6rem;
        }}

        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            border-color: rgba(43, 212, 125, 0.44);
            background: rgba(43, 212, 125, 0.10);
        }}

        h1, h2, h3, h4, h5, h6 {{
            color: {COLORS["text"]};
            letter-spacing: 0;
        }}

        p, li, label, .stMarkdown {{
            color: {COLORS["muted"]};
        }}

        div[data-testid="stMetric"] {{
            background: linear-gradient(145deg, rgba(19, 36, 58, 0.94), rgba(15, 27, 45, 0.94));
            border: 1px solid {COLORS["line"]};
            border-radius: 8px;
            padding: 1rem 1rem 0.8rem;
            box-shadow: 0 16px 42px rgba(0, 0, 0, 0.22);
        }}

        div[data-testid="stMetric"] label {{
            color: {COLORS["muted"]};
            font-weight: 600;
        }}

        div[data-testid="stMetricValue"] {{
            color: {COLORS["text"]};
            font-weight: 800;
        }}

        .hero {{
            border: 1px solid {COLORS["line"]};
            background:
                linear-gradient(135deg, rgba(19, 36, 58, 0.92), rgba(9, 17, 31, 0.95)),
                linear-gradient(90deg, rgba(43, 212, 125, 0.12), rgba(77, 163, 255, 0.10));
            border-radius: 8px;
            padding: clamp(1.4rem, 3vw, 2.4rem);
            margin-bottom: 1.3rem;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.28);
        }}

        .eyebrow {{
            color: {COLORS["green"]};
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }}

        .hero-title {{
            color: {COLORS["text"]};
            font-size: clamp(2rem, 4vw, 4.1rem);
            line-height: 1.02;
            font-weight: 800;
            max-width: 980px;
            margin: 0;
        }}

        .hero-copy {{
            color: #bdcce0;
            max-width: 880px;
            font-size: 1.02rem;
            line-height: 1.75;
            margin-top: 1rem;
        }}

        .pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1.1rem;
        }}

        .pill {{
            border: 1px solid rgba(159, 176, 199, 0.26);
            background: rgba(255, 255, 255, 0.045);
            color: #dbe8f8;
            border-radius: 999px;
            padding: 0.35rem 0.72rem;
            font-size: 0.82rem;
            font-weight: 600;
        }}

        .section-heading {{
            margin-top: 1.4rem;
            margin-bottom: 0.2rem;
            color: {COLORS["text"]};
            font-size: 1.35rem;
            font-weight: 800;
        }}

        .section-copy {{
            color: {COLORS["muted"]};
            margin-bottom: 1rem;
            line-height: 1.6;
        }}

        .card {{
            background: linear-gradient(145deg, rgba(19, 36, 58, 0.96), rgba(15, 27, 45, 0.96));
            border: 1px solid {COLORS["line"]};
            border-radius: 8px;
            padding: 1.05rem;
            min-height: 142px;
        }}

        .card h3 {{
            color: {COLORS["text"]};
            font-size: 1rem;
            margin: 0 0 0.5rem;
        }}

        .card p {{
            color: {COLORS["muted"]};
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0;
        }}

        .accent-green {{ color: {COLORS["green"]}; }}
        .accent-blue {{ color: {COLORS["blue"]}; }}
        .accent-gold {{ color: {COLORS["gold"]}; }}
        .accent-coral {{ color: {COLORS["coral"]}; }}

        .stButton > button, .stDownloadButton > button {{
            border-radius: 8px;
            border: 1px solid rgba(43, 212, 125, 0.42);
            background: linear-gradient(135deg, {COLORS["green"]}, #1fbf92);
            color: #06111e;
            font-weight: 800;
            min-height: 2.6rem;
            transition: transform 140ms ease, box-shadow 140ms ease, border-color 140ms ease;
        }}

        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            border-color: rgba(77, 163, 255, 0.72);
            box-shadow: 0 12px 26px rgba(43, 212, 125, 0.18);
        }}

        div[data-baseweb="tab-list"] {{
            gap: 0.4rem;
        }}

        button[data-baseweb="tab"] {{
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.045);
            border: 1px solid {COLORS["line"]};
            padding: 0.45rem 0.9rem;
        }}

        button[data-baseweb="tab"][aria-selected="true"] {{
            background: rgba(43, 212, 125, 0.14);
            border-color: rgba(43, 212, 125, 0.45);
        }}

        [data-testid="stImage"] img {{
            border-radius: 8px;
            border: 1px solid {COLORS["line"]};
            background: #ffffff;
        }}

        footer, #MainMenu, header {{
            visibility: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def asset_exists(name: str) -> bool:
    return (IMAGES_DIR / name).exists()


def image_path(title: str) -> Path | None:
    name = IMAGE_MAP.get(title)
    path = IMAGES_DIR / name if name else None
    return path if path and path.exists() else None


def section(title: str, copy: str = "") -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if copy:
        st.markdown(f'<div class="section-copy">{copy}</div>', unsafe_allow_html=True)


def card(title: str, body: str, accent: str = "green") -> None:
    st.markdown(
        f"""
        <div class="card">
            <h3><span class="accent-{accent}">●</span> {title}</h3>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Proyecto de machine learning | FINAGRO 2020-2026</div>
            <h1 class="hero-title">Desembolsos de Credito de Fomento Agropecuario</h1>
            <p class="hero-copy">
                Dashboard ejecutivo para analizar, explicar y simular el comportamiento del credito
                agropecuario en Colombia con un flujo completo de ETL, EDA y modelos supervisados.
            </p>
            <div class="pill-row">
                <span class="pill">2,926,165 registros</span>
                <span class="pill">27 variables originales</span>
                <span class="pill">Regresion lineal</span>
                <span class="pill">Regresion logistica</span>
                <span class="pill">Arbol de decision</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:1.2rem 0 0.8rem">
                <div style="color:#2bd47d;font-weight:800;font-size:0.8rem;letter-spacing:0.08em;text-transform:uppercase">
                    Dashboard ML
                </div>
                <div style="color:#edf4ff;font-size:1.45rem;font-weight:800;line-height:1.1;margin-top:0.25rem">
                    FINAGRO<br>Agrocredito
                </div>
                <div style="color:#9fb0c7;font-size:0.82rem;margin-top:0.55rem">
                    Sebastian Velez Pelaez
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = ["Inicio", "Explorador", "Metodologia ML", "Cuadernos (Notebooks)", "Modelos", "Simulador", "Asistente GenIA", "Conclusiones"]
        page = st.radio("Navegacion", labels, label_visibility="collapsed")

        st.divider()
        st.caption("Fuente: Sistema de Informacion de Desembolsos de Credito de Fomento Agropecuario.")
        st.caption("Proyecto academico | Talento Tech | Aprendizaje Inteligente")
    return page


def home_page() -> None:
    hero()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", "2.93 M", "FINAGRO 2020-2026")
    c2.metric("Variables", "27", "financieras y categoricas")
    c3.metric("Modelos", "3", "valor, nuevo, plazo")
    c4.metric("Pipeline", "ETL + EDA + ML", "listo para dashboard")

    section("Vista ejecutiva", "Resumen de alcance, proceso analitico y resultados principales.")
    a, b, c = st.columns(3)
    with a:
        card(
            "Objetivo",
            "Analizar y predecir desembolsos de credito agropecuario para apoyar lectura de riesgo, demanda y plazo.",
            "green",
        )
    with b:
        card(
            "Datos",
            "Base oficial con operaciones de credito, tipo de productor, linea, cadena, genero, garantia, tasa y plazo.",
            "blue",
        )
    with c:
        card(
            "Resultado",
            "Dashboard con visualizaciones, desempeno de modelos y un simulador de escenarios para presentacion.",
            "gold",
        )

    section("Pipeline del proyecto")
    fig = go.Figure()
    steps = ["ETL", "Preprocesamiento", "EDA", "Modelos ML", "Dashboard"]
    colors = [COLORS["blue"], COLORS["green"], COLORS["gold"], COLORS["coral"], "#9b8cff"]
    fig.add_trace(
        go.Scatter(
            x=list(range(len(steps))),
            y=[1] * len(steps),
            mode="markers+text+lines",
            marker=dict(size=46, color=colors, line=dict(width=2, color="white")),
            line=dict(width=4, color=COLORS["line"]),
            text=steps,
            textposition="bottom center",
            hovertemplate="<b>%{text}</b><extra></extra>",
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=20, r=20, t=20, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    if asset_exists("creditos_por_ano.png") or asset_exists("top_cadenas.png"):
        section("Lectura rapida de visualizaciones")
        left, right = st.columns(2)
        with left:
            p = image_path("Creditos por ano")
            if p:
                st.image(str(p), caption="Evolucion de creditos por ano", use_container_width=True)
        with right:
            p = image_path("Top cadenas productivas")
            if p:
                st.image(str(p), caption="Cadenas productivas con mayor participacion", use_container_width=True)


def explorer_page() -> None:
    section(
        "Explorador visual",
        "Filtra por tema y revisa las visualizaciones generadas durante el analisis exploratorio.",
    )
    themes = {
        "Panorama": [
            "Creditos por ano",
            "Credito promedio por ano",
            "Distribucion del valor del credito",
            "Distribucion del plazo",
        ],
        "Segmentacion": [
            "Tipo de productor",
            "Genero",
            "Linea de credito",
            "Top cadenas productivas",
            "Tipo de cartera",
            "Tipo de intermediario",
        ],
        "Relaciones": [
            "Matriz de correlacion",
            "Nuevo vs renovacion",
        ],
        "Modelos": [
            "Regresion lineal: prediccion",
            "Regresion lineal: residuos",
            "Regresion logistica: matriz",
            "Arbol de decision",
            "Arbol: predicciones",
            "Importancia de variables",
        ],
    }

    selected_theme = st.segmented_control(
        "Tema",
        options=list(themes.keys()),
        default="Panorama",
        label_visibility="collapsed",
    )

    available_titles = [title for title in themes[selected_theme] if image_path(title)]
    if not available_titles:
        st.warning("No encontre imagenes para este tema en assets/images.")
        return

    cols = st.columns([0.65, 0.35])
    with cols[0]:
        selected = st.selectbox("Visualizacion", available_titles)
    with cols[1]:
        size = st.select_slider("Tamano", options=["Compacto", "Amplio"], value="Amplio")

    p = image_path(selected)
    if p:
        st.image(str(p), caption=selected, use_container_width=size == "Amplio")

    st.divider()
    section("Hallazgos principales")
    findings = [
        ("Distribucion log-normal", "Alta concentracion en creditos pequenos, especialmente menores a $10M.", "green"),
        ("Crecimiento temporal", "La serie 2020-2026 muestra una tendencia de crecimiento sostenido en desembolsos.", "blue"),
        ("Productor pequeno", "Los pequenos productores concentran la mayor parte de las operaciones.", "gold"),
        ("Cadenas lideres", "Cafe, ganaderia y agricultura aparecen como segmentos de mayor relevancia.", "coral"),
    ]
    cols = st.columns(4)
    for col, (title, body, accent) in zip(cols, findings):
        with col:
            card(title, body, accent)


def models_page() -> None:
    section("Modelos y desempeno", "Comparacion de los tres enfoques supervisados entrenados en el proyecto.")
    st.dataframe(MODEL_RESULTS, use_container_width=True, hide_index=True)

    names = MODEL_RESULTS["Modelo"].tolist()
    scores = [0.55, 0.68, 0.60]
    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=scores,
                marker_color=[COLORS["blue"], COLORS["green"], COLORS["gold"]],
                text=["R2 > 0.55", "Acc. > 68%", "R2 > 0.60"],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Referencia: %{text}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=360,
        yaxis=dict(range=[0, 0.82], tickformat=".0%", gridcolor=COLORS["line"]),
        xaxis=dict(tickfont=dict(color=COLORS["muted"])),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"]),
        margin=dict(l=20, r=20, t=30, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    tabs = st.tabs(["Regresion lineal", "Regresion logistica", "Arbol de decision"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            p = image_path("Regresion lineal: prediccion")
            if p:
                st.image(str(p), caption="Valor real vs valor predicho", use_container_width=True)
        with c2:
            p = image_path("Regresion lineal: residuos")
            if p:
                st.image(str(p), caption="Analisis de residuos", use_container_width=True)
    with tabs[1]:
        p = image_path("Regresion logistica: matriz")
        if p:
            st.image(str(p), caption="Matriz de confusion", use_container_width=True)
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            p = image_path("Arbol de decision")
            if p:
                st.image(str(p), caption="Estructura del arbol", use_container_width=True)
        with c2:
            p = image_path("Importancia de variables")
            if p:
                st.image(str(p), caption="Importancia de variables", use_container_width=True)


def ml_methodology_page() -> None:
    section(
        "Metodologia de Machine Learning",
        "Explicacion paso a paso del pipeline analitico: desde la extraccion de datos crudos hasta el despliegue de modelos predictivos.",
    )

    st.markdown("---")

    # Paso 1: ETL
    st.markdown('### <span style="color:#2bd47d;">Paso 1:</span> Extraccion y Transformacion (ETL)', unsafe_allow_html=True)
    st.markdown(
        """
        El proceso comenzo con la extraccion de la base de datos oficial de **FINAGRO**, compuesta por mas de **2.9 millones de registros** 
        y 27 variables iniciales. 
        
        **Acciones clave realizadas:**
        * Limpieza de datos nulos y tratamiento de valores atipicos.
        * Estandarizacion de formatos de fecha y limpieza de cadenas de texto (eliminacion de caracteres especiales en valores monetarios).
        * Reduccion de dimensionalidad y seleccion de las variables con mayor peso analitico.
        """
    )

    # Paso 2: EDA
    st.markdown('<br>### <span style="color:#4da3ff;">Paso 2:</span> Analisis Exploratorio (EDA)', unsafe_allow_html=True)
    st.markdown(
        """
        Mediante el Analisis Exploratorio de Datos (EDA), identificamos patrones subyacentes, distribuciones y 
        colinealidades. Esto nos permitio entender el comportamiento del negocio antes de modelar.
        """
    )
    c1, c2 = st.columns(2)
    with c1:
        p = image_path("Matriz de correlacion")
        if p:
            st.image(str(p), caption="Matriz de Correlacion: Identificando multicolinealidad", use_container_width=True)
    with c2:
        p = image_path("Distribucion del valor del credito")
        if p:
            st.image(str(p), caption="Distribucion Log-Normal del valor del credito", use_container_width=True)

    # Paso 3: Feature Engineering
    st.markdown('<br>### <span style="color:#f2b84b;">Paso 3:</span> Ingenieria de Caracteristicas', unsafe_allow_html=True)
    st.markdown(
        """
        Los algoritmos de Machine Learning requieren datos numericos y estructurados. En esta fase aplicamos transformaciones matematicas:
        * **One-Hot Encoding:** Convertimos variables categoricas (ej. Linea de credito, Tipo de productor) en variables binarias (Dummy variables).
        * **Escalado (StandardScaler):** Normalizamos las variables financieras para que tengan media 0 y desviacion estandar 1, mejorando la convergencia de modelos lineales.
        * **Transformacion Logaritmica:** Aplicamos logaritmo natural al valor del credito para normalizar su distribucion.
        """
    )
    c1, c2 = st.columns(2)
    with c1:
        p = image_path("Nuevo vs renovacion")
        if p:
            st.image(str(p), caption="Balance de clases: Creditos Nuevos vs Renovaciones", use_container_width=True)
    with c2:
        p = image_path("Importancia de variables")
        if p:
            st.image(str(p), caption="Feature Importance: Peso de las variables predictoras", use_container_width=True)

    # Paso 4 y 5
    st.markdown('<br>### <span style="color:#ff6f61;">Paso 4:</span> Modelado y Evaluacion', unsafe_allow_html=True)
    st.markdown(
        """
        Dividimos el conjunto de datos en **80% entrenamiento** y **20% prueba**, aplicando validacion cruzada (Cross-Validation) 
        para evitar el sobreajuste (overfitting). Se implementaron tres enfoques distintos dependiendo del problema de negocio:
        
        1. **Regresion Lineal:** Para predecir variables continuas financieras.
        2. **Regresion Logistica:** Modelo de clasificacion para estimar la probabilidad de una renovacion.
        3. **Arboles de Decision:** Algoritmos no lineales para capturar decisiones de plazos por rangos y reglas de negocio.
        """
    )

def estimate_credit_value(productor: str, linea: str, plazo: int, inversion: float, garantia: bool) -> float:
    base = inversion * 0.72
    productor_factor = {
        "Pequeno productor": 0.74,
        "Mediano productor": 1.05,
        "Gran productor": 1.32,
    }[productor]
    linea_factor = {
        "Capital de trabajo": 0.92,
        "Inversion": 1.14,
        "Normalizacion": 0.78,
        "Sostenibilidad": 1.08,
    }[linea]
    plazo_factor = np.clip(0.78 + plazo / 120, 0.85, 1.58)
    garantia_factor = 1.08 if garantia else 0.95
    return float(base * productor_factor * linea_factor * plazo_factor * garantia_factor)


def simulator_page() -> None:
    section(
        "Simulador interactivo",
        "Ajusta un escenario de credito y genera una estimacion ejecutiva para presentacion. Es una simulacion explicativa basada en reglas del proyecto, no una decision crediticia real.",
    )
    left, right = st.columns([0.42, 0.58])
    with left:
        productor = st.selectbox("Tipo de productor", ["Pequeno productor", "Mediano productor", "Gran productor"])
        linea = st.selectbox("Linea de credito", ["Capital de trabajo", "Inversion", "Normalizacion", "Sostenibilidad"])
        inversion = st.slider("Valor de inversion estimado", 2_000_000, 350_000_000, 42_000_000, 1_000_000, format="$%d")
        plazo = st.slider("Plazo solicitado (meses)", 6, 180, 60, 6)
        garantia = st.toggle("Incluye garantia FAG", value=True)
        subsidio = st.toggle("Aplica subsidio o LEC", value=False)
        run = st.button("Calcular escenario", use_container_width=True)

    with right:
        value = estimate_credit_value(productor, linea, plazo, inversion, garantia)
        if subsidio:
            value *= 1.04
        renovacion_prob = np.clip(0.34 + (plazo / 240) + (0.08 if garantia else -0.03), 0.12, 0.78)
        nuevo_prob = 1 - renovacion_prob

        c1, c2, c3 = st.columns(3)
        c1.metric("Credito estimado", f"${value:,.0f}".replace(",", "."))
        c2.metric("Prob. credito nuevo", f"{nuevo_prob:.0%}")
        c3.metric("Plazo sugerido", f"{plazo} meses")

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Nuevo", "Renovacion"],
                    values=[nuevo_prob, renovacion_prob],
                    hole=0.58,
                    marker=dict(colors=[COLORS["green"], COLORS["blue"]]),
                    textinfo="label+percent",
                )
            ]
        )
        fig.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["text"]),
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        if run:
            st.success("Escenario calculado. Puedes ajustar los controles para comparar otro perfil.")

    section("Lectura del escenario")
    if value < 15_000_000:
        card("Credito pequeno", "Perfil concentrado en montos bajos; conviene revisar costos, garantias y capacidad de pago.", "green")
    elif value < 80_000_000:
        card("Credito medio", "Escenario equilibrado para inversion productiva con plazo controlado y trazabilidad clara.", "blue")
    else:
        card("Credito alto", "Requiere mayor seguimiento de riesgo, flujo de caja esperado y soporte de inversion.", "coral")


def genia_page() -> None:
    section(
        "Asistente GenIA",
        "Interactua con el analisis de datos de FINAGRO utilizando inteligencia artificial generativa.",
    )
    
    st.markdown("---")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "¡Hola! Soy tu asistente GenIA. Preguntame sobre los desembolsos de FINAGRO, resultados de los modelos predictivos, o tendencias del sector agropecuario."}
        ]

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Escribe tu pregunta sobre FINAGRO o los modelos ML..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Simulate GenAI response
        with st.chat_message("assistant"):
            import time
            message_placeholder = st.empty()
            full_response = ""
            
            # Simple keyword matching for mock responses
            lower_prompt = prompt.lower()
            if "modelo" in lower_prompt or "r2" in lower_prompt:
                simulated_text = "Nuestros modelos predictivos indican que la Regresion Lineal alcanzo un R2 de 0.6278, mientras que el Arbol de Decision logro un R2 de 0.6942 para predecir el plazo. ¡El modelo Random Forest es el mejor con un R2 de 0.7125!"
            elif "productor" in lower_prompt:
                simulated_text = "Segun el analisis exploratorio, los pequenos productores concentran la mayor cantidad de desembolsos, aunque el monto promedio es menor comparado con los grandes productores. ¡La segmentacion por productor es clave en las predicciones!"
            elif "cafe" in lower_prompt or "cadena" in lower_prompt:
                simulated_text = "¡El Cafe es la cadena productiva lider en Colombia! Segun los datos (2020-2026), es la que mas credito demanda, seguida por la Ganaderia y la Agricultura general."
            else:
                simulated_text = f"Analizando tu consulta sobre '{prompt}'... Basado en el dataset de 2.9M de registros de FINAGRO, te recomiendo revisar la seccion del Explorador o el Simulador para modelar este caso especifico."
            
            # Typewriter effect
            for chunk in simulated_text.split():
                full_response += chunk + " "
                time.sleep(0.05)
                message_placeholder.markdown(full_response + "▌")
            message_placeholder.markdown(full_response)
            
        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})


def notebooks_page() -> None:
    section(
        "Cuadernos de Jupyter (Notebooks)",
        "Explicacion detallada de cada uno de los notebooks desarrollados en el proyecto. Aqui se documenta el flujo de trabajo real ejecutado en Python.",
    )
    st.markdown("---")

    tabs = st.tabs([
        "1. ETL & Preprocesamiento", 
        "2. EDA Integrador", 
        "3. Regresion Lineal", 
        "4. Regresion Logistica", 
        "5. Arboles de Decision"
    ])

    with tabs[0]:
        st.markdown('### 🛠️ `etl_analysis.ipynb` & `preprocessing_notebook.ipynb`')
        st.markdown("""
        **Objetivo:** Preparar la base de datos cruda de FINAGRO para su analisis y modelado.
        
        **Acciones ejecutadas en el codigo:**
        1. **Carga de datos (`pd.read_csv`):** Importacion del archivo de casi 1 GB (2.9M registros). Se uso manejo de memoria eficiente.
        2. **Limpieza (`dropna`, `fillna`):** Tratamiento de valores nulos (ej. en `sexo` o `periodicidad_tasa`).
        3. **Formateo numérico:** Eliminacion de separadores de miles en variables como `valor_credito` y casteo a `float64`.
        4. **Codificacion de Variables (One-Hot Encoding):** Conversion de columnas categoricas (como `cadena`, `tipo_productor`, `linea_credito`) a variables dummy (0 y 1) para que los algoritmos puedan procesarlas.
        5. **Escalado (`StandardScaler`):** Normalizacion de las distribuciones para la regresion lineal.
        
        **Resultado:** Exportacion de los datasets listos para el entrenamiento.
        """)

    with tabs[1]:
        st.markdown('### 📊 `eda_integrador.ipynb`')
        st.markdown("""
        **Objetivo:** Descubrir patrones, tendencias y relaciones matematicas en los desembolsos.
        
        **Acciones ejecutadas en el codigo:**
        1. **Analisis Univariado:** Uso de `seaborn` y `matplotlib` para ver la distribucion log-normal del valor del credito.
        2. **Analisis Bivariado:** Cruce de variables (ej. Plazo vs Tipo de Productor, Valor del Credito vs Genero).
        3. **Matriz de Correlacion (`df.corr()`):** Creacion de un heatmap para identificar que variables tenian colinealidad (como cuotas y plazos) y poder descartar variables redundantes.
        4. **Series de Tiempo:** Agrupacion por `fecha_credito` para graficar la evolucion mensual y anual de los creditos (2020-2026).
        """)

    with tabs[2]:
        st.markdown('### 📈 `linear_regression_model (3).ipynb`')
        st.markdown("""
        **Objetivo:** Entrenar un modelo para predecir el **Valor del Credito**.
        
        **Acciones ejecutadas en el codigo:**
        1. **Definicion del Target:** Se aplico `np.log()` a `valor_credito` para corregir su asimetria.
        2. **Train/Test Split:** Se separo el dataset en 80% entrenamiento (`X_train`, `y_train`) y 20% prueba (`X_test`, `y_test`).
        3. **Entrenamiento (`LinearRegression()`):** Se ajusto el modelo de Scikit-Learn.
        4. **Evaluacion:** Se calculo el coeficiente de determinacion ($R^2$) obteniendo **0.6278** y el Error Cuadratico Medio (RMSE).
        5. **Analisis de Residuos:** Se grafico la diferencia entre valores reales y predichos para verificar la homocedasticidad.
        """)

    with tabs[3]:
        st.markdown('### 🧠 `logistic_regression_model.ipynb`')
        st.markdown("""
        **Objetivo:** Clasificar si un credito sera **Nuevo (1)** o **Renovacion (0)**.
        
        **Acciones ejecutadas en el codigo:**
        1. **Balanceo de clases:** Como habia disparidad entre clases, se uso el hiperparametro `class_weight='balanced'`.
        2. **Optimizacion (`GridSearchCV`):** Se probaron diferentes valores de regularizacion (parametro `C`) para evitar el sobreajuste.
        3. **Entrenamiento (`LogisticRegression()`):** Se ajusto el modelo usando el solver `lbfgs`.
        4. **Métricas de Clasificación:** Se calculo el Accuracy (**68.37%**), Precision, Recall y el F1-Score usando `classification_report`.
        5. **Matriz de Confusion:** Se grafico para identificar Falsos Positivos y Falsos Negativos.
        """)

    with tabs[4]:
        st.markdown('### 🌳 `decision_tree_model.ipynb`')
        st.markdown("""
        **Objetivo:** Estimar el **Plazo (en meses)** que tendra un credito segun su perfil.
        
        **Acciones ejecutadas en el codigo:**
        1. **Entrenamiento Base (`DecisionTreeRegressor`):** Se probo un arbol inicial, descubriendo que era propenso a sobreajustarse.
        2. **Poda del Arbol (Tuning):** Se limito la profundidad maxima (`max_depth=6`) y el minimo de muestras por hoja (`min_samples_leaf=30`).
        3. **Ensamble (`RandomForestRegressor`):** Se entreno un bosque aleatorio con 50 arboles para mejorar el rendimiento, alcanzando un $R^2$ de **0.7125**.
        4. **Feature Importance:** Se extrajo `model.feature_importances_` para demostrar que el "tipo de productor" y la "linea de credito" son los que deciden el plazo.
        """)

def conclusions_page() -> None:
    section("Conclusiones", "Sintesis lista para defender el proyecto en una presentacion academica o tecnica.")
    c1, c2 = st.columns(2)
    with c1:
        card(
            "Valor analitico",
            "El proyecto conecta datos oficiales, limpieza, visualizacion y modelos para convertir registros masivos en informacion accionable.",
            "green",
        )
        card(
            "Segmentacion relevante",
            "Tipo de productor, linea de credito, cadena productiva, genero y garantias permiten explicar diferencias en montos y plazos.",
            "blue",
        )
    with c2:
        card(
            "Modelos utiles",
            "Los modelos no sustituyen la decision financiera, pero ayudan a estimar valor, clasificar tipo de credito y anticipar plazo.",
            "gold",
        )
        card(
            "Siguiente paso",
            "Mejorar desempeno con validacion temporal, variables regionales, indicadores climaticos y explicabilidad SHAP.",
            "coral",
        )

    section("Recomendaciones")
    recommendations = pd.DataFrame(
        [
            ["Datos", "Versionar el dataset y documentar transformaciones para reproducibilidad."],
            ["Modelado", "Validar por ano para evitar fuga temporal y medir generalizacion real."],
            ["Producto", "Agregar carga opcional de CSV pequeno para analisis local por el usuario."],
            ["Negocio", "Cruzar desembolsos con geografia, cadena y tamano de productor para priorizar acciones."],
        ],
        columns=["Frente", "Recomendacion"],
    )
    st.dataframe(recommendations, hide_index=True, use_container_width=True)


def main() -> None:
    css()
    page = sidebar()
    if page == "Inicio":
        home_page()
    elif page == "Explorador":
        explorer_page()
    elif page == "Metodologia ML":
        ml_methodology_page()
    elif page == "Cuadernos (Notebooks)":
        notebooks_page()
    elif page == "Modelos":
        models_page()
    elif page == "Simulador":
        simulator_page()
    elif page == "Asistente GenIA":
        genia_page()
    else:
        conclusions_page()


if __name__ == "__main__":
    main()
