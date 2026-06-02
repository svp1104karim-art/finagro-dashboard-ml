import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, sys
from PIL import Image
import joblib
from datetime import datetime
from streamlit_option_menu import option_menu
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="FINAGRO - Desembolsos Agropecuarios",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

PRIMARY = "#22c55e"
SECONDARY = "#10b981"
ACCENT = "#059669"
DARK_BG = "#0a0e1a"
CARD_BG = "#111827"
BORDER = "#1f2937"
TEXT = "#e5e7eb"
TEXT_MUTED = "#6b7280"
GRADIENT = "linear-gradient(135deg, #22c55e, #10b981, #059669)"

sns.set_style("dark")
plt.rcParams.update({
    'figure.dpi': 120, 'figure.facecolor': DARK_BG, 'axes.facecolor': CARD_BG,
    'axes.edgecolor': BORDER, 'axes.labelcolor': TEXT_MUTED, 'text.color': TEXT,
    'xtick.color': TEXT_MUTED, 'ytick.color': TEXT_MUTED,
    'legend.facecolor': CARD_BG, 'legend.edgecolor': BORDER,
    'grid.color': BORDER, 'grid.alpha': 0.3
})

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, 'assets')
IMAGES_DIR = os.path.join(ASSETS, 'images')
MODELS_DIR = os.path.join(ASSETS, 'models')

IMG_MAP = {
    'dist_valor': 'distribucion_valor_credito.png', 'dist_plazo': 'distribucion_plazo.png',
    'cred_ano': 'creditos_por_ano.png', 'cred_prom_ano': 'credito_promedio_por_ano.png',
    'top_cad': 'top_cadenas.png', 'tipo_cart': 'tipo_cartera.png',
    'tipo_prod': 'tipo_productor.png', 'tipo_inter': 'tipo_intermediario.png',
    'linea_cr': 'linea_credito.png', 'mat_corr': 'matriz_correlacion.png',
    'cred_prod': 'credito_por_productor.png', 'plazo_linea': 'plazo_por_linea.png',
    'genero': 'genero.png', 'eslabon': 'eslabon_cadena.png',
    'tasa_idx': 'tasa_indexacion.png', 'subsidio': 'subsidio.png',
    'nuevo_reno': 'nuevo_vs_renovacion.png', 'garantia': 'garantia_fag.png',
    'lec': 'indicador_lec.png', 'lr_pred': 'regresion_lineal_pred.png',
    'lr_res': 'residuos_lineal.png', 'log_cm': 'confusion_logistica.png',
    'dt_tree': 'arbol_decision.png', 'dt_pred': 'arbol_pred.png',
    'feat_imp': 'feature_importance.png',
}

def img_path(key):
    f = IMG_MAP.get(key)
    return os.path.join(IMAGES_DIR, f) if f and os.path.exists(os.path.join(IMAGES_DIR, f)) else None

def show_img(key, caption=None, width=None):
    p = img_path(key)
    if p:
        st.image(p, caption=caption, use_container_width=True if not width else False, width=width)
        return True
    return False

@st.cache_resource
def load_models():
    models = {}
    if not os.path.isdir(MODELS_DIR):
        return models
    for name in ['linear_regression_model.pkl', 'logistic_regression_model.pkl',
                 'decision_tree_model.pkl', 'random_forest_model.pkl',
                 'scaler_lr.pkl', 'scaler_log.pkl']:
        path = os.path.join(MODELS_DIR, name)
        if os.path.exists(path):
            models[name.replace('.pkl', '')] = joblib.load(path)
    return models

models = load_models()

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"]  {{ font-family: 'Inter', -apple-system, sans-serif; }}
    .stApp {{ background: linear-gradient(180deg, #0a0e1a 0%, #0f172a 50%, #0a0e1a 100%); }}
    .main > div {{ padding: 0 1.5rem; }}
    section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0f172a 0%, #0a0e1a 100%); border-right: 1px solid {BORDER}; }}
    section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {{ gap: 2px; }}
    section[data-testid="stSidebar"] .stRadio label {{
        background: transparent; border-radius: 8px; padding: 0.55rem 0.75rem;
        transition: all 0.2s; font-size: 0.88rem; border-left: 3px solid transparent;
    }}
    section[data-testid="stSidebar"] .stRadio label:hover {{ background: rgba(34,197,94,0.08); }}
    section[data-testid="stSidebar"] .stRadio label[data-checked="true"] {{
        background: rgba(34,197,94,0.12); border-left: 3px solid {PRIMARY};
    }}
    .kpi-card {{
        background: linear-gradient(145deg, #1a2332, #111827);
        border: 1px solid #2d3a4e; border-radius: 14px; padding: 1.25rem 1.5rem;
        text-align: center; height: 100%;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative; overflow: hidden;
    }}
    .kpi-card::before {{ content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
        background: {GRADIENT}; opacity: 0; transition: opacity 0.3s; }}
    .kpi-card:hover {{ transform: translateY(-4px); box-shadow: 0 12px 40px rgba(34,197,94,0.1); }}
    .kpi-card:hover::before {{ opacity: 1; }}
    .kpi-label {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em; color: {TEXT_MUTED}; margin-bottom: 0.3rem; }}
    .kpi-value {{ font-size: 2rem; font-weight: 800; color: {TEXT}; line-height: 1.1; }}
    .kpi-sub {{ font-size: 0.75rem; color: {TEXT_MUTED}; margin-top: 0.2rem; }}
    .kpi-delta {{ font-size: 0.78rem; color: {PRIMARY}; margin-top: 0.15rem; }}
    .info-card {{
        background: linear-gradient(145deg, #1a2332, #111827);
        border: 1px solid #2d3a4e; border-radius: 12px; padding: 1.25rem; margin: 0.5rem 0;
        transition: border-color 0.2s;
    }}
    .info-card:hover {{ border-color: rgba(34,197,94,0.3); }}
    .info-card h4 {{ color: {TEXT}; font-size: 0.95rem; margin-bottom: 0.5rem; }}
    .info-card p, .info-card li {{ color: #9ca3af; font-size: 0.88rem; line-height: 1.6; }}
    .info-card strong {{ color: #c7d2fe; }}
    .info-card code {{ background: #0f172a; color: #a5b4fc; padding: 0.15rem 0.4rem; border-radius: 4px; font-size: 0.82rem; }}
    .section-title {{ font-size: 1.8rem; font-weight: 700; color: {TEXT}; margin: 1.5rem 0 0.25rem; letter-spacing: -0.02em; }}
    .section-sub {{ font-size: 1rem; color: {TEXT_MUTED}; margin-bottom: 1.5rem; font-weight: 300; }}
    .divider {{ border: none; height: 1px; background: linear-gradient(90deg, transparent, #334155, transparent); margin: 1.5rem 0; }}
    .rec-card {{
        background: linear-gradient(135deg, #1a2332, #111827);
        border: 1px solid #2d3a4e; border-radius: 10px; padding: 1rem 1.25rem; margin: 0.5rem 0;
        display: flex; align-items: flex-start; gap: 0.75rem; transition: all 0.2s;
    }}
    .rec-card:hover {{ border-color: {PRIMARY}; transform: translateX(4px); }}
    .rec-num {{ background: rgba(34,197,94,0.15); color: {PRIMARY}; width: 28px; height: 28px;
        border-radius: 50%; display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 0.85rem; flex-shrink: 0; }}
    .rec-text {{ color: #d1d5db; font-size: 0.9rem; padding-top: 0.15rem; }}
    .stProgress > div > div > div > div {{ background: {GRADIENT} !important; }}
    footer {{ display: none; }}
</style>
""", unsafe_allow_html=True)

def kpi(label, value, sub=None, delta=None):
    d = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    s = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{s}{d}</div>', unsafe_allow_html=True)

def info_card(title, body, icon=""):
    st.markdown(f'<div class="info-card"><h4>{icon} {title}</h4><p>{body}</p></div>', unsafe_allow_html=True)

def metric_row(cols, data):
    html = '<table style="width:100%;border-collapse:collapse;font-size:0.85rem;">'
    html += '<thead><tr>'
    for c in cols:
        html += f'<th style="color:{TEXT_MUTED};text-align:left;padding:0.5rem;border-bottom:1px solid {BORDER};font-weight:500;">{c}</th>'
    html += '</tr></thead><tbody>'
    for row in data:
        html += '<tr>'
        for i, v in enumerate(row):
            html += f'<td style="color:{TEXT};padding:0.4rem 0.5rem;border-bottom:1px solid {BORDER};">{v}</td>'
        html += '</tr>'
    html += '</tbody></table>'
    return html

with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center;padding:2rem 0 0.5rem;">
        <div style="font-size:3rem;margin-bottom:0.3rem;">🌾</div>
        <h2 style="color:white;margin:0;font-size:1.4rem;font-weight:700;">FINAGRO</h2>
        <p style="color:{TEXT_MUTED};font-size:0.78rem;margin:0;">Desembolsos Agropecuarios</p>
        <div style="height:3px;width:40px;margin:0.5rem auto;background:{GRADIENT};border-radius:2px;"></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = option_menu(
        menu_title=None,
        options=["Inicio", "Datos", "Análisis", "Modelos", "Conclusiones"],
        icons=["house", "database", "graph-up", "cpu", "clipboard-check"],
        styles={
            "container": {"padding": "0", "background": "transparent"},
            "nav-link": {"font-size": "0.88rem", "text-align": "left", "font-weight": "500",
                "padding": "0.6rem 0.8rem", "border-radius": "8px", "transition": "all 0.2s", "margin": "2px 0"},
            "nav-link-selected": {"background": "rgba(34,197,94,0.15)", "border-left": f"3px solid {PRIMARY}", "font-weight": "600"},
        }
    )
    st.markdown("---")
    st.markdown(f"""
    <div style="position:fixed;bottom:1rem;left:1rem;right:1rem;text-align:center;
        color:{TEXT_MUTED};font-size:0.68rem;line-height:1.4;">
        <strong style="color:#9ca3af;">Sebastián Vélez Peláez</strong><br>
        Talento Tech · 2025
    </div>
    """, unsafe_allow_html=True)

if page == "Inicio":
    st.markdown(f"""
    <div style="text-align:center;padding:2.5rem 0 1.5rem;">
        <div style="font-size:3.5rem;margin-bottom:0.5rem;">🌾</div>
        <h1 style="font-size:2.8rem;font-weight:800;background:{GRADIENT};
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            background-clip:text;margin-bottom:0.5rem;letter-spacing:-0.03em;">
            Desembolsos de Crédito de Fomento Agropecuario</h1>
        <div style="height:3px;width:100px;margin:1rem auto;background:{GRADIENT};border-radius:2px;"></div>
        <p style="font-size:1.1rem;color:{TEXT_MUTED};max-width:750px;margin:1rem auto 0;line-height:1.7;">
        Análisis y predicción del comportamiento de los desembolsos de crédito agropecuario en Colombia
        (2020-2026) mediante <strong>Machine Learning supervisado</strong>, utilizando datos oficiales del
        sistema <strong>FINAGRO</strong> con más de <strong>2.9 millones de registros</strong>.</p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(5)
    with cols[0]: kpi("Registros", "2,926,165", "FINAGRO 2020-2026")
    with cols[1]: kpi("Periodo", "2020 - 2026", "7 años")
    with cols[2]: kpi("Valor Prom.","$22.5M COP", "por crédito")
    with cols[3]: kpi("Plazo Prom.", "62 meses", "~5 años")
    with cols[4]: kpi("Top Cadena", "Café", "productiva líder")

    st.markdown("---")
    st.markdown("<h3 style='color:white;font-weight:600;'>Pipeline del Proyecto</h3>", unsafe_allow_html=True)
    pipe_steps = [
        ("📥", "ETL", "Limpieza y\ncodificación"),
        ("🔍", "EDA", "Análisis\nexploratorio"),
        ("📈", "Reg. Lineal", "Valor del\ncrédito"),
        ("🧠", "Reg. Logística", "Nuevo /\nRenovación"),
        ("🌳", "Árbol Dec.", "Plazo del\ncrédito"),
    ]
    cols = st.columns(len(pipe_steps))
    for i, (icon, name, desc) in enumerate(pipe_steps):
        with cols[i]:
            st.markdown(f"""
            <div style="text-align:center;padding:1rem 0.5rem;background:linear-gradient(145deg,#1a2332,#111827);
                border-radius:12px;border:1px solid #2d3a4e;height:100%;border-bottom:3px solid rgba(34,197,94,0.3);">
                <div style="font-size:1.8rem;margin-bottom:0.3rem;">{icon}</div>
                <div style="font-weight:600;color:white;font-size:0.82rem;">{name}</div>
                <div style="font-size:0.65rem;color:{TEXT_MUTED};white-space:pre-line;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        info_card("Objetivo General",
                   "Diseñar e implementar <strong>3 modelos de Machine Learning supervisado</strong> "
                   "para predecir valor del crédito, tipo (nuevo/renovación) y plazo en desembolsos "
                   "agropecuarios colombianos, utilizando datos del sistema FINAGRO (2020-2026).",
                   icon="🎯")
    with c2:
        info_card("Contexto del Problema",
                   "Los desembolsos de crédito de fomento agropecuario son administrados por "
                   "<strong>FINAGRO</strong>. Con <strong>2.9M de registros</strong> y 27 variables, "
                   "este proyecto busca extraer patrones que permitan anticipar tendencias de "
                   "financiamiento y optimizar la asignación de recursos en el sector rural colombiano.",
                   icon="📊")

    st.markdown("---")
    st.markdown(f"""
    <div style="text-align:center;padding:1rem;">
        <div style="display:inline-flex;align-items:center;gap:1rem;background:#1a2332;
            padding:0.75rem 1.5rem;border-radius:10px;border:1px solid #2d3a4e;">
            <span style="font-size:1.2rem;">👤</span>
            <span style="color:{TEXT_MUTED};font-size:0.85rem;">
                Desarrollado por <strong style="color:white;">Sebastián Vélez Peláez</strong>
                &nbsp;·&nbsp; Talento Tech &nbsp;·&nbsp; Aprendizaje Inteligente &nbsp;·&nbsp; Encuentro 1
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

elif page == "Datos":
    st.markdown('<div class="section-title">📥 Datos y ETL</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Extracción, transformación y exploración del dataset FINAGRO</div>', unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("### Pipeline ETL")
    etl_steps = [
        ("Extracción", "📥", "Dataset crudo de FINAGRO (~885 MB, 2.9M registros, 27 columnas)", PRIMARY),
        ("Limpieza", "🧹", "Eliminación de comas en valores numéricos, conversión de tipos de dato, tratamiento de valores faltantes", SECONDARY),
        ("Codificación", "🏷️", "One-hot encoding de variables categóricas: tipo_cartera, tipo_intermediario, tipo_productor, cadena, etc.", ACCENT),
        ("Escalado", "📐", "StandardScaler para modelos lineales (Regresión Lineal y Logística). Árbol de Decisión sin escalado", PRIMARY),
        ("Carga", "💾", "3 datasets estructurados listos para modelado: ~60 features numéricas codificadas", SECONDARY),
    ]
    for i, (title, icon, desc, color) in enumerate(etl_steps):
        st.markdown(f"""
        <div style="display:flex;align-items:flex-start;gap:1rem;padding:0.75rem 1rem;
            background:#1a2332;border-radius:10px;border:1px solid #2d3a4e;margin:0.4rem 0;
            border-left:3px solid {color};">
            <div style="font-size:1.5rem;flex-shrink:0;">{icon}</div>
            <div>
                <div style="font-weight:600;color:white;font-size:0.9rem;">{i+1}. {title}</div>
                <div style="color:{TEXT_MUTED};font-size:0.82rem;">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Variables del Dataset")
    c1, c2 = st.columns(2)
    with c1:
        info_card("Identificación y Clasificación",
                   "<code>id_credito</code> · <code>fecha_credito</code> · <code>tipo_cartera</code> · "
                   "<code>tipo_intermediario</code> · <code>tipo_productor</code> · <code>tipo_persona</code> · <code>sexo</code>",
                   icon="🏷️")
    with c2:
        info_card("Financieras y Producto",
                   "<code>valor_credito</code> · <code>plazo</code> · <code>periodo_gracia</code> · "
                   "<code>cuotas</code> · <code>tasa_indexacion</code> · <code>puntos_adicionales</code> · "
                   "<code>garantia_fag</code> · <code>indicador_lec</code> · <code>valor_subsidio</code>",
                   icon="💰")

    st.markdown("---")
    st.markdown("### Estadísticas Clave")
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total Registros", "2,926,165", "dataset completo")
    with c2: kpi("Variables", "27", "originales + derivadas")
    with c3: kpi("Valor Promedio", "$22.5M COP", "por desembolso")
    with c4: kpi("Plazo Promedio", "62 meses", "~5 años")

elif page == "Análisis":
    st.markdown('<div class="section-title">🔍 Análisis Exploratorio</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Visualizaciones y patrones del sector agropecuario</div>', unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    main_tabs = st.tabs(["Distribuciones", "Segmentación", "Correlaciones", "Temporal"])

    with main_tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            show_img('dist_valor', 'Distribución del valor del crédito (escala logarítmica)')
            show_img('dist_plazo', 'Distribución del plazo en meses')
        with c2:
            show_img('nuevo_reno', 'Créditos nuevos vs renovación')
            show_img('genero', 'Distribución por género')

        info_card("Hallazgos Clave",
                   "• El <strong>log(valor_credito)</strong> sigue una distribución aproximadamente normal.<br>"
                   "• El <strong>plazo promedio</strong> es de ~62 meses con picos en 12, 24, 36, 60 y 120 meses.<br>"
                   "• La mayoría de los créditos son <strong>nuevos</strong> (vs renovación).",
                   icon="💡")

    with main_tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            show_img('tipo_cart', 'Por tipo de cartera')
            show_img('tipo_prod', 'Por tipo de productor')
            show_img('linea_cr', 'Por línea de crédito')
        with c2:
            show_img('tipo_inter', 'Por tipo de intermediario')
            show_img('cred_prod', 'Valor del crédito por productor')
            show_img('plazo_linea', 'Plazo por línea de crédito')

    with main_tabs[2]:
        show_img('mat_corr', 'Matriz de correlación entre variables numéricas')
        info_card("Correlaciones",
                   "• <strong>Plazo, cuotas y periodo de gracia</strong> están correlacionados.<br>"
                   "• <strong>Valor_credito y plazo</strong> tienen correlación positiva moderada.<br>"
                   "• La <strong>garantía FAG</strong> se asocia con créditos de mayor valor.",
                   icon="📊")

    with main_tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            show_img('cred_ano', 'Créditos por año (2020-2026)')
            show_img('cred_prom_ano', 'Valor promedio del crédito por año')
        with c2:
            show_img('subsidio', 'Créditos con/sin subsidio')
            show_img('tasa_idx', 'Distribución de tasa de indexación')

        info_card("Tendencia Temporal",
                   "• <strong>Crecimiento sostenido</strong> en el número de desembolsos entre 2020 y 2026.<br>"
                   "• Aumento significativo a partir de <strong>2023</strong>.",
                   icon="📈")

elif page == "Modelos":
    st.markdown('<div class="section-title">🤖 Modelos de Machine Learning</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Tres modelos supervisados entrenados con datos FINAGRO</div>', unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    model_tabs = st.tabs(["📈 Regresión Lineal", "🧠 Regresión Logística", "🌳 Árbol Decisión", "⚖️ Comparativa"])

    with model_tabs[0]:
        st.markdown("### Predicción del Valor del Crédito")
        st.markdown(f"<p style='color:{TEXT_MUTED};'>Target: <code>log(valor_credito)</code> — 56 features — StandardScaler</p>", unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1: kpi("R² Score", "0.6278", "objetivo: >0.55", delta="✅ Superado")
        with col2: kpi("RMSE", "0.6987", "escala logarítmica")
        with col3: kpi("R² CV (3-fold)", "0.6123", "±0.008")
        with col4: kpi("Intercepto", "16.10", "del modelo")
        c1, c2 = st.columns(2)
        with c1:
            if not show_img('lr_pred'): st.info("Gráfico no disponible")
        with c2:
            if not show_img('lr_res'): st.info("Gráfico no disponible")
        info_card("Interpretación",
                   "El modelo de <strong>Regresión Lineal</strong> alcanza un R² de <strong>0.6278</strong>, "
                   "superando el objetivo de 0.55. Explica el 62.78% de la varianza del log(valor_credito).",
                   icon="💡")

    with model_tabs[1]:
        st.markdown("### Clasificación: Nuevo vs Renovación")
        st.markdown(f"<p style='color:{TEXT_MUTED};'>Target: <code>nuevo</code> (0/1) — 56 features — StandardScaler — class_weight=balanced</p>", unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1: kpi("Accuracy", "68.37%", "objetivo: >68%", delta="✅ Superado")
        with col2: kpi("CV Accuracy", "68.12%", "3-fold")
        with col3: kpi("Precision (Nuevo)", "0.66", "clase positiva")
        with col4: kpi("Recall (Nuevo)", "0.74", "sensibilidad")
        st.markdown(metric_row(
            ["Clase", "Precisión", "Recall", "F1", "Soporte"],
            [["Renovación (0)", "0.71", "0.63", "0.67", "~20K"],
             ["Nuevo (1)", "0.66", "0.74", "0.70", "~20K"],
             ["Macro Avg", "0.69", "0.68", "0.68", "~40K"],
             ["Weighted Avg", "0.69", "0.68", "0.68", "~40K"]]
        ), unsafe_allow_html=True)
        if not show_img('log_cm'): st.info("Matriz de confusión no disponible")
        info_card("Interpretación",
                   "Accuracy de <strong>68.37%</strong>, superando el objetivo del 68%. "
                   "F1-score de 0.70 para créditos nuevos.",
                   icon="💡")

    with model_tabs[2]:
        st.markdown("### Predicción del Plazo del Crédito")
        st.markdown(f"<p style='color:{TEXT_MUTED};'>Target: <code>plazo</code> (meses) — 52 features — Sin escalado — max_depth=6</p>", unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1: kpi("R² (Tuned)", "0.6942", "objetivo: >0.60", delta="✅ Superado")
        with col2: kpi("RMSE", "18.42", "meses")
        with col3: kpi("R² (RF)", "0.7125", "mejor modelo")
        with col4: kpi("RMSE (RF)", "17.89", "meses")
        tabs_dt = st.tabs(["Árbol Visual", "Predicciones", "Feature Importance"])
        with tabs_dt[0]:
            if not show_img('dt_tree', width=900): st.info("Árbol no disponible")
        with tabs_dt[1]:
            if not show_img('dt_pred'): st.info("Gráfico no disponible")
        with tabs_dt[2]:
            if not show_img('feat_imp'): st.info("Gráfico no disponible")
        info_card("Interpretación",
                   "R² de <strong>0.6942</strong> supera el objetivo de 0.60. "
                   "Random Forest alcanza R²=0.7125.",
                   icon="💡")

    with model_tabs[3]:
        st.markdown("### Comparativa de Modelos")
        st.markdown(metric_row(
            ["Modelo", "Target", "Métrica Principal", "Error", "Objetivo", "Estado"],
            [["📈 Regresión Lineal", "log(valor_credito)", "R² = 0.6278", "RMSE = 0.6987", "R² > 0.55", "✅"],
             ["🧠 Regresión Logística", "Nuevo (0/1)", "Acc = 68.37%", "CV = 68.12%", "Acc > 68%", "✅"],
             ["🌳 Árbol Decisión", "Plazo (meses)", "R² = 0.6942", "RMSE = 18.42", "R² > 0.60", "✅"],
             ["🌲 Random Forest", "Plazo (meses)", "R² = 0.7125", "RMSE = 17.89", "R² > 0.60", "✅"]]
        ), unsafe_allow_html=True)

        fig = go.Figure()
        models_data = {
            'Modelo': ['Reg. Lineal', 'Reg. Logística', 'Árbol Decisión', 'Random Forest'],
            'Valor': [0.6278, 0.6837, 0.6942, 0.7125],
            'Objetivo': [0.55, 0.68, 0.60, 0.60],
        }
        fig.add_trace(go.Bar(name='Desempeño', x=models_data['Modelo'], y=models_data['Valor'],
                            marker_color=PRIMARY, text=[f'{v:.1%}' for v in models_data['Valor']], textposition='outside'))
        fig.add_trace(go.Scatter(name='Objetivo', x=models_data['Modelo'], y=models_data['Objetivo'],
                                mode='lines+markers', line=dict(color='#f87171', width=2, dash='dash'), marker=dict(size=8)))
        fig.update_layout(height=400, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                         font_color=TEXT_MUTED, yaxis=dict(title='Score', gridcolor=BORDER, range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)

elif page == "Conclusiones":
    st.markdown('<div class="section-title">📋 Conclusiones</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Hallazgos, métricas finales y recomendaciones</div>', unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("### Resumen de Métricas")
    st.markdown(metric_row(
        ["Modelo", "Target", "Métrica", "Error", "Cumplimiento"],
        [["📈 Regresión Lineal", "log(valor_credito)", "R² = 0.6278", "RMSE = 0.6987", "✅ R² > 0.55"],
         ["🧠 Regresión Logística", "Nuevo (0/1)", "Acc = 68.37%", "CV = 68.12%", "✅ Acc > 68%"],
         ["🌳 Árbol Decisión", "Plazo (meses)", "R² = 0.6942", "RMSE = 18.42", "✅ R² > 0.60"],
         ["🌲 Random Forest", "Plazo (meses)", "R² = 0.7125", "RMSE = 17.89", "✅ R² > 0.60"]]
    ), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Hallazgos Principales")
    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown(f"""
        <div class="info-card" style="border-top:3px solid {PRIMARY};">
        <h4>📈 Regresión Lineal · R²=0.63</h4>
        <p>✅ Supera objetivo de R² > 0.55<br>⚠️ Alta variabilidad en montos extremos</p>
        <p style="margin-top:0.5rem;padding-top:0.5rem;border-top:1px solid #2d3a4e;">
        <strong>Conclusión:</strong> Las features de FINAGRO capturan una parte significativa de los
        factores que determinan el monto del crédito agropecuario.</p></div>
        """, unsafe_allow_html=True)
    with h2:
        st.markdown(f"""
        <div class="info-card" style="border-top:3px solid {SECONDARY};">
        <h4>🧠 Regresión Logística · Acc=68.37%</h4>
        <p>✅ Supera objetivo de 68%<br>✅ Precision/Recall balanceados</p>
        <p style="margin-top:0.5rem;padding-top:0.5rem;border-top:1px solid #2d3a4e;">
        <strong>Conclusión:</strong> El modelo distingue efectivamente entre créditos nuevos y de renovación.</p></div>
        """, unsafe_allow_html=True)
    with h3:
        st.markdown(f"""
        <div class="info-card" style="border-top:3px solid {ACCENT};">
        <h4>🌳 Árbol Decisión · R²=0.69</h4>
        <p>✅ Supera objetivo de R² > 0.60<br>✅ RF alcanza R²=0.71</p>
        <p style="margin-top:0.5rem;padding-top:0.5rem;border-top:1px solid #2d3a4e;">
        <strong>Conclusión:</strong> tipo_productor, linea_credito y cadena son las variables más
        determinantes del plazo del crédito.</p></div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Recomendaciones Estratégicas")
    recs = [
        "Implementar los modelos como herramientas de <strong>planificación financiera</strong> en FINAGRO.",
        "Integrar las predicciones en los sistemas de <strong>aprobación de crédito</strong> como apoyo a analistas.",
        "Actualizar los modelos <strong>periódicamente</strong> para mantener la precisión predictiva.",
        "Explorar <strong>features adicionales</strong>: tasas macroeconómicas, políticas gubernamentales, clima.",
        "Desarrollar una <strong>API de predicciones</strong> para consultas en tiempo real.",
    ]
    for i, rec in enumerate(recs, 1):
        st.markdown(f'<div class="rec-card"><div class="rec-num">{i}</div><div class="rec-text">{rec}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"""
    <div style="text-align:center;padding:2rem 0;color:{TEXT_MUTED};font-size:0.85rem;line-height:1.8;">
        <strong style="color:white;">Desarrollado por Sebastián Vélez Peláez</strong><br>
        Talento Tech · Módulo: Aprendizaje Inteligente · Encuentro 1<br>
        Datos: FINAGRO · Desembolsos de Crédito de Fomento Agropecuario (2020-2026)
    </div>
    """, unsafe_allow_html=True)
