import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, io, base64, textwrap

st.set_page_config(
    page_title="Impacto GenAI en Estudiantes",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

sns.set_style("dark")
plt.rcParams.update({
    'figure.dpi': 120,
    'figure.facecolor': '#0a0e1a',
    'axes.facecolor': '#111827',
    'axes.edgecolor': '#1f2937',
    'axes.labelcolor': '#9ca3af',
    'text.color': '#e5e7eb',
    'xtick.color': '#6b7280',
    'ytick.color': '#6b7280',
    'legend.facecolor': '#111827',
    'legend.edgecolor': '#1f2937',
    'grid.color': '#1f2937',
    'grid.alpha': 0.5
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "Scripts", "dataset")

@st.cache_data
def load_data():
    def _read(name):
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            return pd.read_csv(p)
        p2 = os.path.join(SCRIPT_DIR, name)
        return pd.read_csv(p2) if os.path.exists(p2) else None
    return (_read("linear_regression_dataset.csv"), _read("logistic_regression_dataset.csv"),
            _read("decision_tree_dataset.csv"), _read("ai_student_impact_dataset (1).csv"))

df_lr, df_log, df_dt, df_raw = load_data()
HAY_DATA = all(x is not None for x in [df_lr, df_log, df_dt, df_raw])

NUMERIC_BASE = [
    "Pre_Semester_GPA", "Weekly_GenAI_Hours", "Tool_Diversity",
    "Traditional_Study_Hours", "Perceived_AI_Dependency",
    "Anxiety_Level_During_Exams"
]

# ─── CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 50%, #0a0e1a 100%);
    }
    .main > div {
        padding: 0 1.5rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0f172a;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
        gap: 2px;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: transparent;
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        transition: all 0.2s;
        font-size: 0.88rem;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: #1e293b;
    }
    section[data-testid="stSidebar"] .stRadio label[data-checked="true"] {
        background: #1e1b4b;
        border-left: 3px solid #6366f1;
    }

    /* Metric cards */
    .mcard {
        background: linear-gradient(145deg, #1e293b, #1a2332);
        border: 1px solid #2d3a4e;
        border-radius: 12px;
        padding: 1.25rem 1rem;
        text-align: center;
        height: 100%;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .mcard:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(99,102,241,0.15);
    }
    .mcard .ml { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7280; margin-bottom: 0.25rem; }
    .mcard .mv { font-size: 2rem; font-weight: 800; color: #f1f5f9; line-height: 1.2; }
    .mcard .md { font-size: 0.78rem; color: #22c55e; margin-top: 0.2rem; }
    .mcard .munit { font-size: 0.78rem; color: #6b7280; }

    /* Info boxes */
    .infobox {
        background: #1e293b; border: 1px solid #2d3a4e; border-radius: 10px;
        padding: 1.2rem; margin: 0.5rem 0;
    }
    .infobox h4 { color: #f1f5f9; font-size: 0.95rem; margin-bottom: 0.5rem; }
    .infobox p, .infobox li { color: #9ca3af; font-size: 0.88rem; line-height: 1.6; }
    .infobox strong { color: #c7d2fe; }
    .infobox code {
        background: #0f172a; color: #a5b4fc; padding: 0.15rem 0.4rem;
        border-radius: 4px; font-size: 0.82rem;
    }

    /* Divider */
    hr { border: none; height: 1px; background: linear-gradient(90deg, transparent, #334155, transparent); margin: 1.5rem 0; }

    /* Section header */
    .section-header {
        font-size: 1.8rem; font-weight: 700; color: #f1f5f9;
        margin: 1.5rem 0 0.5rem;
    }
    .section-sub {
        font-size: 1rem; color: #6b7280; margin-bottom: 1.5rem;
    }

    /* Recommendation cards */
    .reccard {
        background: linear-gradient(135deg, #1e293b, #1a2332);
        border: 1px solid #2d3a4e; border-radius: 10px;
        padding: 1rem 1.25rem; margin: 0.5rem 0;
        display: flex; align-items: flex-start; gap: 0.75rem;
        transition: border-color 0.2s;
    }
    .reccard:hover { border-color: #6366f1; }
    .reccard .num {
        background: #312e81; color: #a5b4fc; width: 28px; height: 28px;
        border-radius: 50%; display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 0.85rem; flex-shrink: 0;
    }
    .reccard .txt { color: #d1d5db; font-size: 0.9rem; padding-top: 0.15rem; }

    /* Metric rows in cards */
    .mrow { display: flex; justify-content: space-between; padding: 0.3rem 0; font-size: 0.85rem; }
    .mrow .lbl { color: #6b7280; }
    .mrow .val { color: #e5e7eb; font-weight: 600; }
    .mrow .val.good { color: #34d399; }
    .mrow .val.warn { color: #fbbf24; }
    .mrow .val.bad { color: #f87171; }
</style>
""", unsafe_allow_html=True)

# ─── SIDEBAR ───────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:2rem 0 1rem;">
        <div style="font-size:3rem;margin-bottom:0.5rem;">🤖</div>
        <h2 style="color:#f1f5f9;margin:0;font-size:1.3rem;">Impacto GenAI</h2>
        <p style="color:#6b7280;font-size:0.8rem;margin:0;">Estudiantes Universitarios</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    seccion = st.radio(
        "Navegaci\u00f3n",
        ["Inicio", "ETL y Preprocesamiento", "An\u00e1lisis Exploratorio",
         "Regresi\u00f3n Lineal", "Regresi\u00f3n Log\u00edstica",
         "\u00c1rbol de Decisi\u00f3n", "Conclusiones"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(
        '<p style="color:#374151;font-size:0.7rem;text-align:center;">'
        'Talento Tech &bull; 2025<br>Aprendizaje Inteligente</p>',
        unsafe_allow_html=True
    )


# ─── HELPERS ───────────────────────────────────────────
def infobox(title, body, icon=""):
    st.markdown(f'<div class="infobox"><h4>{icon} {title}</h4><p>{body}</p></div>', unsafe_allow_html=True)

def mcard(label, value, delta=None, unit=""):
    d = f'<div class="md">{delta}</div>' if delta else ""
    u = f'<span class="munit"> {unit}</span>' if unit else ""
    st.markdown(f'<div class="mcard"><div class="ml">{label}</div><div class="mv">{value}{u}</div>{d}</div>',
                unsafe_allow_html=True)

def nice_table(df_dict, col_widths=None):
    keys = list(df_dict.keys())
    vals = list(df_dict.values())
    html = '<table style="width:100%;border-collapse:collapse;font-size:0.85rem;">'
    html += '<thead><tr>'
    for k in keys:
        html += f'<th style="color:#6b7280;text-align:left;padding:0.5rem;border-bottom:1px solid #1f2937;">{k}</th>'
    html += '</tr></thead><tbody>'
    for i in range(len(vals[0])):
        html += '<tr>'
        for j, k in enumerate(keys):
            v = str(vals[j][i])
            html += f'<td style="color:#e5e7eb;padding:0.4rem 0.5rem;border-bottom:1px solid #1f2937;">{v}</td>'
        html += '</tr>'
    html += '</tbody></table>'
    return html


# ═══════════════════════════════════════════════════════
# SECCIÓN: INICIO
# ═══════════════════════════════════════════════════════
if seccion == "Inicio":
    st.markdown("""
    <div style="text-align:center;padding:3rem 0 1.5rem;">
        <div style="font-size:4rem;margin-bottom:1rem;">🤖</div>
        <h1 style="font-size:3rem;font-weight:800;background:linear-gradient(135deg,#818cf8,#c084fc,#f472b6);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            background-clip:text;margin-bottom:0.75rem;">
            Impacto de Herramientas GenAI en Estudiantes</h1>
        <p style="font-size:1.1rem;color:#6b7280;max-width:680px;margin:0 auto 1.5rem;line-height:1.7;">
        An&aacute;lisis del efecto de la IA Generativa en el rendimiento acad&eacute;mico,
        riesgo de burnout y retenci&oacute;n de habilidades en estudiantes universitarios
        mediante t&eacute;cnicas de Machine Learning supervisado.</p>
    </div>
    """, unsafe_allow_html=True)

    if HAY_DATA:
        cols = st.columns(4)
        with cols[0]: mcard("Registros", "50,000", unit="estudiantes")
        with cols[1]: mcard("Features", "22", "predictoras")
        with cols[2]: mcard("Modelos", "3", "supervisados")
        with cols[3]: mcard("Targets", "3", "diferentes")

    st.markdown("### Pipeline del Proyecto")
    cols = st.columns(6)
    steps = [
        ("1", "ETL", "Extracci\u00f3n y limpieza"),
        ("2", "Preproc.", "Encoding y escalado"),
        ("3", "EDA", "An\u00e1lisis exploratorio"),
        ("4", "Reg. Lineal", "R\u00b2=0.8948"),
        ("5", "Reg. Log\u00edstica", "Acc=85.98%"),
        ("6", "\u00c1rbol Dec.", "R\u00b2=0.2153"),
    ]
    for i, (num, name, desc) in enumerate(steps):
        with cols[i]:
            st.markdown(
                f'<div style="text-align:center;padding:0.75rem 0.25rem;background:#1e293b;'
                f'border-radius:10px;border:1px solid #2d3a4e;height:100%;">'
                f'<div style="font-size:1.3rem;font-weight:700;color:#818cf8;">{num}</div>'
                f'<div style="font-weight:600;color:#e5e7eb;font-size:0.82rem;">{name}</div>'
                f'<div style="font-size:0.68rem;color:#6b7280;">{desc}</div></div>',
                unsafe_allow_html=True
            )

    if HAY_DATA:
        st.markdown("### Datasets Generados")
        c1, c2, c3 = st.columns(3)
        with c1:
            infobox("Regresi\u00f3n Lineal",
                     "Target: <code>Post_Semester_GPA</code> (continuo [0-4])<br>"
                     f"{df_lr.shape[0]:,} registros &times; {df_lr.shape[1]} columnas<br>"
                     "Features escaladas con <strong>StandardScaler</strong>",
                     icon="📈")
        with c2:
            infobox("Regresi\u00f3n Log\u00edstica",
                     "Target: <code>Burnout_Risk_Level</code> (Low &vert; Medium &vert; High)<br>"
                     f"{df_log.shape[0]:,} registros &times; {df_log.shape[1]} columnas<br>"
                     "Features escaladas con <strong>StandardScaler</strong>",
                     icon="🧠")
        with c3:
            infobox("\u00c1rbol de Decisi\u00f3n",
                     "Target: <code>Skill_Retention_Score</code> (continuo [0-100])<br>"
                     f"{df_dt.shape[0]:,} registros &times; {df_dt.shape[1]} columnas<br>"
                     "Features <strong>sin escalar</strong> (valores originales)",
                     icon="🌳")

        st.markdown("### Vista Preliminar del Dataset Original")
        st.dataframe(df_raw.head(8), width='stretch',
                     height=280)

# ═══════════════════════════════════════════════════════
# SECCIÓN: ETL
# ═══════════════════════════════════════════════════════
elif seccion == "ETL y Preprocesamiento":
    st.markdown('<div class="section-header">Proceso ETL y Preprocesamiento</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Extracci\u00f3n, limpieza, transformaci\u00f3n y carga de datos</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 1. Extracci\u00f3n (Extract)")
    infobox("Fuente de Datos",
             "Dataset sint\u00e9tico <code>ai_student_impact_dataset (1).csv</code> con "
             "<strong>50,000 registros</strong> y <strong>16 columnas</strong>, generado para "
             "el proyecto Talento Tech. Contiene informaci\u00f3n demogr\u00e1fica, acad\u00e9mica "
             "y de uso de herramientas GenAI de estudiantes universitarios.",
             icon="📥")

    c1, c2 = st.columns(2)
    with c1:
        infobox("Columnas Originales",
                 "<strong>Identificaci\u00f3n:</strong> <code>Student_ID</code><br>"
                 "<strong>Demogr\u00e1ficas:</strong> <code>Major_Category</code>, <code>Year_of_Study</code><br>"
                 "<strong>Acad\u00e9micas:</strong> <code>Pre_Semester_GPA</code>, <code>Post_Semester_GPA</code><br>"
                 "<strong>Uso GenAI:</strong> <code>Weekly_GenAI_Hours</code>, <code>Primary_Use_Case</code>, "
                 "<code>Prompt_Engineering_Skill</code>, <code>Tool_Diversity</code>, <code>Paid_Subscription</code><br>"
                 "<strong>H\u00e1bitos:</strong> <code>Traditional_Study_Hours</code><br>"
                 "<strong>Psicol\u00f3gicas:</strong> <code>Perceived_AI_Dependency</code>, "
                 "<code>Anxiety_Level_During_Exams</code><br>"
                 "<strong>Institucional:</strong> <code>Institutional_Policy</code><br>"
                 "<strong>Targets:</strong> <code>Skill_Retention_Score</code>, <code>Burnout_Risk_Level</code>",
                 icon="📋")
    with c2:
        infobox("Estad\u00edsticas Iniciales",
                 "<strong>Registros:</strong> 50,000<br>"
                 "<strong>Columnas:</strong> 16<br>"
                 "<strong>Valores nulos:</strong> 0<br>"
                 "<strong>Duplicados:</strong> 0<br>"
                 "<strong>Rangos v\u00e1lidos:</strong> 100% retenido<br>"
                 "<strong>Student_ID eliminado:</strong> s\u00ed (no predictivo)",
                 icon="📊")

    st.markdown("### 2. Transformaci\u00f3n (Transform)")
    c1, c2, c3 = st.columns(3)
    with c1:
        mcard("Duplicados", "0", "eliminados")
    with c2:
        mcard("Fuera de rango", "0", "eliminados")
    with c3:
        mcard("Columnas eliminadas", "1", "Student_ID")

    st.markdown("#### Feature Engineering")
    fe_tabs = st.tabs(["Codificaci\u00f3n Ordinal", "One-Hot Encoding", "Escalado"])
    with fe_tabs[0]:
        st.markdown(nice_table({
            "Variable": ["Year_of_Study", "Prompt_Engineering_Skill", "Paid_Subscription"],
            "Tipo": ["Ordinal", "Ordinal", "Binario"],
            "Mapeo": [
                "Freshman=1, Sophomore=2, Junior=3, Senior=4, Graduate=5",
                "Beginner=1, Intermediate=2, Advanced=3",
                "True=1, False=0"
            ]
        }), unsafe_allow_html=True)
    with fe_tabs[1]:
        st.markdown("<strong>13 columnas one-hot generadas:</strong>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            infobox("Major_Category", "Arts<br>Business<br>Humanities<br>Medical<br>STEM", icon="🎓")
        with c2:
            infobox("Primary_Use_Case", "Copywriting/Drafting<br>Debugging/Troubleshooting<br>"
                     "Direct_Answer_Generation<br>Ideation<br>Summarizing_Reading", icon="💡")
        with c3:
            infobox("Institutional_Policy", "Actively_Encouraged<br>Allowed_With_Citation<br>Strict_Ban",
                     icon="🏛️")
    with fe_tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div style="background:#065f46;border:1px solid #059669;border-radius:10px;padding:1rem;margin:0.5rem 0;">
            <strong style="color:#6ee7b7;">✅ Regresi&oacute;n Lineal</strong><br>
            <span style="color:#a7f3d0;">StandardScaler (media=0, std=1)</span></div>
            <div style="background:#065f46;border:1px solid #059669;border-radius:10px;padding:1rem;margin:0.5rem 0;">
            <strong style="color:#6ee7b7;">✅ Regresi&oacute;n Log&iacute;stica</strong><br>
            <span style="color:#a7f3d0;">StandardScaler (media=0, std=1)</span></div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div style="background:#1e3a5f;border:1px solid #3b82f6;border-radius:10px;padding:1rem;margin:0.5rem 0;">
            <strong style="color:#93c5fd;">🌳 &Aacute;rbol de Decisi&oacute;n</strong><br>
            <span style="color:#bfdbfe;">Sin escalado (no requiere)</span></div>
            """, unsafe_allow_html=True)

    st.markdown("### 3. Carga (Load)")
    st.markdown("<strong>3 datasets generados (50,000 &times; 23 cada uno):</strong>", unsafe_allow_html=True)
    if HAY_DATA:
        c1, c2, c3 = st.columns(3)
        for col, name, df in [(c1, "linear_regression_dataset.csv", df_lr),
                              (c2, "logistic_regression_dataset.csv", df_log),
                              (c3, "decision_tree_dataset.csv", df_dt)]:
            with col:
                csv = df.to_csv(index=False).encode()
                st.download_button(f"⬇ {name}", csv, name, width='stretch')

# ═══════════════════════════════════════════════════════
# SECCIÓN: EDA
# ═══════════════════════════════════════════════════════
elif seccion == "An\u00e1lisis Exploratorio":
    st.markdown('<div class="section-header">An\u00e1lisis Exploratorio de Datos</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Distribuciones, correlaciones, outliers y relaciones entre variables</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    if not HAY_DATA:
        st.warning("Datos no disponibles"); st.stop()

    numeric_cols = NUMERIC_BASE
    target_col = "Skill_Retention_Score"

    st.markdown("### Distribuci\u00f3n de Variables Num\u00e9ricas")
    tabs = st.tabs(["Histogramas", "Boxplots", "Correlaci\u00f3n", "Targets", "PCA"])

    with tabs[0]:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        axes = axes.flatten()
        for i, col in enumerate(numeric_cols):
            sns.histplot(df_dt[col], kde=True, ax=axes[i], color="#6366f1",
                         alpha=0.6, edgecolor=None)
            axes[i].set_title(col, color="#e5e7eb", fontsize=10, fontweight=600)
            axes[i].set_xlabel("")
            axes[i].set_ylabel("Frecuencia", color="#9ca3af")
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.subplots_adjust(hspace=0.35, wspace=0.3)
        st.pyplot(fig)

    with tabs[1]:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        axes = axes.flatten()
        palette = ["#6366f1", "#8b5cf6", "#a78bfa", "#c084fc", "#d8b4fe", "#e9d5ff"]
        for i, col in enumerate(numeric_cols):
            bp = sns.boxplot(y=df_dt[col], ax=axes[i], color=palette[i % len(palette)],
                             width=0.35, flierprops=dict(marker="o", markersize=4,
                             markerfacecolor="#f87171", markeredgecolor="none"))
            axes[i].set_title(col, color="#e5e7eb", fontsize=10, fontweight=600)
            axes[i].set_ylabel("")
            axes[i].set_facecolor("#0f172a")
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.subplots_adjust(hspace=0.35, wspace=0.3)
        st.pyplot(fig)

    with tabs[2]:
        corr = df_dt[numeric_cols + [target_col]].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                    ax=ax, cbar_kws={"shrink": 0.75, "label": ""},
                    annot_kws={"color": "#e5e7eb", "fontsize": 9},
                    linewidths=0.5, linecolor="#1f2937",
                    square=True, vmin=-1, vmax=1)
        ax.set_facecolor("#0f172a")
        st.pyplot(fig)

    with tabs[3]:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        targets_info = [
            ("Post_Semester_GPA", "Regresi\u00f3n Lineal", df_lr, "hist"),
            ("Burnout_Risk_Level", "Regresi\u00f3n Log\u00edstica", df_log, "bar"),
            ("Skill_Retention_Score", "\u00c1rbol Decisi\u00f3n", df_dt, "hist"),
        ]
        colors_bar = ["#22c55e", "#f59e0b", "#ef4444"]
        for i, (tgt, name, src, kind) in enumerate(targets_info):
            if kind == "bar":
                vc = src[tgt].value_counts()
                bars = axes[i].bar(vc.index, vc.values, color=colors_bar[:len(vc)],
                                   edgecolor="#1f2937", linewidth=0.5)
                axes[i].tick_params(axis="x", rotation=45, labelsize=9)
                for bar, val in zip(bars, vc.values):
                    axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                                 f"{val:,}", ha="center", va="bottom", fontsize=8, color="#9ca3af")
            else:
                sns.histplot(src[tgt], kde=True, ax=axes[i], color="#6366f1", alpha=0.6, edgecolor=None)
            axes[i].set_title(f"{name}\nTarget: {tgt}", color="#e5e7eb", fontsize=9, fontweight=600)
            axes[i].set_facecolor("#0f172a")
            axes[i].set_xlabel("")
            axes[i].set_ylabel("Frecuencia", color="#9ca3af", fontsize=8)
        fig.subplots_adjust(wspace=0.3)
        st.pyplot(fig)

    with tabs[4]:
        infobox("An\u00e1lisis de Componentes Principales (PCA)",
                 "<strong>Varianza explicada:</strong><br>"
                 "PC1: 10.1% | PC2: 8.4% | Total (2 PCs): 18.4%<br><br>"
                 "<strong>Top features con mayor contribuci\u00f3n a PC1:</strong><br>"
                 "1. <code>Weekly_GenAI_Hours</code>: 0.451<br>"
                 "2. <code>Major_Category_STEM</code>: 0.438<br>"
                 "3. <code>Perceived_AI_Dependency</code>: 0.419<br>"
                 "4. <code>Primary_Use_Case_Debugging</code>: 0.354<br>"
                 "5. <code>Anxiety_Level_During_Exams</code>: 0.261<br><br>"
                 "<em>Las variables de uso de GenAI y ansiedad explican la mayor varianza del dataset.</em>",
                 icon="📐")

    st.markdown("### Distribuci\u00f3n de Clases (Burnout Risk)")
    if HAY_DATA:
        vc = df_log["Burnout_Risk_Level"].value_counts()
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Distribuci\u00f3n", "Porcentajes"),
                            specs=[[{"type": "pie"}, {"type": "bar"}]])
        fig.add_trace(go.Pie(
            labels=vc.index.tolist(), values=vc.values.tolist(),
            marker_colors=["#22c55e", "#f59e0b", "#ef4444"],
            textinfo="label+percent", hole=0.45,
            textfont=dict(color="#e5e7eb"),
            marker=dict(line=dict(color="#0f172a", width=2))
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=vc.index.tolist(), y=vc.values.tolist(),
            marker_color=["#22c55e", "#f59e0b", "#ef4444"],
            text=[f"{v:,}" for v in vc.values],
            textposition="outside", textfont=dict(color="#e5e7eb")
        ), row=1, col=2)
        fig.update_layout(
            height=350, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#9ca3af", margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig, width='stretch')

    st.markdown("### Estad\u00edsticas Descriptivas")
    with st.expander("Ver estad\u00edsticas detalladas de los 3 datasets", expanded=False):
        st.markdown("**Dataset: Regresi\u00f3n Lineal (escalado)**")
        st.dataframe(df_lr.describe().round(4), width='stretch', height=150)
        st.markdown("**Dataset: \u00c1rbol Decisi\u00f3n (valores originales)**")
        show_cols = numeric_cols + [target_col]
        st.dataframe(df_dt[show_cols].describe().round(3), width='stretch', height=200)

# ═══════════════════════════════════════════════════════
# SECCIÓN: REGRESIÓN LINEAL
# ═══════════════════════════════════════════════════════
elif seccion == "Regresi\u00f3n Lineal":
    st.markdown('<div class="section-header">📈 Regresi\u00f3n Lineal</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Predicci\u00f3n de <code>Post_Semester_GPA</code></div>',
                unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        mcard("R² Score", "0.8948", delta="+0.89 vs baseline")
    with col2:
        mcard("RMSE", "0.1594", unit="en escala [0-4]")
    with col3:
        mcard("R² CV (5-fold)", "0.8940", delta="±0.0022")

    st.markdown("### Resultados del Modelo")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(nice_table({
            "M\u00e9trica": ["R²", "R² Ajustado", "MSE", "RMSE", "Intercepto"],
            "Valor": [0.8948, 0.8946, 0.0254, 0.1594, 3.3488]
        }), unsafe_allow_html=True)

        st.markdown("<br><strong>Validaci\u00f3n Cruzada (5-fold):</strong>", unsafe_allow_html=True)
        st.markdown(nice_table({
            "M\u00e9trica": ["R² medio", "Desviaci\u00f3n est\u00e1ndar"],
            "Valor": [0.8940, 0.0022]
        }), unsafe_allow_html=True)

    with c2:
        st.markdown("<strong>Regularizaci\u00f3n:</strong>", unsafe_allow_html=True)
        st.markdown(nice_table({
            "Modelo": ["Ridge", "Lasso"],
            "R²": [0.8948, 0.8920],
            "Features seleccionadas": ["22/22", "6/22"]
        }), unsafe_allow_html=True)
        st.markdown("<br><em>Lasso selecciona solo 6 features relevantes sin perder mucho rendimiento.</em>",
                    unsafe_allow_html=True)

    st.markdown("### Coeficientes del Modelo")
    coefs_data = {
        "Pre_Semester_GPA": 0.4609, "Traditional_Study_Hours": 0.1251,
        "Year_of_Study_Encoded": 0.0842, "Prompt_Engineering_Skill_Encoded": 0.0613,
        "Major_Category_STEM": 0.0451, "Tool_Diversity": 0.0320,
        "Paid_Subscription_Int": 0.0210, "Major_Category_Medical": 0.0150,
        "Primary_Use_Case_Ideation": 0.0120, "Major_Category_Business": 0.0080,
        "Primary_Use_Case_Direct_Answer_Generation": -0.0400,
        "Anxiety_Level_During_Exams": -0.0650,
        "Perceived_AI_Dependency": -0.0720,
        "Weekly_GenAI_Hours": -0.0890,
    }
    df_coef = pd.DataFrame(list(coefs_data.items()), columns=["Feature", "Coeficiente"])
    df_coef["abs"] = df_coef["Coeficiente"].abs()
    df_coef = df_coef.sort_values("abs", ascending=True)

    colors = ["#ef4444" if v < 0 else "#22c55e" for v in df_coef["Coeficiente"]]
    fig = go.Figure(go.Bar(
        x=df_coef["Coeficiente"], y=df_coef["Feature"],
        orientation="h", marker_color=colors,
        text=[f"{v:+.4f}" for v in df_coef["Coeficiente"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Coeficiente: %{x:.4f}<extra></extra>"
    ))
    fig.add_vline(x=0, line_width=1, line_color="#4b5563")
    fig.update_layout(
        title="Impacto de cada feature en Post_Semester_GPA",
        height=500,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#9ca3af", xaxis_title="Coeficiente",
        yaxis_title="", margin=dict(l=10, r=80, t=40, b=10),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937")
    )
    st.plotly_chart(fig, width='stretch')

    st.markdown("### Interpretaci\u00f3n")
    infobox("Conclusiones del modelo",
             "<strong>1. El GPA previo es el mejor predictor</strong> — Con un coeficiente de +0.46, "
             "el rendimiento acad\u00e9mico anterior explica casi la mitad del GPA final.<br><br>"
             "<strong>2. El estudio tradicional sigue siendo relevante</strong> — Cada hora adicional "
             "de estudio tradicional se asocia con +0.13 en el GPA final.<br><br>"
             "<strong>3. El uso intensivo de GenAI tiene efecto negativo</strong> — M\u00e1s horas de "
             "GenAI se asocian con menor GPA (-0.09), as\u00ed como mayor dependencia percibida "
             "(-0.07) y ansiedad (-0.065).<br><br>"
             "<strong>4. La diversidad de herramientas ayuda</strong> — <code>Tool_Diversity</code> "
             "tiene un efecto positivo leve (+0.03).",
             icon="💡")

# ═══════════════════════════════════════════════════════
# SECCIÓN: REGRESIÓN LOGÍSTICA
# ═══════════════════════════════════════════════════════
elif seccion == "Regresi\u00f3n Log\u00edstica":
    st.markdown('<div class="section-header">🧠 Regresi\u00f3n Log\u00edstica</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Clasificaci\u00f3n de <code>Burnout_Risk_Level</code></div>',
                unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        mcard("Accuracy", "85.98%", delta="baseline: 42.3%")
    with col2:
        mcard("CV Accuracy", "85.23%", delta="5-fold")
    with col3:
        mcard("Tuned Accuracy", "86.04%", delta="GridSearch")

    st.markdown("### Reporte de Clasificaci\u00f3n")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(nice_table({
            "Clase": ["High", "Low", "Medium", "", "Macro Avg", "Weighted Avg"],
            "Precisi\u00f3n": ["0.99", "0.87", "0.84", "", "0.90", "0.86"],
            "Recall": ["0.30", "0.92", "0.88", "", "0.70", "0.86"],
            "F1-Score": ["0.46", "0.89", "0.86", "", "0.74", "0.86"],
            "Soporte": ["631", "4,395", "4,974", "", "10,000", "10,000"]
        }), unsafe_allow_html=True)
    with c2:
        infobox("Hiperpar\u00e1metros \u00d3ptimos",
                 "<code>C:</code> 100<br><code>penalty:</code> l2<br><code>solver:</code> newton-cg<br><br>"
                 "<strong>Distribuci\u00f3n clases:</strong><br>Medium: 42.3%<br>Low: 32.7%<br>High: 25.0%",
                 icon="⚙️")

    st.markdown("### Matriz de Confusi\u00f3n (Test Set)")
    cm = np.array([[189, 132, 310], [34, 4043, 318], [24, 598, 4352]])
    fig = px.imshow(cm, x=["Pred High", "Pred Low", "Pred Medium"],
                    y=["Real High", "Real Low", "Real Medium"],
                    text_auto=True, aspect="auto",
                    color_continuous_scale="Blues",
                    title="Matriz de Confusi\u00f3n - Regresi\u00f3n Log\u00edstica")
    fig.update_layout(
        height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#9ca3af", xaxis_title="Predicci\u00f3n", yaxis_title="Real"
    )
    fig.update_traces(hovertemplate="Real: %{y}<br>Pred: %{x}<br>Valor: %{z}<extra></extra>")
    st.plotly_chart(fig, width='stretch')

    st.markdown("### Features m\u00e1s influyentes por clase")
    c1, c2 = st.columns(2)
    with c1:
        infobox("Clase HIGH (mayor riesgo de burnout)",
                 "<strong>1.</strong> <code>Pre_Semester_GPA</code>: -4.88 "
                 "(menor GPA → mayor riesgo de burnout)<br>"
                 "<strong>2.</strong> <code>Traditional_Study_Hours</code>: -0.79 "
                 "(menos estudio tradicional → mayor riesgo)<br>"
                 "<strong>3.</strong> <code>Year_of_Study_Encoded</code>: -0.48 "
                 "(a\u00f1os iniciales → mayor riesgo)<br>"
                 "<strong>4.</strong> <code>Primary_Use_Case_Direct_Answer</code>: +0.29 "
                 "(usar IA para respuestas directas → mayor riesgo)",
                 icon="🔴")
    with c2:
        infobox("Clase LOW (menor riesgo de burnout)",
                 "<strong>1.</strong> <code>Pre_Semester_GPA</code>: +2.10 "
                 "(mayor GPA → protege contra burnout)<br>"
                 "<strong>2.</strong> <code>Traditional_Study_Hours</code>: +0.95<br>"
                 "<strong>3.</strong> <code>Paid_Subscription_Int</code>: +0.42<br>"
                 "<strong>4.</strong> <code>Prompt_Engineering_Skill</code>: +0.38",
                 icon="🟢")

    st.markdown("### Interpretaci\u00f3n")
    infobox("Conclusiones del modelo",
             "<strong>1. Alto desbalance en la clase High</strong> — Aunque la precisi\u00f3n "
             "es del 99%, el recall es solo del 30%. El modelo identifica correctamente "
             "a los estudiantes de alto riesgo cuando lo hace, pero se los pierde a muchos.<br><br>"
             "<strong>2. El GPA es el factor m\u00e1s protector</strong> — Un GPA alto es el mejor "
             "escudo contra el burnout, con un coeficiente de +2.10 para la clase Low.<br><br>"
             "<strong>3. El uso pasivo de GenAI aumenta el riesgo</strong> — Usar GenAI para "
             "generar respuestas directas (sin an\u00e1lisis cr\u00edtico) se asocia con mayor riesgo "
             "de burnout.",
             icon="💡")

# ═══════════════════════════════════════════════════════
# SECCIÓN: ÁRBOL DE DECISIÓN
# ═══════════════════════════════════════════════════════
elif seccion == "\u00c1rbol de Decisi\u00f3n":
    st.markdown('<div class="section-header">🌳 \u00c1rbol de Decisi\u00f3n</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Predicci\u00f3n de <code>Skill_Retention_Score</code></div>',
                unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        mcard("R² (\u00c1rbol b\u00e1sico)", "0.1938")
    with col2:
        mcard("R² (Tuned)", "0.2060", delta="max_depth=6")
    with col3:
        mcard("R² (Random Forest)", "0.2153", delta="mejor modelo")

    st.markdown("### Comparativa de Modelos")
    st.markdown(nice_table({
        "Modelo": ["\u00c1rbol Decisi\u00f3n (b\u00e1sico)", "\u00c1rbol Tuned (GridSearch)",
                   "Random Forest"],
        "R²": [0.1938, 0.2060, 0.2153],
        "RMSE": [11.92, 11.83, 11.76],
        "MSE": [142.11, 140.03, 138.32],
        "Hiperpar\u00e1metros": [
            "max_depth=4",
            "max_depth=6, min_samples_leaf=20",
            "n_estimators=100"
        ]
    }), unsafe_allow_html=True)

    st.markdown("### Importancia de Features")
    rf_fi = {
        "Prompt_Engineering_Skill_Encoded": 0.413,
        "Weekly_GenAI_Hours": 0.176,
        "Traditional_Study_Hours": 0.106,
        "Primary_Use_Case_Debugging": 0.092,
        "Pre_Semester_GPA": 0.079,
        "Year_of_Study_Encoded": 0.038,
        "Perceived_AI_Dependency": 0.026,
        "Anxiety_Level_During_Exams": 0.022,
        "Tool_Diversity": 0.018,
        "Paid_Subscription_Int": 0.012,
    }
    df_fi = pd.DataFrame(list(rf_fi.items()), columns=["Feature", "Importancia"])
    df_fi = df_fi.sort_values("Importancia")

    fig = go.Figure(go.Bar(
        x=df_fi["Importancia"], y=df_fi["Feature"],
        orientation="h", marker=dict(
            color=df_fi["Importancia"],
            colorscale="Viridis",
            showscale=True, colorbar=dict(
                title="Importancia", thickness=15, len=0.6,
                outlinecolor="#1f2937", outlinewidth=1
            )
        ),
        text=[f"{v:.3f}" for v in df_fi["Importancia"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Importancia: %{x:.3f}<extra></extra>"
    ))
    fig.update_layout(
        title="Feature Importance - Random Forest Regressor",
        height=450,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#9ca3af", xaxis_title="Importancia",
        yaxis_title="", margin=dict(l=10, r=80, t=40, b=10),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937")
    )
    st.plotly_chart(fig, width='stretch')

    st.markdown("### Interpretaci\u00f3n")
    infobox("Conclusiones del modelo",
             "<strong>1. Poder predictivo limitado (R² ~ 0.22)</strong> — La retenci\u00f3n de "
             "habilidades es un fen\u00f3meno complejo que nuestras features actuales solo explican "
             "parcialmente. Factores no capturados (motivaci\u00f3n, calidad de la ense\u00f1anza, "
             "entorno de estudio) probablemente influyen significativamente.<br><br>"
             "<strong>2. Prompt Engineering es clave</strong> — La habilidad para dise\u00f1ar "
             "prompts efectivos es el factor m\u00e1s determinante (0.41). Saber <em>c\u00f3mo</em> "
             "interactuar con la IA importa m\u00e1s que <em>cu\u00e1nto</em> se usa.<br><br>"
             "<strong>3. Random Forest supera al \u00e1rbol simple</strong> — El ensamble "
             "de 100 \u00e1rboles mejora el R² de 0.19 a 0.22, confirmando que la combinaci\u00f3n "
             "de m\u00faltiples modelos reduce el sobreajuste.",
             icon="💡")

# ═══════════════════════════════════════════════════════
# SECCIÓN: CONCLUSIONES
# ═══════════════════════════════════════════════════════
elif seccion == "Conclusiones":
    st.markdown('<div class="section-header">📋 Conclusiones del Proyecto</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Hallazgos, recomendaciones y resumen de resultados</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Hallazgos Principales")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="infobox">
        <h4>📈 Regresi&oacute;n Lineal <span style="color:#34d399;">R²=0.89</span></h4>
        <p>✅ El GPA previo es el mejor predictor (coef: +0.46)<br>
        ⚠️ M&aacute;s horas de GenAI &rarr; menor rendimiento (-0.09)<br>
        ✅ El estudio tradicional sigue siendo relevante (+0.13)<br><br>
        <strong>Conclusi&oacute;n:</strong> El uso intensivo de GenAI sin estudio tradicional
        puede afectar negativamente el rendimiento acad&eacute;mico.</p></div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="infobox">
        <h4>🧠 Regresi&oacute;n Log&iacute;stica <span style="color:#34d399;">Acc=86%</span></h4>
        <p>✅ Clase High: precisi&oacute;n 99%, recall 30%<br>
        ⚠️ Menor GPA y menos estudio &rarr; mayor burnout<br>
        ✅ Usar GenAI para respuestas directas incrementa el riesgo<br><br>
        <strong>Conclusi&oacute;n:</strong> El burnout se asocia con dependencia de IA
        y bajo rendimiento previo.</p></div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="infobox">
        <h4>🌳 &Aacute;rbol Decisi&oacute;n <span style="color:#34d399;">R²=0.22</span></h4>
        <p>✅ Prompt Engineering es la feature m&aacute;s importante (0.41)<br>
        ✅ Weekly GenAI Hours tambi&eacute;n influye (0.18)<br>
        ⚠️ La retenci&oacute;n depende m&aacute;s de <em>c&oacute;mo</em> se usa la IA
        que de <em>cu&aacute;nto</em> se usa<br><br>
        <strong>Conclusi&oacute;n:</strong> Saber interactuar con la IA es clave
        para retener habilidades.</p></div>
        """, unsafe_allow_html=True)

    st.markdown("### Recomendaciones Estrat\u00e9gicas")
    recs = [
        "Fomentar un uso equilibrado de GenAI combinado con m\u00e9todos tradicionales de estudio",
        "Capacitar a los estudiantes en prompt engineering para maximizar la retenci\u00f3n de habilidades",
        "Monitorear se\u00f1ales de burnout en estudiantes con bajo GPA y alta dependencia de IA",
        "Implementar pol\u00edticas institucionales que regulen el uso de GenAI en el aula",
        "Promover la diversidad de herramientas (Tool_Diversity) para un aprendizaje m\u00e1s completo"
    ]
    for i, rec in enumerate(recs, 1):
        st.markdown(
            f'<div class="reccard"><div class="num">{i}</div>'
            f'<div class="txt">{rec}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("### Resumen de M\u00e9tricas")
    summary = pd.DataFrame({
        "Modelo": ["Regresi\u00f3n Lineal", "Regresi\u00f3n Log\u00edstica",
                   "\u00c1rbol Decisi\u00f3n", "Random Forest"],
        "Target": ["Post_Semester_GPA", "Burnout_Risk_Level",
                   "Skill_Retention_Score", "Skill_Retention_Score"],
        "M\u00e9trica Principal": ["R² = 0.8948", "Accuracy = 85.98%",
                              "R² = 0.2060", "R² = 0.2153"],
        "Error": ["RMSE = 0.1594", "CV Accuracy = 85.23%",
                  "RMSE = 11.83", "RMSE = 11.76"],
        "T\u00e9cnica": ["StandardScaler", "StandardScaler",
                    "Sin escalado", "Ensemble (100 trees)"]
    })
    st.table(summary)

    st.markdown("---")
    st.success(
        "Proyecto desarrollado con Python, scikit-learn, Pandas, Matplotlib, "
        "Seaborn y Plotly. Los 6 notebooks Jupyter contienen el an\u00e1lisis "
        "detallado paso a paso con c\u00f3digo reproducible."
    )
