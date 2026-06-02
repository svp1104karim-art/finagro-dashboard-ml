# Impacto de Herramientas GenAI en Estudiantes

Proyecto de Machine Learning para analizar y predecir el efecto del uso de herramientas de
Inteligencia Artificial Generativa en el rendimiento académico, riesgo de burnout y retención
de habilidades de estudiantes universitarios.

## 📋 Descripción

Este proyecto aplica un flujo completo de ciencia de datos (ETL → EDA → Modelado ML) sobre
un dataset de 50,000 estudiantes para responder preguntas clave sobre el impacto de la IA
Generativa en la educación superior.

## 🧬 Pipeline

```
ETL → Preprocesamiento → EDA → Modelos ML
```

## 📂 Estructura del Proyecto

```
notbook/
├── app.py                              # Dashboard Streamlit
├── index.html                          # Página principal HTML
├── requirements.txt                    # Dependencias
├── README.md                           # Este archivo
├── read_docx.py                        # Utilidad lectura docx
│
├── etl_analysis.ipynb                  # Notebook: Proceso ETL
├── preprocessing_notebook.ipynb        # Notebook: Preprocesamiento
├── eda_integrador.ipynb                # Notebook: Análisis Exploratorio
├── linear_regression_model (3).ipynb   # Notebook: Regresión Lineal
├── logistic_regression_model.ipynb     # Notebook: Regresión Logística
└── decision_tree_model.ipynb           # Notebook: Árbol de Decisión

../Scripts/dataset/
├── ai_student_impact_dataset (1).csv   # Dataset original
├── linear_regression_dataset.csv       # Dataset para RL
├── logistic_regression_dataset.csv     # Dataset para RLog
└── decision_tree_dataset.csv           # Dataset para AD
```

## 🎯 Modelos y Resultados

| Modelo | Target | Métrica Principal | Error |
|--------|--------|-------------------|-------|
| **Regresión Lineal** | Post_Semester_GPA | R² = **0.8948** | RMSE = 0.1594 |
| **Regresión Logística** | Burnout_Risk_Level | Accuracy = **85.98%** | CV = 85.23% |
| **Árbol Decisión** | Skill_Retention_Score | R² = **0.2060** | RMSE = 11.83 |
| **Random Forest** | Skill_Retention_Score | R² = **0.2153** | RMSE = 11.76 |

## 🔑 Hallazgos Principales

1. **Regresión Lineal (R²=0.89)**: El GPA previo es el mejor predictor del GPA final.
   Más horas de GenAI se asocian con menor rendimiento.

2. **Regresión Logística (Acc=86%)**: El riesgo de burnout es mayor en estudiantes con
   bajo GPA previo y alta dependencia de IA.

3. **Árbol de Decisión / Random Forest (R²=0.22)**: La habilidad en prompt engineering
   es el factor más importante para retener habilidades.

## 🚀 Cómo Ejecutar

### Dashboard Streamlit
```bash
streamlit run app.py
```

### Notebooks
Abrir los archivos `.ipynb` en Jupyter Notebook o JupyterLab.

## 📦 Dependencias

```
pandas, numpy, scikit-learn, matplotlib, seaborn, plotly, streamlit, pillow
```

## 📄 Licencia

Proyecto académico - Talento Tech · Aprendizaje Inteligente · Encuentro 1
