# Desembolsos de Crédito de Fomento Agropecuario

Proyecto de Machine Learning para analizar y predecir el comportamiento de los desembolsos de crédito de fomento agropecuario en Colombia (2020-2026), utilizando datos oficiales de FINAGRO.

## Descripción

Este proyecto aplica un flujo completo de ciencia de datos (ETL → EDA → Modelado ML) sobre un dataset de **2,926,165 registros** del sistema FINAGRO para predecir el valor del crédito, clasificar créditos nuevos vs renovación, y estimar plazos de financiamiento agropecuario.

## Pipeline

```
ETL → Preprocesamiento → EDA → Modelos ML → Dashboard
```

## Estructura del Proyecto

```
notbook/
├── app.py                                  # Dashboard Streamlit
├── index.html                              # Página principal
├── README.md                               # Documentación
├── requirements.txt                        # Dependencias
├── generate_dashboard.py                   # Script generación de imágenes y modelos
├── fill_docx_desembolsos.py                # Script llenado plantilla DOCX
│
├── Material_1_Proyecto_IA_Talento_Tech.docx  # Plantilla DOCX
│
├── Desembolsos (en Escritorio)/
│   ├── Desembolsos_de_Crédito_de_Fomento_Agropecuario_20260508.csv  # Dataset original (885 MB)
│   ├── assets/images/                        # Visualizaciones generadas
│   ├── models/                               # Modelos entrenados (.pkl)
│   ├── notebooks/                            # Notebooks de análisis
│   └── docs/                                 # Documento diligenciado
```

## Modelos y Resultados

| Modelo | Target | Métrica Principal | Error |
|--------|--------|-------------------|-------|
| **Regresión Lineal** | log(valor_credito) | R² > **0.55** | RMSE ~ 0.75 |
| **Regresión Logística** | nuevo (0/1) | Accuracy > **68%** | CV ≈ 68% |
| **Árbol de Decisión** | plazo (meses) | R² > **0.60** | max_depth=6 |

## Hallazgos Principales

1. **Distribución del crédito**: Log-normal con alta concentración en créditos pequeños (< $10M)
2. **Tendencia temporal**: Crecimiento sostenido de desembolsos entre 2020-2026
3. **Tipo de productor**: Pequeños productores concentran la mayoría de operaciones
4. **Cadenas productivas**: Café, ganadería y agricultura lideran los desembolsos
5. **Género**: Mayoría masculina en la asignación de créditos (~70%)

## Cómo Ejecutar

### Dashboard Streamlit
```bash
streamlit run app.py
```

### Generar Dashboard (imágenes + modelos)
```bash
python generate_dashboard.py
```

### Llenar Documento DOCX
```bash
python fill_docx_desembolsos.py
```

## Datos

- **Fuente**: FINAGRO - Sistema de Información de Desembolsos de Crédito de Fomento Agropecuario
- **Registros**: 2,926,165 (2020-2026)
- **Variables**: 27 columnas (fecha, tipo_cartera, tipo_intermediario, tipo_productor, valor_credito, plazo, etc.)

## Dependencias

```
pandas, numpy, scikit-learn, matplotlib, seaborn, plotly, streamlit, pillow, python-docx, joblib
```

## Autor

**Sebastián Vélez Peláez** — Proyecto académico · Talento Tech · Aprendizaje Inteligente · Encuentro 1
