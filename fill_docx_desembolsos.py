import sys
sys.stdout = open(1, 'w', encoding='utf-8', closefd=False)
from docx import Document
from docx.shared import Pt

import os
SRC = r'C:\Users\USUARIO\Desktop\impacto IA\python-embed\notbook\Material_1_Proyecto_IA_Talento_Tech.docx'
desktop = r'C:\Users\USUARIO\Desktop'
folders = [f for f in os.listdir(desktop) if 'Desembolso' in f and not f.endswith('.rar') and os.path.isdir(os.path.join(desktop, f))]
BASE = os.path.join(desktop, folders[0])
DST = os.path.join(BASE, 'docs', 'Proyecto_IA_Desembolsos_Agropecuarios.docx')
os.makedirs(os.path.join(BASE, 'docs'), exist_ok=True)
print(f"BASE: {BASE}")
print(f"DST: {DST}")

doc = Document(SRC)

def set_cell_text(cell, text):
    for p in cell.paragraphs:
        for run in p.runs:
            run.text = ''
    p = cell.paragraphs[0]
    p.clear()
    run = p.add_run(text)
    run.font.size = Pt(10)

STUDENT_NAME = 'SEBASTIÁN VÉLEZ PELÁEZ'

data = {
    'table_1_problem': 'Analizar el comportamiento de los desembolsos de crédito de fomento agropecuario en Colombia entre 2020 y 2026, identificando patrones de financiamiento, impacto de políticas públicas y factores que determinan el acceso al crédito rural.',
    'table_3_analysis': 'Predecir el valor del crédito desembolsado (log_valor_credito), clasificar si un crédito es nuevo o renovación (nuevo), y predecir el plazo del crédito (plazo) utilizando 27 variables del sistema FINAGRO.',
    'table_4_automatizacion': 'Automatizar el análisis de desembolsos agropecuarios mediante modelos de Machine Learning supervisado, permitiendo a FINAGRO y entidades financieras anticipar tendencias y optimizar la asignación de recursos.',
    'table_6_impactados': 'FINAGRO, bancos comerciales, cooperativas financieras, pequeños y medianos productores agropecuarios, y entidades gubernamentales del sector agrícola colombiano.',
    'table_8_just_sup': 'Variables objetivo claras: valor_credito (continuo), nuevo (binario), plazo (continuo). Datos etiquetados con 2.9M registros históricos de desembolsos reales.',
    'table_10_elimina': 'Elimina la incertidumbre sobre los factores que determinan el monto, plazo y tipo de crédito agropecuario, proporcionando predicciones cuantitativas basadas en datos reales del sistema FINAGRO.',
    'table_11_permite': 'Permite usar Regresión Lineal para valor del crédito, Regresión Logística para clasificación nuevo/renovación y Árboles de Decisión para plazo, todos supervisados con datos históricos etiquetados.',
    'table_12_datos': 'Variables: id_credito, fecha_credito, tipo_cartera, tipo_intermediario, tipo_productor, tipo_persona, sexo, linea_credito, cadena, eslabon_cadena, valor_credito, plazo, periodo_gracia, cuotas, tasa_indexacion, puntos_adicionales, garantia_fag, indicador_lec, valor_subsidio, nuevo',
    'table_12_fuente': 'Dataset oficial: Desembolsos_de_Crédito_de_Fomento_Agropecuario_20260508.csv (2,926,165 registros, 27 columnas, FINAGRO 2020-2026)',
    'table_13_etl': 'EXTRACCIÓN: Dataset crudo desde el sistema FINAGRO en formato CSV con 27 columnas.\nTRANSFORMACIÓN: Limpieza de valores numéricos (eliminación de comas), conversión de tipos de dato, codificación one-hot de variables categóricas (tipo_cartera, tipo_intermediario, tipo_productor, cadena, etc.), estandarización con StandardScaler para modelos lineales.\nLOAD / CARGA: 3 datasets estructurados listos para modelado: regresión lineal (log_valor_credito), regresión logística (nuevo), árbol de decisión (plazo).',
    'table_14_fuentes': 'FINAGRO - Sistema de Información de Desembolsos de Crédito de Fomento Agropecuario. Datos abiertos del sector agropecuario colombiano (2020-2026).',
    'table_15_transform': 'Limpieza de datos (formato numérico con comas)\nTratamiento de valores faltantes (sexo, periodicidad_tasa_indexacion)\nNormalización / escalado (StandardScaler)\nConversión de variables categóricas (one-hot encoding)\nMuestreo estratificado para modelos (200,000 registros)',
    'table_16_desc': 'ETL completo sobre 2.9M registros. 3 datasets preparados: 60 features numéricas codificadas listas para modelado supervisado.',
    'table_17_resultado': '3 datasets estructurados y listos para modelado: regresión lineal (valor crédito), regresión logística (nuevo/renovación), árbol de decisión (plazo).',
    'table_18_eda': 'EDA completo: distribución de valor_credito (log-normal), distribución de plazos, créditos por año (2020-2026), top 10 cadenas productivas, matriz de correlación entre variables numéricas, análisis por tipo de productor y línea de crédito, distribución por género y eslabón de cadena.',
    'table_19_desafios': 'Calidad de datos (valores atípicos en montos extremos), desbalanceo en tipo de intermediario (bancos dominan), codificación de 37 cadenas productivas, valores faltantes en sexo (161K) y periodicidad de tasa (326K).',
    'table_20_factor_datos': 'Calidad y disponibilidad de datos históricos de FINAGRO. Se cuenta con 2.9M registros (2020-2026) con 27 variables, aunque con valores faltantes en sexo y periodicidad de tasa.',
    'table_20_factor_tec': 'Modelos supervisados: Regresión Lineal, Regresión Logística, Árbol de Decisión. Infraestructura: Python, scikit-learn, pandas. Escalabilidad: 200K muestras para entrenamiento.',
    'table_20_factor_neg': 'Impacto en planificación financiera del sector agropecuario. Mejor asignación de recursos de crédito. Reducción de incertidumbre en desembolsos.',
    'table_20_factor_equipo': 'Estudiante: Sebastián Vélez Peláez. Desarrollo de software con enfoque en Machine Learning y ciencia de datos.',
    'table_30_riesgos': 'Riesgo técnico: Medio (3) - Modelos con R² > 0.55 en regresión lineal y accuracy > 68% en logística.\nRiesgo de datos: Bajo (2) - Datos públicos y estructurados de FINAGRO.\nRiesgo de negocio: Medio (3) - Adopción por entidades financieras requiere validación.',
    'table_31_criterios': 'Criterios de evaluación: R² del modelo (>0.55), Accuracy (>68%), Interpretabilidad (Árbol de Decisión visual), Reproducibilidad (random_state=42), Documentación completa.',
}

tables = doc.tables

# Fill team members table (T1)
if len(tables) > 1:
    t1 = tables[1]
    if len(t1.rows) > 0 and len(t1.rows[0].cells) > 0:
        set_cell_text(t1.rows[0].cells[0], f'Integrantes del grupo:\n\n{STUDENT_NAME}')

if len(tables) > 3: set_cell_text(tables[3].rows[0].cells[0], data['table_1_problem'])
if len(tables) > 4: set_cell_text(tables[4].rows[0].cells[0], data['table_3_analysis'])
if len(tables) > 5: set_cell_text(tables[5].rows[0].cells[0], data['table_4_automatizacion'])
if len(tables) > 6: set_cell_text(tables[6].rows[0].cells[0], data['table_6_impactados'])

if len(tables) > 9: set_cell_text(tables[9].rows[0].cells[0], data['table_8_just_sup'])
if len(tables) > 10: set_cell_text(tables[10].rows[0].cells[0], data['table_10_elimina'])
if len(tables) > 11: set_cell_text(tables[11].rows[0].cells[0], data['table_11_permite'])

if len(tables) > 12:
    t12 = tables[12]
    if len(t12.rows) > 2:
        set_cell_text(t12.rows[2].cells[0], data['table_12_datos'])
    if len(t12.rows) > 2 and len(t12.rows[2].cells) > 1:
        set_cell_text(t12.rows[2].cells[1], data['table_12_fuente'])

if len(tables) > 13: set_cell_text(tables[13].rows[0].cells[0], data['table_13_etl'])
if len(tables) > 14: set_cell_text(tables[14].rows[0].cells[0], data['table_14_fuentes'])
if len(tables) > 15: set_cell_text(tables[15].rows[0].cells[0], data['table_15_transform'])
if len(tables) > 16: set_cell_text(tables[16].rows[0].cells[0], data['table_16_desc'])
if len(tables) > 17: set_cell_text(tables[17].rows[0].cells[0], data['table_17_resultado'])
if len(tables) > 18: set_cell_text(tables[18].rows[0].cells[0], data['table_18_eda'])
if len(tables) > 19: set_cell_text(tables[19].rows[0].cells[0], data['table_19_desafios'])

objectives = [
    'Objetivo General: Diseñar e implementar 3 modelos de Machine Learning supervisado para predecir valor del crédito, tipo (nuevo/renovación) y plazo en desembolsos agropecuarios colombianos.',
    'OE1: Entrenar un modelo de Regresión Lineal que prediga log(valor_credito) con R² superior a 0.55 utilizando 60 features del sistema FINAGRO.',
    'OE2: Implementar una Regresión Logística binaria que clasifique créditos como nuevos o renovación con accuracy superior al 68%.',
    'OE3: Desarrollar un Árbol de Decisión que prediga el plazo del crédito (meses) con R² superior a 0.60 y max_depth=6.',
    'OE4: Construir un dashboard interactivo en Streamlit que integre los resultados de los 3 modelos y visualice las métricas clave del sector agropecuario.',
    'OE5: Documentar el proceso completo en un informe técnico que incluya ETL, EDA, modelado y conclusiones para FINAGRO.'
]

for i in range(22, 28):
    idx = i - 22
    if idx < len(objectives) and len(tables) > i:
        set_cell_text(tables[i].rows[0].cells[0], objectives[idx])

# Table 29: Ethical considerations
if len(tables) > 29:
    etica = tables[29]
    if len(etica.rows) > 1:
        set_cell_text(etica.rows[1].cells[2], 'Los datos son públicos y no contienen información personal identificable (solo IDs de crédito).')
        set_cell_text(etica.rows[1].cells[3], 'Sí')
    if len(etica.rows) > 2:
        set_cell_text(etica.rows[2].cells[2], 'Validación cruzada 3-fold y stratified split para mantener proporción de clases. Uso de random_state=42 para reproducibilidad.')
        set_cell_text(etica.rows[2].cells[3], 'Sí')
    if len(etica.rows) > 3:
        set_cell_text(etica.rows[3].cells[2], 'El modelo de Árbol de Decisión es interpretable visualmente (plot_tree). Los coeficientes de regresión lineal son explicables.')
        set_cell_text(etica.rows[3].cells[3], 'Sí')
    if len(etica.rows) > 4:
        set_cell_text(etica.rows[4].cells[2], 'Las predicciones son orientativas para la planificación financiera, no deterministas para la aprobación de créditos.')
        set_cell_text(etica.rows[4].cells[3], 'Sí')
    if len(etica.rows) > 5:
        set_cell_text(etica.rows[5].cells[2], 'Sí: la decisión final de desembolso recae en la entidad financiera. El modelo solo provee información adicional para la toma de decisiones.')
        set_cell_text(etica.rows[5].cells[3], 'Sí')

# Table 20: SMART factores (5x5)
if len(tables) > 20:
    t20 = tables[20]
    if len(t20.rows) > 1:
        factores = [
            ('Datos', data['table_20_factor_datos']),
            ('Tecnología', data['table_20_factor_tec']),
            ('Negocio', data['table_20_factor_neg']),
            ('Equipo', data['table_20_factor_equipo']),
        ]
        for i, (label, text) in enumerate(factores):
            if len(t20.rows) > i + 1 and len(t20.rows[i + 1].cells) > 1:
                set_cell_text(t20.rows[i + 1].cells[0], label)
                set_cell_text(t20.rows[i + 1].cells[1], text)

# Table 30: Risk assessment (Min 0-1)
if len(tables) > 30:
    t30 = tables[30]
    if len(t30.rows) > 0:
        set_cell_text(t30.rows[0].cells[0], data['table_30_riesgos'])

# Table 31: Evaluation criteria
if len(tables) > 31:
    t31 = tables[31]
    if len(t31.rows) > 0:
        set_cell_text(t31.rows[0].cells[0], data['table_31_criterios'])

doc.save(DST)
print(f'Documento guardado en: {DST}')
print('¡Documento diligenciado exitosamente!')
