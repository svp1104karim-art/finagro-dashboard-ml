import os, sys, warnings
warnings.filterwarnings('ignore')

# Find desembolsos folder on Desktop
d = r'C:\Users\USUARIO\Desktop'
items = [f for f in os.listdir(d) if 'Desembolso' in f and not f.endswith('.rar') and os.path.isdir(os.path.join(d, f))]
BASE = os.path.join(d, items[0]) if items else None
if BASE is None:
    raise FileNotFoundError("No Desembolsos folder found")

csvs = [f for f in os.listdir(BASE) if f.endswith('.csv')]
DATA = os.path.join(BASE, csvs[0]) if csvs else None
if DATA is None:
    raise FileNotFoundError(f"No CSV found in {BASE}")

IMAGES = os.path.join(BASE, 'assets', 'images')
MODELS = os.path.join(BASE, 'models')
NOTES = os.path.join(BASE, 'notebooks')
os.makedirs(IMAGES, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
os.makedirs(NOTES, exist_ok=True)

print(f"BASE: {BASE}")
print(f"DATA: {DATA}")
print(f"IMAGES: {IMAGES}")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestRegressor
import joblib

sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 10, 'figure.dpi': 100})

print("=== CARGANDO DATOS ===")
df = pd.read_csv(DATA, encoding='latin1', low_memory=False)
print(f"Shape: {df.shape}")
print(f"Columnas: {list(df.columns)[:10]}...")

# Limpiar numéricas con comas (string dtype)
for col in ['valor_credito', 'valor_inversion', 'cod_municipio', 'cod_destino', 'valor_subsidio']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(',', '', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')

df['fecha_credito'] = pd.to_datetime(df['fecha_credito'])

print(f"Rango fechas: {df['fecha_credito'].min()} a {df['fecha_credito'].max()}")
print(f"Total: {len(df):,}")
print(f"Valor crédito medio: ${df['valor_credito'].mean():,.0f}")
print(f"Plazo medio: {df['plazo'].mean():.1f} meses")

# ─── GENERAR GRÁFICOS ───
print("\n=== GENERANDO GRÁFICOS ===")
DARK = '#0d1117'

def save_fig(name):
    path = os.path.join(IMAGES, name)
    plt.savefig(path, bbox_inches='tight', facecolor=DARK, dpi=100)
    plt.close()
    print(f"  -> {name}")

# 1. Distribución valor crédito (log)
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
log_val = np.log1p(df['valor_credito'])
sns.histplot(log_val, bins=80, kde=True, color='#58a6ff', ax=ax)
ax.set_xlabel('Log(Valor Crédito)', color='#c9d1d9'); ax.set_ylabel('', color='#c9d1d9')
ax.tick_params(colors='#8b949e')
save_fig('distribucion_valor_credito.png')

# 2. Plazo
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
sns.histplot(df['plazo'], bins=60, kde=True, color='#3fb950', ax=ax)
ax.set_xlabel('Plazo (meses)', color='#c9d1d9'); ax.set_ylabel('', color='#c9d1d9')
ax.tick_params(colors='#8b949e')
save_fig('distribucion_plazo.png')

# 3. Créditos por año
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
year_counts = df['fecha_credito'].dt.year.value_counts().sort_index()
colors_y = ['#58a6ff', '#3fb950', '#d29922', '#f85149', '#a371f7', '#db6d28', '#39d2c0']
bars = ax.bar(year_counts.index.astype(str), year_counts.values, color=colors_y[:len(year_counts)])
ax.set_xlabel('Año', color='#c9d1d9'); ax.set_ylabel('Créditos', color='#c9d1d9')
ax.tick_params(colors='#8b949e')
for b, v in zip(bars, year_counts.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(year_counts.values)*0.01, f'{v:,}', ha='center', va='bottom', fontsize=8, color='#c9d1d9')
save_fig('creditos_por_ano.png')

# 4. Top cadenas
fig, ax = plt.subplots(figsize=(8, 5)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
top = df['cadena'].value_counts().head(10)
colors_t = ['#58a6ff','#3fb950','#d29922','#f85149','#a371f7','#db6d28','#39d2c0','#6c5ce7','#fd79a8','#00cec9']
bars = ax.barh(range(len(top)), top.values, color=colors_t)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, color='#c9d1d9', fontsize=8)
ax.set_xlabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e'); ax.invert_yaxis()
for i, v in enumerate(top.values):
    ax.text(v+max(top.values)*0.005, i, f'{v:,}', va='center', fontsize=7, color='#c9d1d9')
save_fig('top_cadenas.png')

# 5. Tipo cartera
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
tc = df['tipo_cartera'].value_counts()
colors_tc = ['#58a6ff','#3fb950','#d29922']
bars = ax.bar(range(len(tc)), tc.values, color=colors_tc)
ax.set_xticks(range(len(tc))); ax.set_xticklabels(tc.index, color='#c9d1d9')
ax.set_ylabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, tc.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(tc.values)*0.01, f'{v:,}', ha='center', va='bottom', fontsize=8, color='#c9d1d9')
save_fig('tipo_cartera.png')

# 6. Tipo productor
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
tp = df['tipo_productor'].value_counts()
colors_tp = ['#58a6ff','#3fb950','#d29922','#f85149','#a371f7']
bars = ax.bar(range(len(tp)), tp.values, color=colors_tp)
ax.set_xticks(range(len(tp))); ax.set_xticklabels(tp.index, color='#c9d1d9', fontsize=8)
ax.set_ylabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, tp.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(tp.values)*0.01, f'{v:,}', ha='center', va='bottom', fontsize=7, color='#c9d1d9')
save_fig('tipo_productor.png')

# 7. Línea de crédito
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
lc = df['linea_credito'].value_counts()
bars = ax.bar(range(len(lc)), lc.values, color=['#58a6ff','#3fb950','#d29922'])
ax.set_xticks(range(len(lc))); ax.set_xticklabels(lc.index, color='#c9d1d9', fontsize=8)
ax.set_ylabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, lc.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(lc.values)*0.01, f'{v:,}', ha='center', va='bottom', fontsize=8, color='#c9d1d9')
save_fig('linea_credito.png')

# 8. Matriz de correlación
num_df = df[['plazo','periodo_gracia','cuotas','cuotas_capital','puntos_adicionales','garantia_fag','indicador_lec','nuevo','valor_credito']].copy()
num_df.columns = ['Plazo','Periodo_Gracia','Cuotas','Cuotas_Cap','Puntos_Adic','Garantia_FAG','Indicador_LEC','Nuevo','Valor_Credito']
fig, ax = plt.subplots(figsize=(9, 7)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.3f', cmap='RdBu_r', center=0, linewidths=0.5, ax=ax, cbar_kws={'shrink': .8}, annot_kws={'color': '#e6edf3', 'fontsize': 7})
ax.tick_params(colors='#e6edf3')
save_fig('matriz_correlacion.png')

# 9. Valor crédito por productor
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
order = ['Pequeño ppib','Pequeño','Mediano','Grande','No aplica']
order = [o for o in order if o in df['tipo_productor'].unique()]
sns.boxplot(data=df, x='tipo_productor', y='valor_credito', order=order, palette=['#58a6ff','#3fb950','#d29922','#f85149','#a371f7'], ax=ax)
ax.set_yscale('log'); ax.set_xlabel('Tipo Productor', color='#c9d1d9'); ax.set_ylabel('Valor (log)', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
save_fig('credito_por_productor.png')

# 10. Plazo por línea
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
sns.boxplot(data=df, x='linea_credito', y='plazo', palette=['#58a6ff','#3fb950','#d29922'], ax=ax)
ax.set_xlabel('Línea', color='#c9d1d9'); ax.set_ylabel('Plazo (meses)', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
save_fig('plazo_por_linea.png')

# 11. Género
fig, ax = plt.subplots(figsize=(5, 5)); fig.patch.set_facecolor(DARK)
sex_counts = df['sexo'].value_counts()
ax.pie(sex_counts.values, labels=sex_counts.index, autopct='%1.1f%%', colors=['#58a6ff','#f85149'], startangle=90, textprops={'color':'#c9d1d9','fontsize':10})
save_fig('genero.png')

# 12. Eslabón cadena
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
ec = df['eslabon_cadena'].value_counts()
bars = ax.bar(range(len(ec)), ec.values, color=['#58a6ff','#3fb950','#d29922','#f85149'])
ax.set_xticks(range(len(ec))); ax.set_xticklabels(ec.index, color='#c9d1d9', fontsize=8)
ax.set_ylabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, ec.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(ec.values)*0.005, f'{v:,}', ha='center', va='bottom', fontsize=7, color='#c9d1d9')
save_fig('eslabon_cadena.png')

# 13. Tasa indexación
fig, ax = plt.subplots(figsize=(5, 5)); fig.patch.set_facecolor(DARK)
tx = df['tasa_indexacion'].value_counts()
ax.pie(tx.values, labels=tx.index, autopct='%1.1f%%', colors=['#58a6ff','#3fb950','#d29922'], startangle=90, textprops={'color':'#c9d1d9','fontsize':10})
save_fig('tasa_indexacion.png')

# 14. Subsidio
fig, ax = plt.subplots(figsize=(6, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
hs = (df['valor_subsidio']>0).value_counts()
bars = ax.bar(['Sin Subsidio','Con Subsidio'], hs.values, color=['#f85149','#3fb950'])
ax.set_ylabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, hs.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(hs.values)*0.01, f'{v:,} ({v/len(df)*100:.1f}%)', ha='center', va='bottom', fontsize=9, color='#c9d1d9')
save_fig('subsidio.png')

# 15. Nuevo vs renovación
fig, ax = plt.subplots(figsize=(5, 5)); fig.patch.set_facecolor(DARK)
ax.pie([df['nuevo'].value_counts().get(0,0), df['nuevo'].value_counts().get(1,0)], labels=['Renovación','Nuevo'], autopct='%1.1f%%', colors=['#58a6ff','#3fb950'], startangle=90, textprops={'color':'#c9d1d9','fontsize':10})
save_fig('nuevo_vs_renovacion.png')

# 16. Garantía FAG
fig, ax = plt.subplots(figsize=(5, 5)); fig.patch.set_facecolor(DARK)
ax.pie([df['garantia_fag'].value_counts().get(0,0), df['garantia_fag'].value_counts().get(1,0)], labels=['Sin FAG','Con FAG'], autopct='%1.1f%%', colors=['#f85149','#3fb950'], startangle=90, textprops={'color':'#c9d1d9','fontsize':10})
save_fig('garantia_fag.png')

# 17. Indicador LEC
fig, ax = plt.subplots(figsize=(5, 5)); fig.patch.set_facecolor(DARK)
ax.pie([df['indicador_lec'].value_counts().get(0,0), df['indicador_lec'].value_counts().get(1,0)], labels=['Sin LEC','Con LEC'], autopct='%1.1f%%', colors=['#58a6ff','#d29922'], startangle=90, textprops={'color':'#c9d1d9','fontsize':10})
save_fig('indicador_lec.png')

# 18. Intermediario
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
ti = df['tipo_intermediario'].value_counts()
bars = ax.bar(range(len(ti)), ti.values, color=['#58a6ff','#3fb950','#d29922'])
ax.set_xticks(range(len(ti))); ax.set_xticklabels(ti.index, color='#c9d1d9')
ax.set_ylabel('Créditos', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, ti.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(ti.values)*0.01, f'{v:,}', ha='center', va='bottom', fontsize=8, color='#c9d1d9')
save_fig('tipo_intermediario.png')

# 19. Crédito promedio por año
fig, ax = plt.subplots(figsize=(8, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
year_val = df.groupby(df['fecha_credito'].dt.year)['valor_credito'].mean()
bars = ax.bar(year_val.index.astype(str), year_val.values/1e6, color=colors_y[:len(year_val)])
ax.set_xlabel('Año', color='#c9d1d9'); ax.set_ylabel('Valor Promedio (Millones)', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
for b, v in zip(bars, year_val.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(year_val.values)*0.01/1e6, f'${v/1e6:.1f}M', ha='center', va='bottom', fontsize=8, color='#c9d1d9')
save_fig('credito_promedio_por_ano.png')

# ─── PREPARAR DATOS PARA MODELOS ───
print("\n=== PREPARANDO MODELOS ===")
model_df = df.sample(n=200000, random_state=42) if len(df) > 200000 else df.copy()
print(f"Muestra: {len(model_df):,}")

num_features = ['plazo','periodo_gracia','cuotas','cuotas_capital','puntos_adicionales']
cat_cols = ['tipo_cartera','tipo_intermediario','tipo_productor','tipo_persona','sexo','linea_credito','cadena','eslabon_cadena','tasa_indexacion']

model_data = model_df[num_features + cat_cols].copy()
model_data['log_valor_credito'] = np.log1p(model_df['valor_credito'])
model_data['garantia_fag'] = model_df['garantia_fag']
model_data['nuevo'] = model_df['nuevo']
model_data['indicador_lec'] = model_df['indicador_lec']
model_data = pd.get_dummies(model_data, columns=cat_cols, drop_first=True).fillna(0)

print(f"Features totales: {model_data.shape[1]}")

# ─── MODELO 1: REGRESIÓN LINEAL ───
print("\n--- REGRESIÓN LINEAL ---")
y_lr = model_data['log_valor_credito']
X_lr = model_data.drop(columns=['log_valor_credito','nuevo','indicador_lec','garantia_fag'])
X_lr_tr, X_lr_te, y_lr_tr, y_lr_te = train_test_split(X_lr, y_lr, test_size=0.2, random_state=42)
sclr = StandardScaler().fit(X_lr_tr)
X_lr_tr_s = sclr.transform(X_lr_tr); X_lr_te_s = sclr.transform(X_lr_te)
lr = LinearRegression().fit(X_lr_tr_s, y_lr_tr)
y_lr_p = lr.predict(X_lr_te_s)
lr_r2 = r2_score(y_lr_te, y_lr_p)
lr_rmse = np.sqrt(mean_squared_error(y_lr_te, y_lr_p))
lr_cv = cross_val_score(lr, X_lr_tr_s, y_lr_tr, cv=3, scoring='r2')
print(f"R²: {lr_r2:.4f}, RMSE: {lr_rmse:.4f}, CV R²: {lr_cv.mean():.4f}")
joblib.dump(lr, os.path.join(MODELS, 'linear_regression_model.pkl'))
joblib.dump(sclr, os.path.join(MODELS, 'scaler_lr.pkl'))

# TOP features
lr_idx = np.argsort(np.abs(lr.coef_))[-10:]
lr_top = [(X_lr.columns[i], lr.coef_[i]) for i in lr_idx[::-1]]
print("Top features LR:")
for f, c in lr_top: print(f"  {f}: {c:.4f}")

# Plot predictions
fig, ax = plt.subplots(figsize=(7, 5)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
ax.scatter(y_lr_te[:3000], y_lr_p[:3000], alpha=.3, c='#58a6ff', s=8)
m, M = min(y_lr_te.min(), y_lr_p.min()), max(y_lr_te.max(), y_lr_p.max())
ax.plot([m, M], [m, M], '--', c='#3fb950', lw=1)
ax.set_xlabel('Real', color='#c9d1d9'); ax.set_ylabel('Predicho', color='#c9d1d9')
ax.tick_params(colors='#8b949e')
ax.text(.05, .95, f'R² = {lr_r2:.4f}\nRMSE = {lr_rmse:.4f}', transform=ax.transAxes, fontsize=10, color='#c9d1d9', va='top', bbox=dict(boxstyle='round', facecolor='#161b22', edgecolor='#30363d'))
save_fig('regresion_lineal_pred.png')

# residuals
fig, ax = plt.subplots(figsize=(7, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
res = y_lr_te[:5000] - y_lr_p[:5000]
sns.histplot(res, bins=50, kde=True, color='#58a6ff', ax=ax)
ax.set_xlabel('Residuos', color='#c9d1d9'); ax.set_ylabel('', color='#c9d1d9'); ax.tick_params(colors='#8b949e')
save_fig('residuos_lineal.png')

# ─── MODELO 2: REGRESIÓN LOGÍSTICA ───
print("\n--- REGRESIÓN LOGÍSTICA ---")
y_log = model_data['nuevo']
X_log = model_data.drop(columns=['log_valor_credito','nuevo','indicador_lec','garantia_fag'])
X_log_tr, X_log_te, y_log_tr, y_log_te = train_test_split(X_log, y_log, test_size=0.2, random_state=42, stratify=y_log)
sclg = StandardScaler().fit(X_log_tr)
X_log_tr_s = sclg.transform(X_log_tr); X_log_te_s = sclg.transform(X_log_te)
logr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced').fit(X_log_tr_s, y_log_tr)
y_log_p = logr.predict(X_log_te_s)
log_acc = accuracy_score(y_log_te, y_log_p)
log_cv = cross_val_score(logr, X_log_tr_s, y_log_tr, cv=3, scoring='accuracy')
print(f"Accuracy: {log_acc:.4f}, CV: {log_cv.mean():.4f}")
print(classification_report(y_log_te, y_log_p, target_names=['Renovación','Nuevo']))
# GridSearch
gs = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'), {'C':[.1,1,10],'solver':['lbfgs','liblinear']}, cv=3, scoring='accuracy', n_jobs=-1).fit(X_log_tr_s, y_log_tr)
print(f"GridSearch: {gs.best_params_} -> {gs.best_score_:.4f}")
log_gs_acc = accuracy_score(y_log_te, gs.predict(X_log_te_s))
print(f"GS Test Acc: {log_gs_acc:.4f}")
joblib.dump(gs.best_estimator_, os.path.join(MODELS, 'logistic_regression_model.pkl'))
joblib.dump(sclg, os.path.join(MODELS, 'scaler_log.pkl'))

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
cm = confusion_matrix(y_log_te, y_log_p)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=['Renovación','Nuevo'], yticklabels=['Renovación','Nuevo'], annot_kws={'color':'#e6edf3'})
ax.set_xlabel('Predicho', color='#c9d1d9'); ax.set_ylabel('Real', color='#c9d1d9'); ax.tick_params(colors='#e6edf3')
save_fig('confusion_logistica.png')

# ─── MODELO 3: ÁRBOL DE DECISIÓN ───
print("\n--- ÁRBOL DE DECISIÓN ---")
y_dt = model_data['plazo']
X_dt = model_data.drop(columns=['log_valor_credito','nuevo','indicador_lec','garantia_fag','plazo','periodo_gracia','cuotas','cuotas_capital'])
X_dt_tr, X_dt_te, y_dt_tr, y_dt_te = train_test_split(X_dt, y_dt, test_size=0.2, random_state=42)
dt = DecisionTreeRegressor(max_depth=4, min_samples_leaf=50, random_state=42).fit(X_dt_tr, y_dt_tr)
y_dt_p = dt.predict(X_dt_te)
dt_r2 = r2_score(y_dt_te, y_dt_p)
dt_rmse = np.sqrt(mean_squared_error(y_dt_te, y_dt_p))
dt_cv = cross_val_score(dt, X_dt_tr, y_dt_tr, cv=3, scoring='r2')
print(f"R²: {dt_r2:.4f}, RMSE: {dt_rmse:.2f}, CV R²: {dt_cv.mean():.4f}")
# GridSearch
gs_dt = GridSearchCV(DecisionTreeRegressor(random_state=42), {'max_depth':[3,4,5,6],'min_samples_leaf':[30,50,100]}, cv=3, scoring='r2', n_jobs=-1).fit(X_dt_tr, y_dt_tr)
print(f"GridSearch: {gs_dt.best_params_} -> {gs_dt.best_score_:.4f}")
dt_tuned = gs_dt.best_estimator_
dt_tuned_r2 = r2_score(y_dt_te, dt_tuned.predict(X_dt_te))
print(f"Tuned R²: {dt_tuned_r2:.4f}")
joblib.dump(dt_tuned, os.path.join(MODELS, 'decision_tree_model.pkl'))

# Tree plot
fig, ax = plt.subplots(figsize=(18, 10)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
plot_tree(dt_tuned, feature_names=list(X_dt.columns), filled=True, rounded=True, fontsize=7, ax=ax, precision=1)
save_fig('arbol_decision.png')

# DT predictions
fig, ax = plt.subplots(figsize=(7, 5)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
ax.scatter(y_dt_te[:3000], dt_tuned.predict(X_dt_te[:3000]), alpha=.3, c='#3fb950', s=8)
m, M = min(y_dt_te.min(), dt_tuned.predict(X_dt_te).min()), max(y_dt_te.max(), dt_tuned.predict(X_dt_te).max())
ax.plot([m, M], [m, M], '--', c='#58a6ff', lw=1)
ax.set_xlabel('Real (meses)', color='#c9d1d9'); ax.set_ylabel('Predicho (meses)', color='#c9d1d9')
ax.tick_params(colors='#8b949e')
ax.text(.05, .95, f'R² = {dt_tuned_r2:.4f}\nRMSE = {dt_rmse:.2f}', transform=ax.transAxes, fontsize=10, color='#c9d1d9', va='top', bbox=dict(boxstyle='round', facecolor='#161b22', edgecolor='#30363d'))
save_fig('arbol_pred.png')

# RF comparison
rf = RandomForestRegressor(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1).fit(X_dt_tr, y_dt_tr)
rf_r2 = r2_score(y_dt_te, rf.predict(X_dt_te))
print(f"Random Forest R²: {rf_r2:.4f}")
joblib.dump(rf, os.path.join(MODELS, 'random_forest_model.pkl'))

# Feature importance
imp = pd.DataFrame({'feature': X_dt.columns, 'importance': dt_tuned.feature_importances_}).sort_values('importance', ascending=False)
print("\nTop features (Árbol):")
print(imp.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4)); fig.patch.set_facecolor(DARK); ax.set_facecolor(DARK)
top_imp = imp.head(10)
bars = ax.barh(range(len(top_imp)), top_imp['importance'].values, color=['#58a6ff','#3fb950','#d29922','#f85149','#a371f7'])
ax.set_yticks(range(len(top_imp))); ax.set_yticklabels(top_imp['feature'].values, color='#c9d1d9', fontsize=8)
ax.set_xlabel('Importancia', color='#c9d1d9'); ax.tick_params(colors='#8b949e'); ax.invert_yaxis()
save_fig('feature_importance.png')

print("\n=== MÉTRICAS FINALES ===")
print(f"LR R²={lr_r2:.4f} RMSE={lr_rmse:.4f} CV={lr_cv.mean():.4f}")
print(f"LogR Acc={log_acc:.4f} CV={log_cv.mean():.4f} GS={log_gs_acc:.4f}")
print(f"DT R²={dt_r2:.4f} Tuned={dt_tuned_r2:.4f} RMSE={dt_rmse:.2f} RF={rf_r2:.4f}")
print(f"\nImágenes generadas en: {IMAGES}")
