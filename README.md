# Guía de comandos para cerrar todos los `[PENDIENTE]` del artículo

Base: `LSTM_Optimizado_v2_8.ipynb`. Todo lo nuevo va en celdas al final del notebook
(Secciones 21–27). Los CSV que se generan alimentan `fill_tex.py` (Sección 27), que
reemplaza las celdas `[XX]` del `.tex`.

---

## 0. Entorno (terminal, una sola vez)

```bash
# Entorno limpio
python -m venv .venv && source .venv/bin/activate
pip install "numpy<2" pandas scipy scikit-learn mne tensorflow joblib tqdm matplotlib \
            xgboost imbalanced-learn lime seaborn pydot graphviz

# Rutas (o edítalas en la Sección 0 del notebook)
export CHBMIT_SUMMARY_CSV=/home/gnossienness/Documents/final_csv/dataset_summary.csv
export CHBMIT_OUTPUT_DIR=/home/gnossienness/Documents/JovenInv/Proyecto/output_1

# Correr el notebook como script en background (recomendado para LOPO)
jupyter nbconvert --to script LSTM_Optimizado_v2_8.ipynb
nohup python LSTM_Optimizado_v2_8.py > lopo.log 2>&1 &
tail -f lopo.log
```

Antes de nada, corre la **Sección 20** (checks sintéticos) y verifica que no lance excepciones.

---

## 1. Cachear features de TODOS los pacientes (una vez)

En la Sección 0: `USE_FEATURE_CACHE = True`, `COMPUTE_CONNECTIVITY = False` (si quieres
la versión rápida; ponlo en `True` solo si vas a reportar conectividad).

```python
# Celda nueva: pre-cachear todo (puede correr de noche)
all_patients = sorted(df_window['patient'].unique().tolist())
_ = load_dataset_multi_patient(df_window, all_patients, test_frac=0.0)
print("Cache listo en", FEATURE_CACHE_DIR)
```

Con esto, todos los folds de LOPO, sweeps y baselines leen `.npz` en segundos.

Para la **Tabla de casos incluidos** (`tab:dataset`):

```python
resumen = (df_window.assign(n_sz=df_window['seizure_start_times']
                              .apply(lambda s: len(eval(s)) if isinstance(s, str) and s.startswith('[') else 0))
           .groupby('patient').agg(archivos=('path','count'), crisis=('n_sz','sum')))
resumen.to_csv(os.path.join(OUTPUT_DIR, 'tabla_dataset.csv'))
print(resumen, resumen.sum())
```
(Las horas por paciente: suma de `len(features)*WINDOW_SEC/3600` por archivo; agrégalo
dentro de `_process_one_row` si lo quieres exacto.)

---

## 2. Modo A (chb01) → celdas de las Tablas chb01

Sección 19, Modo A, ya imprime todo lo que falta:

```python
DEBUG_PATIENT = 'chb01'
RUN_DEBUG_SINGLE_PATIENT = True
RUN_SWEEPS = True        # regenera fig6 (dropout) y fig7 (arquitectura)
```

Copia del output:
- `evt_debug['sensitivity_event']`, `n_detected/n_events` → Sensibilidad por evento
- `evt_debug['fpr_per_hour']` → FPR/h
- `lt.mean(), lt.min(), lt.max()` → Tiempo de anticipación
- `ece_debug` → ECE
- `(std_preds > THRESHOLD_UNC).sum() / len(std_preds)` → inciertas

Repite con `DEBUG_PATIENT = 'chb23'` y `'chb07'` para la Tabla de casos ilustrativos.

---

## 3. Sección 21 — Métricas que faltan (AUC‑PR, refractario, Schelter)

```python
from sklearn.metrics import average_precision_score
from scipy.stats import binom

REFRACTORY_SEC = 30   # alarmas dentro de 30 s cuentan como una sola

def apply_refractory(y_pred, t_abs_sec, file_id_seq, refractory_sec=REFRACTORY_SEC):
    '''Deja solo la primera alarma de cada ráfaga (por archivo).'''
    y_out = y_pred.copy()
    for fid in np.unique(file_id_seq):
        idx = np.where(file_id_seq == fid)[0]
        last_alarm = -np.inf
        for i in idx:
            if y_pred[i] == 1:
                if t_abs_sec[i] - last_alarm < refractory_sec:
                    y_out[i] = 0
                else:
                    last_alarm = t_abs_sec[i]
    return y_out

def schelter_critical_sensitivity(fpr_per_hour, sop_sec, n_events, alpha=0.05):
    '''Sensibilidad mínima que un predictor aleatorio con la misma FPR
    NO alcanzaría con prob. 1-alpha (Schelter et al. 2006).'''
    p_rand = 1 - np.exp(-fpr_per_hour * sop_sec / 3600.0)
    k = np.arange(n_events + 1)
    tail = binom.sf(k - 1, n_events, p_rand)          # P(X >= k)
    k_crit = k[tail < alpha].min() if (tail < alpha).any() else n_events + 1
    return k_crit / n_events, p_rand

# Ejemplo sobre el Modo A:
auc_pr = average_precision_score(y_test_pred_seq, mean_preds)
y_pred_ref = apply_refractory(y_pred_all, t_test_seq, fid_test)
evt_ref = event_level_metrics(y_pred_ref, t_test_seq, fid_test,
                              seizure_windows_debug, horizon_sec=PRE_ICTAL_SEC)
s_crit, p_rand = schelter_critical_sensitivity(evt_ref['fpr_per_hour'],
                                               PRE_ICTAL_SEC, evt_ref['n_events'])
print(f"AUC-PR={auc_pr:.3f} | FPR/h(refract)={evt_ref['fpr_per_hour']:.3f} | "
      f"Sens.evento={evt_ref['sensitivity_event']:.2f} | S_crit={s_crit:.2f}")
```

Añade `auc_pr`, `fpr_refract` y `s_crit` al diccionario `row` dentro de `run_lopo_cv`
para que salgan en `lopo_results.csv`.

---

## 4. Sección 22 — Tarea de DETECCIÓN con el mismo pipeline

El notebook v2_8 está escrito para anticipación (ictal se descarta). Para detección
basta un interruptor de etiquetas:

```python
TASK = 'detection'   # o 'prediction'

def relabel_for_task(labels, task=TASK):
    lab = labels.copy()
    if task == 'detection':
        lab[lab == 2] = 1          # ictal -> positivo
        lab[lab == -1] = 0         # zona SPH -> negativo
        lab[(labels == 1)] = 0     # preictal -> negativo
    return lab

# Parchea create_labels_3class para que devuelva la versión de la tarea activa
_orig_create_labels = create_labels_3class
def create_labels_3class(n, starts, ends, **kw):
    return relabel_for_task(_orig_create_labels(n, starts, ends, **kw))
```
Con `TASK='detection'`, `event_level_metrics(..., horizon_sec=...)` mide latencia
en vez de anticipación si le pasas la ventana ictal como "zona objetivo"; lo más
simple: `horizon_sec=0` y calcula la latencia como `first_fire_t - onset` dentro
de `[onset, offset]` (cambia el signo en `lead_times.append`).

Corre el LOPO dos veces: una con `TASK='prediction'` → `lopo_results_pred.csv`,
otra con `TASK='detection'` → `lopo_results_det.csv`.

---

## 5. Sección 23 — Baselines SVM / Árbol / XGBoost en las MISMAS particiones

```python
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, PredefinedSplit

def flatten_sequences(X_seq):
    '''(n, L, F) -> (n, F): usa la última ventana (misma etiqueta) + media temporal.'''
    return np.concatenate([X_seq[:, -1, :], X_seq.mean(axis=1)], axis=1)

def baseline_models(n_pos, n_neg):
    return {
        'svm': SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                   probability=True, random_state=SEED),
        'tree': DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                       class_weight='balanced', random_state=SEED),
        'xgb': XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=n_neg / max(n_pos, 1),
                             eval_metric='aucpr', random_state=SEED, n_jobs=-1),
    }

def run_lopo_baselines(df_window, patients):
    rows = []
    for train_p, held in leave_one_patient_out_splits(patients):
        (Xtr_f, ytr_f, ttr_f, _, _), _ = load_dataset_multi_patient(df_window, train_p, test_frac=0.0)
        _, (Xte_f, yte_f, tte_f, _, szte_f) = load_dataset_multi_patient(df_window, [held], test_frac=1.0)
        Xtr, ytr, _, _ = create_sequences_undersampled(Xtr_f, ytr_f, ttr_f, ratio=UNDERSAMPLE_RATIO)
        Xte, yte, tte, fte = create_sequences_per_file(Xte_f, yte_f, tte_f)
        mask = np.isin(yte, [0, 1]); Xte, yte, tte, fte = Xte[mask], yte[mask], tte[mask], fte[mask]
        scaler = StandardScaler().fit(flatten_sequences(Xtr))
        Ftr, Fte = scaler.transform(flatten_sequences(Xtr)), scaler.transform(flatten_sequences(Xte))
        sw = build_seizure_windows_dict(szte_f)
        for name, m in baseline_models((ytr==1).sum(), (ytr==0).sum()).items():
            m.fit(Ftr, ytr)
            p = m.predict_proba(Fte)[:, 1]
            yp = apply_refractory((p > 0.5).astype(int), tte, fte)
            evt = event_level_metrics(yp, tte, fte, sw, horizon_sec=PRE_ICTAL_SEC)
            rows.append(dict(model=name, held_out_patient=held,
                             auc=roc_auc_score(yte, p), auc_pr=average_precision_score(yte, p),
                             precision=precision_score(yte, yp, zero_division=0),
                             recall=recall_score(yte, yp, zero_division=0),
                             accuracy=accuracy_score(yte, yp),
                             sensitivity_event=evt['sensitivity_event'],
                             fpr_per_hour=evt['fpr_per_hour'],
                             mean_lead_time_sec=np.mean(evt['lead_times_sec']) if evt['lead_times_sec'] else np.nan))
            print(name, held, rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, f'baselines_lopo_{TASK}.csv'), index=False)
    return df

df_base = run_lopo_baselines(df_window, all_patients)
```

Para la partición **intra‑paciente** (Tabla de comparación 80/20) usa el mismo bucle
pero con `load_dataset_multi_patient(df_window, [p], test_frac=0.2)` por paciente.

---

## 6. Sección 24 — Modo B LOPO (3 semillas)

```python
RUN_FULL_LOPO = True
SEEDS = [42, 7, 2024]
dfs = []
for s in SEEDS:
    np.random.seed(s); tf.random.set_seed(s)
    df_s = run_lopo_cv(df_window, all_patients, layer_sizes=[128, 64, 32],
                       dropout_rate=BEST_DROPOUT, epochs=30, batch_size=32)
    df_s['seed'] = s; dfs.append(df_s)
df_lopo = pd.concat(dfs)
df_lopo.to_csv(os.path.join(OUTPUT_DIR, f'lopo_results_{TASK}.csv'), index=False)
df_lopo.groupby('held_out_patient').mean(numeric_only=True).agg(['mean', 'std']).round(3)
```
Si el tiempo no alcanza: 1 semilla para LOPO completo y 3 semillas solo para el modelo
final intra‑paciente, y decláralo en "Análisis estadístico".

---

## 7. Sección 25 — Estadística, ablación, interpretabilidad

```python
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests   # pip install statsmodels

def compare_models(df_lstm, df_base, metric='auc_pr'):
    a = df_lstm.groupby('held_out_patient')[metric].mean()
    pvals, names = [], []
    for name, g in df_base.groupby('model'):
        b = g.set_index('held_out_patient')[metric].reindex(a.index)
        stat, p = wilcoxon(a, b); pvals.append(p); names.append(name)
        z = abs(stat); print(f"LSTM vs {name}: p={p:.4f}  r={z/np.sqrt(len(a)):.2f}")
    print("Holm:", dict(zip(names, multipletests(pvals, method='holm')[1].round(4))))

# Ablación: reduce columnas de features antes de escalar (índices según tu extract_features)
FEATURE_GROUPS = {'amplitud': slice(0, 69), 'temporal': slice(0, 138),
                  'espectral': slice(0, 230), 'completo': slice(0, 276)}
# -> corre Modo A/LOPO con X[..., FEATURE_GROUPS[g]] para cada g y guarda auc_pr, sens_event

# Oclusión por canal (fig13b)
N_CH, F_PER_CH = 23, 12
def channel_occlusion(model, X, y, T=10):
    base = roc_auc_score(y, mc_predict(model, X, T=T)[0]); drops = []
    for ch in range(N_CH):
        Xo = X.copy(); Xo[..., ch*F_PER_CH:(ch+1)*F_PER_CH] = 0
        drops.append(base - roc_auc_score(y, mc_predict(model, Xo, T=T)[0]))
    return np.array(drops)

# LIME (fig13a)
import lime.lime_tabular as lt
Xflat = X_test_pred_seq_s.reshape(len(X_test_pred_seq_s), -1)
explainer = lt.LimeTabularExplainer(X_train_seq_s.reshape(len(X_train_seq_s), -1),
                                    mode='classification', feature_names=[f'f{i}' for i in range(Xflat.shape[1])])
predict_fn = lambda Z: np.c_[1-mc_predict(model, Z.reshape(-1, SEQ_LEN, 276), T=5)[0],
                             mc_predict(model, Z.reshape(-1, SEQ_LEN, 276), T=5)[0]]
i = np.where(y_test_pred_seq == 1)[0][0]
exp = explainer.explain_instance(Xflat[i], predict_fn, num_features=10)
exp.as_pyplot_figure(); plt.savefig(os.path.join(OUTPUT_DIR, 'fig13a_lime.png'), dpi=150)
```

---

## 8. Sección 26 — Figuras

```python
# fig10: arquitectura
tf.keras.utils.plot_model(model, to_file=os.path.join(OUTPUT_DIR,'fig10_lstm_architecture.png'),
                          show_shapes=True, dpi=150)
# fig11: boxplot AUC por paciente y modelo
import seaborn as sns
allres = pd.concat([df_lopo.assign(model='lstm'), df_base])
sns.boxplot(data=allres, x='model', y='auc'); sns.stripplot(data=allres, x='model', y='auc', color='k', size=3)
plt.savefig(os.path.join(OUTPUT_DIR,'fig11_boxplot_auc_por_paciente.png'), dpi=150, bbox_inches='tight')
# fig12: ya la hace plot_lopo_results(df_lopo) -> lopo_results.png
# fig13b: barras de channel_occlusion
```
`fig0_pipeline.png`: hazlo en draw.io con los 7 bloques del pie de figura (no hay código).

---

## 9. Sección 27 — Rellenar el .tex y compilar

`fill_tex.py` (guárdalo junto al .tex):

```python
import pandas as pd, re, sys
OUT = sys.argv[1]            # OUTPUT_DIR
tex = open('articulo_epilepsia_v2_complementado.tex', encoding='utf8').read()

def ms(df, col): return f"{df[col].mean():.3f}$\\pm${df[col].std():.3f}"
pred = pd.read_csv(f'{OUT}/lopo_results_prediction.csv')
det  = pd.read_csv(f'{OUT}/lopo_results_detection.csv')
base = pd.read_csv(f'{OUT}/baselines_lopo_detection.csv')

# Diccionario clave -> valor; las claves las pones tú en el .tex como [XX:auc_lstm_det] etc.
vals = {
  'n_pac': str(det.held_out_patient.nunique()),
  'auc_lstm_det': ms(det, 'auc'), 'aucpr_lstm_det': ms(det, 'auc_pr'),
  'sev_lstm_det': ms(det, 'sensitivity_event'), 'fpr_lstm_det': ms(det, 'fpr_per_hour'),
  'auc_lstm_pred': ms(pred, 'auc'), 'sev_lstm_pred': ms(pred, 'sensitivity_event'),
  'fpr_lstm_pred': ms(pred, 'fpr_per_hour'), 'lead_pred': f"{pred.mean_lead_time_sec.mean():.1f}",
}
for m in ['svm', 'tree', 'xgb']:
    g = base[base.model == m]
    for c in ['auc', 'auc_pr', 'precision', 'recall', 'accuracy', 'sensitivity_event', 'fpr_per_hour']:
        vals[f'{c}_{m}_det'] = ms(g, c)

for k, v in vals.items():
    tex = tex.replace(f'[XX:{k}]', v)
open('articulo_final.tex', 'w', encoding='utf8').write(tex)
print("Sin resolver:", set(re.findall(r'\[XX:?[a-z_]*\]', tex)))
```

Antes de correrlo, renombra en el `.tex` cada `[XX]` a una clave (`[XX:auc_lstm_det]`, …)
para que el script sepa dónde va cada número. Luego:

```bash
python fill_tex.py $CHBMIT_OUTPUT_DIR
# Ocultar notas para el envío
sed -i 's/^\\newcommand{\\rev}.*/\\newcommand{\\rev}[1]{}/; s/^\\newcommand{\\todo}.*/\\newcommand{\\todo}[1]{}/' articulo_final.tex
pdflatex articulo_final.tex && bibtex articulo_final 2>/dev/null; pdflatex articulo_final.tex && pdflatex articulo_final.tex
grep -n "XX" articulo_final.tex        # debe salir vacío
```

---

## Checklist final

| Item pendiente | Sección | Salida |
|---|---|---|
| Tabla casos incluidos | 1 | `tabla_dataset.csv` |
| Celdas chb01 / chb23 / chb07 | 2 + 3 | output Modo A |
| Tabla comparación intra‑paciente | 5 (test_frac=0.2) | `baselines_intra_*.csv` |
| Tablas LOPO (det + pred) | 4 + 5 + 6 | `lopo_results_*.csv`, `baselines_lopo_*.csv` |
| S_crit, AUC‑PR, FPR con refractario | 3 | columnas nuevas en los CSV |
| Wilcoxon + Holm | 7 | consola → párrafo Discusión |
| Ablación | 7 | `ablation.csv` |
| fig10, fig11, fig12, fig13 | 8 | PNG en OUTPUT_DIR |
| fig0 pipeline | 8 | draw.io |
| Verificar refs de la Tabla SOTA | manual | — |
| Permiso figura Shoeb (fig5) | manual | email a autores/ICML |
| Repo + Zenodo DOI | manual | URL |
