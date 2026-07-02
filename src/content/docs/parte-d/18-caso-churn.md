---
title: "18 · Caso integrador: predecir churn de principio a fin"
kicker: "Parte D · Complementos y cierre"
chapterMeta: "5 figuras · 2 ejercicios"
---


Todo el documento en un solo proyecto realista: datos mixtos (numéricos + categóricos), exploración, pipeline sin fugas, comparación de modelos con validación cruzada, búsqueda de hiperparámetros y una evaluación final honesta. El objetivo: predecir qué clientes cancelarán el servicio (churn).

Antes de tocar una sola línea de código conviene situar el caso en el mapa grande. Un proyecto de ML en una empresa no empieza en `fit()` ni termina en `predict()`: Huyen describe el ciclo de vida como un proceso **iterativo de seis pasos** — (1) definición del alcance del proyecto (*project scoping*), (2) ingeniería de datos, (3) desarrollo del modelo, (4) despliegue, (5) monitoreo y aprendizaje continuo, y (6) análisis de negocio que realimenta el paso 1 (Huyen, cap. 2). Las notas de esta sección cubren los pasos 1–3 con todo detalle y la evaluación honesta del paso 3; al final de 18.4 completaremos el círculo con los pasos 4 y 5 (despliegue, monitoreo) y la pregunta de negocio que cierra el 6.

¿Y por qué churn? Porque es uno de los problemas de ML más demandados en la industria: la mayoría de los negocios por suscripción (telecomunicaciones, streaming, SaaS, banca) viven de retener clientes, y retener suele ser mucho más barato que captar. Pero ojo con el framing: "los clientes se nos van" es un problema de negocio, **no** un problema de ML. Un problema de ML queda definido por tres componentes: las **entradas** (las features de cada cliente), las **salidas** (¿cancelará o no?) y la **función objetivo** que guía el aprendizaje (Huyen, cap. 2). Nuestro caso es, con ese vocabulario, una **clasificación binaria**: entrada = perfil del cliente (antigüedad, cargo, tickets, plan, región), salida = probabilidad de churn, objetivo = minimizar la discrepancia entre predicción y realidad — que luego traduciremos a euros.

:::note[CONCEPTO CLAVE]
Un problema de ML se define por entradas, salidas y función objetivo; ninguna de las tres viene dada en la petición de negocio ("reduzcamos las cancelaciones") y traducirla bien es trabajo del ML engineer (Huyen, cap. 2). Además, a la empresa no le importa el F1: le importan las **métricas de negocio** (ingresos retenidos, coste de campañas). Un patrón típico de proyectos de ML que mueren jóvenes es el del data scientist obsesionado con subir el F1 de 0.64 a 0.65 mientras nadie sabe cuántos euros vale esa subida. En todo este caso tendremos las dos contabilidades a la vista: la métrica de ML (F1) y la de negocio (coste de retención vs coste de pérdida).
:::

## 18.1 · Los datos y la exploración mínima viable

Generamos un dataset sintético de 1 200 clientes con un proceso conocido. Esta decisión pedagógica es oro: como **nosotros** escribimos las reglas que producen el churn, al final podremos verificar si el modelo las redescubre — algo imposible con datos reales, donde nunca conocemos el mecanismo verdadero.

```python
rng = np.random.default_rng(SEMILLA)
n = 1200
clientes = pd.DataFrame({
    "antiguedad_meses": rng.integers(1, 72, n),
    "cargo_mensual":    rng.normal(65, 22, n).clip(15, 130).round(1),
    "tickets_soporte":  rng.poisson(1.1, n),
    "plan":   rng.choice(["básico", "estándar", "premium"], n, p=[.45, .35, .2]),
    "region": rng.choice(["norte", "centro", "sur"], n)})
# El churn depende (con ruido) de: poca antigüedad, cargo alto, muchos tickets,
# plan básico. Así sabemos qué DEBERÍA descubrir el modelo.
z = (-0.045 * clientes.antiguedad_meses + 0.022 * clientes.cargo_mensual
     + 0.55 * clientes.tickets_soporte
     + clientes.plan.map({"básico": .9, "estándar": .1, "premium": -.7})
     - 1.1 + rng.normal(0, .6, n))
clientes["churn"] = (1/(1 + np.exp(-z)) > rng.random(n)).astype(int)
print(clientes.head(4).to_string())
print(f"\ntasa de churn: {clientes.churn.mean():.1%}  (desbalanceado -> F1, no accuracy)")
print("\npromedios por grupo (primer vistazo a las señales):")
print(clientes.groupby("churn")[["antiguedad_meses", "cargo_mensual",
                                 "tickets_soporte"]].mean().round(1))
```

**Salida**

```text
   antiguedad_meses  cargo_mensual  tickets_soporte      plan  region  churn
0                 7           92.5                1    básico   norte      1
1                55           59.4                1  estándar   norte      0
2                47           73.0                1    básico  centro      0
3                32           15.0                2   premium  centro      0

tasa de churn: 41.8%  (desbalanceado -> F1, no accuracy)

promedios por grupo (primer vistazo a las señales):
       antiguedad_meses  cargo_mensual  tickets_soporte
churn                                                  
0                  42.2           62.1              0.9
1                  28.1           66.8              1.3
```

Desmenucemos el generador, porque es un modelo logístico de manual escrito al revés. La variable $z_i$ es una **puntuación lineal** (un *logit*): combinación ponderada de las features más un término de ruido gaussiano. La sigmoide la convierte en probabilidad,

$$p_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}},$$

y la comparación `p > rng.random(n)` genera la etiqueta como una variable de Bernoulli: cada cliente cancela con probabilidad $p_i$. Es decir, el churn **no es determinista**: dos clientes idénticos pueden tomar decisiones distintas. Eso pone un techo a cualquier modelo — ni el clasificador perfecto puede superar el ruido intrínseco del proceso (el llamado error de Bayes). Guarda esta idea para 18.4: un F1 de 0.58 puede parecer pobre, pero contra un proceso ruidoso es lo que hay.

El `groupby` que cierra el bloque es la **exploración mínima viable**: comparar los promedios de cada feature numérica condicionando por la clase. Es el patrón *split-apply-combine* — partir los datos por grupos, aplicar una agregación a cada uno, combinar los resultados — que Hadley Wickham bautizó y que pandas implementa con `groupby` (McKinney, cap. 10). La lectura: los que se van llevan 28 meses frente a 42, pagan algo más y abren más tickets. Las tres señales que plantamos asoman ya en una tabla de dos filas.

Dos avisos sobre la tasa del 41.8%. Primero, justifica la decisión metodológica anotada en el propio código: con clases desbalanceadas la accuracy engaña (un modelo que dijera "nadie cancela" acertaría el 58% sin aprender nada), así que la métrica de trabajo será **F1**, la media armónica de precision y recall sobre la clase minoritaria. Segundo, en la vida real el desbalance suele ser mucho más severo: el churn es uno de los ejemplos canónicos de **class imbalance** en la industria — la mayoría de tus clientes no está planeando cancelar; si lo estuviera, tu negocio tendría problemas más graves que el algoritmo (Huyen, cap. 4). Huyen da tres razones por las que el desbalance complica el aprendizaje: hay poca señal de la clase minoritaria; el modelo puede atascarse en la heurística trivial de predecir siempre la mayoritaria (que el descenso de gradiente tarda en abandonar porque cualquier desviación pequeña empeora la pérdida); y los **costes de error son asimétricos** — perder un cliente real (falso negativo) cuesta mucho más que enviar una oferta innecesaria (falso positivo). Esa asimetría reaparecerá al elegir el umbral en 18.4.

:::tip[NIVEL EXPERTO]
En este dataset la etiqueta nos la regala el generador, pero en producción definir "churn" es un problema en sí mismo. ¿Es churn cancelar el contrato, o llevar 30 días sin actividad? ¿Con qué ventana? El churn es una tarea con **etiquetas naturales** — el comportamiento del cliente acaba revelando la verdad sin anotadores humanos — pero con un **feedback loop largo**: entre que el modelo predice y la realidad confirma pueden pasar semanas o meses (Huyen, cap. 4). Eso condiciona todo lo que viene después: la evaluación en producción llega con retraso, y elegir la ventana de etiquetado es un trade-off entre rapidez (detectar pronto que el modelo falla) y precisión (no etiquetar prematuramente como "se queda" a quien cancelará la semana que viene).
:::

```python
fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.8))
for ax, col in zip(axes, ["antiguedad_meses", "cargo_mensual", "tickets_soporte"]):
    ax.hist(clientes.loc[clientes.churn == 0, col], bins=20, alpha=.6,
            color=AZUL, density=True, label="se queda")
    ax.hist(clientes.loc[clientes.churn == 1, col], bins=20, alpha=.6,
            color=ROJO, density=True, label="churn")
    ax.set_title(col, fontsize=9)
axes[0].legend(fontsize=8)
plt.suptitle("EDA: ¿las distribuciones se separan por clase?", y=1.04,
             weight="bold", fontsize=10)
plt.tight_layout(); plt.show()
print(pd.crosstab(clientes.plan, clientes.churn, normalize="index")
        .round(2).rename(columns={0: "se queda", 1: "churn"}).to_string())
```

**Salida**

```text
churn     se queda  churn
plan                     
básico        0.46   0.54
estándar      0.67   0.33
premium       0.74   0.26
```

![Histogramas de las tres features numéricas separados por clase](../../../assets/figuras/fig_p095.png)

*Figura 18.1 — EDA con histogramas superpuestos por clase (azul = se queda, rojo = churn) para antigüedad, cargo mensual y tickets de soporte. Se aprecia que los churners se concentran en antigüedades bajas, cargos algo mayores y más tickets — las tres señales plantadas en el generador.*

Los histogramas superpuestos con `density=True` responden a la pregunta correcta del EDA de clasificación: **¿se separan las distribuciones por clase?** No buscamos separación perfecta (no la habrá: el proceso es ruidoso), sino desplazamientos visibles que anticipen qué features tendrán poder predictivo. Para la parte categórica, `pd.crosstab` es la herramienta natural: una **tabla de contingencia**, el caso particular de tabla pivote que calcula frecuencias por grupo (McKinney, cap. 10). El argumento `normalize="index"` convierte los conteos en proporciones por fila, es decir, en la tasa de churn **condicionada al plan** — exactamente lo que queremos comparar: 54% en básico, 33% en estándar, 26% en premium. Un gradiente monótono y limpio, coherente con los pesos $+0.9 / +0.1 / -0.7$ del generador. (Si quisieras además los totales por fila y columna, `crosstab` acepta `margins=True`.)

```python
num_eda = clientes[["antiguedad_meses", "cargo_mensual", "tickets_soporte",
                    "churn"]]
C = num_eda.corr()
fig, ax = plt.subplots(figsize=(4.8, 3.4))
im = ax.imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(4), C.columns, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(4), C.columns, fontsize=8)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center",
                fontsize=8, color="white" if abs(C.iloc[i, j]) > .5 else "#1a2433")
ax.set_title("Correlaciones (numéricas + target)"); ax.grid(False)
fig.colorbar(im, ax=ax, shrink=.8)
plt.tight_layout(); plt.show()
print("antigüedad correlaciona NEGATIVO con churn; tickets y cargo, positivo —")
print("coherente con el EDA de arriba y con lo que el modelo deberá aprender.")
```

**Salida**

```text
antigüedad correlaciona NEGATIVO con churn; tickets y cargo, positivo —
coherente con el EDA de arriba y con lo que el modelo deberá aprender.
```

![Matriz de correlaciones entre las features numéricas y el target](../../../assets/figuras/fig_p096.png)

*Figura 18.2 — Mapa de calor de correlaciones entre las tres features numéricas y el churn: antigüedad correlaciona negativo con el target (−0.34), tickets (+0.19) y cargo (+0.10) positivo, y las features apenas correlacionan entre sí — señales moderadas y coherentes con el generador, sin banderas rojas de leakage.*

Matiz técnico que conviene saber leer: `corr()` calcula correlaciones de Pearson, que miden relación **lineal**; cuando una de las variables es binaria (el target), el coeficiente resultante es la correlación punto-biserial — válida como señal de dirección y magnitud aproximada, pero ciega a relaciones no monótonas. Por eso la correlación complementa los histogramas, no los sustituye. Y un uso profesional inesperado de esta matriz: una correlación **sospechosamente alta** entre una feature y el target es la primera bandera roja de data leakage — si una columna "predice demasiado bien", pregúntate cómo se generó y si esa información existirá en el momento de predecir (Huyen, cap. 5). Aquí las correlaciones son moderadas y explicables por el generador: todo en orden.

:::caution[ERROR TÍPICO]
Hacer todo el EDA sobre el dataset completo —como aquí— es inofensivo con datos sintéticos; en un proyecto real, separa el test incluso antes del EDA (ver §5).
:::

## 18.2 · El pipeline mixto: ColumnTransformer

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
num_cols = ["antiguedad_meses", "cargo_mensual", "tickets_soporte"]
cat_cols = ["plan", "region"]
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
X_ch = clientes[num_cols + cat_cols]
y_ch = clientes.churn.values
Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(
    X_ch, y_ch, test_size=.25, stratify=y_ch, random_state=SEMILLA)
print("train:", Xtr_c.shape, "| test:", Xte_c.shape,
      "| el test queda guardado hasta 18.4")
```

**Salida**

```text
train: (900, 5) | test: (300, 5) | el test queda guardado hasta 18.4
```

:::note[CONCEPTO CLAVE]
`ColumnTransformer` aplica el preprocesamiento correcto a cada tipo de columna dentro del pipeline: escala los números, codifica las categorías (one-hot) y todo se reajusta solo con el train de cada fold. Es la versión industrial de las lecciones de las secciones 3 y 5 — y `handle_unknown='ignore'` evita el crash cuando producción trae una categoría nunca vista. Ese parámetro, que parece un detalle, es en realidad la primera defensa contra un tipo de cambio de distribución que Huyen llama *feature change*: el conjunto de valores posibles de una feature cambia con el tiempo — mañana marketing lanza el plan "familiar" y tu modelo no puede permitirse explotar (Huyen, cap. 8). Con `ignore`, la categoría nueva se codifica como todo ceros: el modelo predice sin esa información en lugar de tirar el servicio.
:::

Merece la pena detenerse en **por qué** el pipeline es el héroe silencioso de este caso. La fuga de datos es peligrosa precisamente porque hace que el modelo brille en evaluación y fracase en producción, y suele ser no-obvia (Huyen, cap. 5). De la taxonomía de causas, dos amenazan de forma directa a un churn real: el **split aleatorio de datos temporales** — aquí el generador no tiene eje temporal, pero con datos reales el split debería ser por tiempo (el ERROR TÍPICO de abajo) — y el ***group leakage*** — aquí cada fila es un cliente único; con históricos mensuales por cliente habría que separar por cliente, no por fila. La taxonomía completa de las seis causas y los métodos de detección, en §5. Y la regla de oro que las notas convierten en estructura del documento: **cada mirada al test que no sea el informe final es una fuga potencial** — de ahí el "el test queda guardado hasta 18.4" del print.

El `stratify=y_ch` del split también trabaja para la honestidad: garantiza que train y test conservan la misma tasa de churn (41.8%), de modo que la evaluación final no esté sesgada por un reparto desafortunado de la clase minoritaria.

:::caution[ERROR TÍPICO]
En un churn real, el split aleatorio sería cuestionable: los datos de clientes están correlacionados en el tiempo, y la práctica correcta es separar por tiempo — entrenar con los primeros meses, evaluar con los últimos (ver §5).
:::

Un último apunte de feature engineering: la tentación natural tras el EDA es fabricar más features (ratios, interacciones, agregados). Más features tienden a mejorar el modelo, pero cada una añade superficie para fugas, riesgo de overfitting, memoria y latencia en producción, y deuda técnica — features inútiles que alguien tendrá que mantener cuando cambie el pipeline de datos (Huyen, cap. 5). La disciplina del caso — cinco features justificadas por el dominio — es una elección, no una limitación.

## 18.3 · Comparar modelos y afinar el ganador

```python
candidatos = {
    "logística": LogisticRegression(max_iter=1000),
    "random forest": RandomForestClassifier(n_estimators=200,
                                            random_state=SEMILLA),
    "grad. boosting": GradientBoostingClassifier(random_state=SEMILLA)}
resultados = {}
for nombre, m in candidatos.items():
    pipe_m = Pipeline([("prep", prep), ("modelo", m)])
    s = cross_val_score(pipe_m, Xtr_c, ytr_c, scoring="f1",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
    resultados[nombre] = s
    print(f"{nombre:15s}: F1 = {s.mean():.3f} ± {s.std():.3f}")
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh(list(resultados), [s.mean() for s in resultados.values()],
        xerr=[s.std() for s in resultados.values()], color=AZUL, alpha=.85)
ax.set(title="Comparación con la MISMA validación cruzada", xlabel="F1 (5 folds)")
plt.tight_layout(); plt.show()
```

**Salida**

```text
logística      : F1 = 0.648 ± 0.042
random forest  : F1 = 0.609 ± 0.060
grad. boosting : F1 = 0.617 ± 0.037
```

![Comparación de los tres modelos con la misma validación cruzada](../../../assets/figuras/fig_p097.png)

*Figura 18.3 — Barras horizontales con el F1 medio de 5 folds y su desviación típica como barra de error para los tres candidatos. La logística encabeza la comparación (≈0.65) por delante de gradient boosting y random forest, y las barras de error se solapan — diferencias pequeñas que solo una comparación en condiciones idénticas hace legibles.*

La selección de candidatos no es caprichosa: una **regresión logística** como modelo simple de referencia, un **random forest** como ensamble de bagging y un **gradient boosting** como ensamble secuencial — tres familias distintas comparadas bajo condiciones idénticas: mismo pipeline, mismos folds (la misma `StratifiedKFold` con la misma semilla), misma métrica. Esa igualdad de condiciones es más importante de lo que parece: Huyen advierte que buena parte de las comparaciones de modelos están sesgadas por el factor humano — quien tiene un favorito le dedica más experimentos y "su" arquitectura acaba ganando; comparar bajo configuraciones equiparables es la única defensa (Huyen, cap. 6).

Y el resultado tiene moraleja: **gana la logística** (0.648), por delante de los dos ensambles. No es casualidad — el generador de 18.1 es literalmente un modelo logístico (puntuación lineal + sigmoide), así que la logística es el modelo *correctamente especificado* para estos datos, mientras que los árboles gastan capacidad aproximando una frontera que ya era lineal en el espacio adecuado. Es la trampa del estado del arte en miniatura: el modelo más sofisticado no es necesariamente mejor *en tus datos*, ni más barato de operar — empieza por el modelo más simple (ver §8.2). Y las métricas solo cobran sentido contra un baseline: aquí el azar rondaría F1 ≈ 0.42 (la prevalencia de churn), que los tres candidatos superan con holgura (el caso F1=0.90, en §19.2).

```python
pipe_gb = Pipeline([("prep", prep),
                    ("modelo", GradientBoostingClassifier(random_state=SEMILLA))])
malla_gb = {"modelo__n_estimators": [100, 200],
            "modelo__learning_rate": [0.05, 0.1],
            "modelo__max_depth": [2, 3]}
gs_gb = GridSearchCV(pipe_gb, malla_gb, scoring="f1", cv=3).fit(Xtr_c, ytr_c)
print("mejor configuración:", gs_gb.best_params_)
print(f"F1 en CV: {gs_gb.best_score_:.3f}")
```

**Salida**

```text
mejor configuración: {'modelo__learning_rate': 0.05, 'modelo__max_depth': 2, 
'modelo__n_estimators': 200}
F1 en CV: 0.635
```

Lectura técnica del `GridSearchCV`: la malla usa la sintaxis `modelo__parametro` (doble guion bajo) para alcanzar los hiperparámetros del paso llamado `"modelo"` dentro del pipeline, y — clave anti-fuga — en cada combinación y cada fold se reajusta el pipeline **completo**, preprocesamiento incluido, solo con los datos de entrenamiento de ese fold. El `cv=3` (en lugar del 5 de la comparación) es un compromiso de coste: 8 combinaciones × 3 folds = 24 entrenamientos. La configuración ganadora cuenta una historia coherente: árboles cortos (`max_depth=2`) y paso pequeño (`learning_rate=0.05`) compensado con más rondas (`n_estimators=200`) — el boosting prefiere muchos pasos prudentes.

Conviene leer el resultado con honestidad de revisor: el GB afinado se queda en F1 = 0.635 en CV, **todavía por debajo** de la logística sin afinar (0.648). El caso continúa con el gradient boosting para demostrar el flujo completo de búsqueda de hiperparámetros y porque sus importancias de features darán el cierre narrativo en 18.4, y es una elección pedagógica legítima. Pero en un proyecto real este resultado sería un argumento fuerte para desplegar la logística: igual o mejor métrica, entrenamiento instantáneo, predicción interpretable coeficiente a coeficiente y despliegue trivial. La decisión justa exigiría, eso sí, afinar también la logística (su `C`, su `class_weight`) — comparar un GB afinado contra una logística con valores por defecto incurre exactamente en el sesgo de esfuerzo desigual que acabamos de mencionar.

:::note[PRACTÍCALO]
Añade la logística a la búsqueda: `malla_lr = {"modelo__C": [0.1, 1, 10], "modelo__class_weight": [None, "balanced"]}` sobre un `Pipeline` idéntico, con el mismo `scoring="f1"` y el mismo `cv`. ¿Supera el 0.648? ¿Cambia `class_weight="balanced"` el equilibrio precision/recall? Después decide como decidiría un equipo: ¿qué modelo llevarías a producción y con qué argumentos — métrica, varianza entre folds, coste de operación, interpretabilidad?
:::

## 18.4 · El veredicto: una sola mirada al test

```python
y_pred_c  = gs_gb.predict(Xte_c)
y_proba_c = gs_gb.predict_proba(Xte_c)[:, 1]
print(classification_report(yte_c, y_pred_c, digits=3,
                            target_names=["se queda", "churn"]))
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
ConfusionMatrixDisplay.from_predictions(yte_c, y_pred_c, ax=axes[0],
    cmap="Blues", colorbar=False, display_labels=["se queda", "churn"])
axes[0].set_title("Matriz de confusión (test)"); axes[0].grid(False)
fpr_c, tpr_c, _ = roc_curve(yte_c, y_proba_c)
axes[1].plot(fpr_c, tpr_c, color=MORADO, lw=2,
             label=f"AUC = {roc_auc_score(yte_c, y_proba_c):.3f}")
axes[1].plot([0, 1], [0, 1], ls="--", color=GRIS)
axes[1].set(title="ROC en test", xlabel="FPR", ylabel="TPR")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
```

**Salida**

```text
              precision    recall  f1-score   support
    se queda      0.702     0.823     0.758       175
       churn      0.674     0.512     0.582       125
    accuracy                          0.693       300
   macro avg      0.688     0.667     0.670       300
weighted avg      0.690     0.693     0.685       300
```

![Matriz de confusión y curva ROC sobre el conjunto de test](../../../assets/figuras/fig_p098.png)

*Figura 18.4 — La única mirada al test: la matriz de confusión muestra 144 aciertos en "se queda" y 64 en churn, pero también 61 falsos negativos (churners no detectados, la celda cara) frente a 31 falsos positivos; la curva ROC a la derecha queda claramente por encima de la diagonal con AUC = 0.752.*

Leamos el informe como lo leería negocio. **Precision de churn = 0.674**: de cada 100 clientes que el modelo señala como fugas, unos 67 lo son de verdad — 33 ofertas de retención irían a clientes que no pensaban irse. **Recall de churn = 0.512**: el modelo solo detecta la mitad de los que efectivamente se van; la otra mitad se nos escapa sin que nadie los llame. Ese recall bajo con el umbral por defecto (0.5) es la cifra que debería incomodar: en churn, el falso negativo (cliente perdido sin intentar retenerlo) suele costar mucho más que el falso positivo (un descuento regalado), la asimetría de costes típica de los problemas desbalanceados. El F1 de test (0.582) queda además por debajo del 0.635 de CV — recordatorio de que la CV es una estimación optimista con varianza, y de que la cifra de test, precisamente porque solo se mira una vez, es la única que va al informe.

Una evaluación profesional añadiría aquí un análisis **por slices**: ¿rinde igual el modelo en clientes premium que en básicos, en el norte que en el sur? Las métricas globales pueden ocultar que el modelo falla justo en el segmento más valioso — en churn, los clientes de pago son más críticos que los gratuitos, y conviene exigir buen rendimiento específicamente en ellos (Huyen, cap. 6). Huyen recuerda incluso la paradoja de Simpson: un modelo puede ganar a otro en *todos* los subgrupos y perder en el agregado — mirar solo la media es jugársela. Con `classification_report` sobre `Xte_c[Xte_c.plan == "premium"]` tienes el desglose en una línea.

```python
ohe = gs_gb.best_estimator_["prep"].named_transformers_["cat"]
nombres_feat = num_cols + list(ohe.get_feature_names_out(cat_cols))
imp_c = pd.Series(gs_gb.best_estimator_["modelo"].feature_importances_,
                  index=nombres_feat).sort_values()
fig, ax = plt.subplots(figsize=(6.6, 2.8))
imp_c.plot(kind="barh", color=VERDE, ax=ax)
ax.set(title="¿Qué mira el modelo? (importancias del GB)", xlabel="importancia")
plt.tight_layout(); plt.show()
print("El modelo redescubrió las reglas con las que generamos el churn:")
print("antigüedad, tickets y plan básico — la historia cierra.")
```

**Salida**

```text
El modelo redescubrió las reglas con las que generamos el churn:
antigüedad, tickets y plan básico — la historia cierra.
```

![Importancias de features del gradient boosting afinado](../../../assets/figuras/fig_p099.png)

*Figura 18.5 — Importancias de features del GB ganador: antigüedad domina (≈0.48), seguida de plan_básico, cargo_mensual y tickets_soporte, mientras las regiones y plan_estándar pesan casi nada — exactamente las reglas con las que se generó el churn en 18.1, la prueba de cordura que cierra la historia.*

Las importancias cumplen aquí una doble función. La narrativa: el modelo redescubre el mecanismo que plantamos en 18.1, y eso valida todo el flujo. La profesional: el contraste importancias-vs-dominio es una **prueba de cordura contra el leakage** — si la feature dominante fuera una que el experto de negocio no puede explicar ("¿por qué la región pesa más que la antigüedad?"), tocaría investigar cómo se generó esa columna antes de celebrar nada (Huyen, cap. 5). Que las importancias "tengan sentido para el dominio" no es estética: es una de las preguntas del checklist.

:::tip[NIVEL EXPERTO]
Checklist de cierre de un proyecto (lo que un revisor preguntará): ¿el test se tocó una sola vez, sin que ninguna decisión — modelo, hiperparámetros, umbral — saliera de él? ✓ (el umbral de la siguiente subsección se elegirá con CV dentro del train) ¿todo el preprocesamiento vive dentro del pipeline? ✓ ¿la métrica corresponde al desbalance y al costo de negocio? ✓ ¿las importancias tienen sentido para el dominio? ✓ ¿qué umbral usará producción y quién lo decidió? — esa última pregunta (sección 6.4) es la que separa un notebook de un sistema.
:::

La última pregunta del checklist merece una respuesta completa. Lo que sigue es el camino del notebook al sistema: umbral con coste de negocio, serialización del modelo, modo de despliegue, monitoreo y el factor humano.

### Del F1 al euro: la métrica de negocio y el umbral óptimo

El `predict()` de scikit-learn corta en 0.5 por convención, no por sabiduría. La decisión correcta sale de poner precio a cada celda de la matriz de confusión. Supongamos números redondos: perder un cliente cuesta $C_{\text{fuga}} = 200$ € (el valor que habría generado antes de ser reemplazado) y la oferta de retención cuesta $C_{\text{ret}} = 20$ € por cliente contactado (y asumimos, simplificando, que retiene a quien iba a irse). El coste total de operar con umbral $t$ es

$$\text{Coste}(t) \;=\; C_{\text{ret}} \cdot \big(TP(t) + FP(t)\big) \;+\; C_{\text{fuga}} \cdot FN(t),$$

donde pagamos la oferta a todo el que señalamos (aciertos y falsas alarmas) y pagamos la fuga completa por cada churner que se nos escapa. Ahora, la advertencia que da sentido al título de la sección: **el umbral es un hiperparámetro más**. Elegirlo minimizando el coste sobre el test sería ajustar una decisión y evaluarla con los mismos datos — la misma fuga que llevamos todo el documento persiguiendo, con el ahorro estimado inflado como síntoma. Por eso el barrido se hace con probabilidades **fuera de muestra del train** (`cross_val_predict`: cada cliente de train es puntuado por un modelo entrenado en folds que no lo contienen) y el test solo verifica, una vez, la política ya congelada. Los dos extremos del barrido dan la intuición: con $t \to 0$ contactamos a los 900 del train (coste $900 \times 20 = 18\,000$ €); con $t \to 1$ no contactamos a nadie y perdemos a sus 376 churners ($376 \times 200 = 75\,200$ €). El umbral óptimo vive entre medias, y como $C_{\text{fuga}} = 10 \times C_{\text{ret}}$, conviene ser "gatillo fácil": el mínimo cae claramente **por debajo de 0.5**, sacrificando precision para ganar el recall que el informe de arriba echaba en falta.

```python
# Adicional: elegir el umbral minimizando el coste de negocio (no el F1).
# El umbral se elige con probabilidades fuera de muestra del TRAIN;
# el test solo verifica, una vez, la decisión ya congelada.
from sklearn.model_selection import cross_val_predict
C_RET, C_FUGA = 20, 200          # € por oferta enviada; € por cliente perdido

def coste_total(y, proba, t):
    pred_t = (proba >= t).astype(int)
    tp = ((pred_t == 1) & (y == 1)).sum()
    fp = ((pred_t == 1) & (y == 0)).sum()
    fn = ((pred_t == 0) & (y == 1)).sum()
    return C_RET * (tp + fp) + C_FUGA * fn

proba_cv = cross_val_predict(gs_gb.best_estimator_, Xtr_c, ytr_c,
                             method="predict_proba", cv=5)[:, 1]
umbrales = np.linspace(0.05, 0.95, 91)
costes_cv = [coste_total(ytr_c, proba_cv, t) for t in umbrales]
mejor = umbrales[int(np.argmin(costes_cv))]
fig, ax = plt.subplots(figsize=(6.6, 2.8))
ax.plot(umbrales, costes_cv, color=MORADO, lw=2)
ax.axvline(0.5, ls=":", color=GRIS);  ax.axvline(mejor, ls="--", color=VERDE)
ax.set(title=f"Coste en CV sobre el train según el umbral (óptimo ≈ {mejor:.2f}, no 0.50)",
       xlabel="umbral de decisión", ylabel="coste total (€)")
plt.tight_layout(); plt.show()
print(f"umbral elegido con CV en train: {mejor:.2f}  "
      f"(coste CV {min(costes_cv):,} €; contactar a todos: {len(ytr_c) * C_RET:,} €)")
print("y ahora sí, la única mirada del umbral al test:")
print(f"umbral 0.50 -> coste {coste_total(yte_c, y_proba_c, 0.50):>7,} €   (el default de predict)")
print(f"umbral {mejor:.2f} -> coste {coste_total(yte_c, y_proba_c, mejor):>7,} €   (decisión de negocio)")
```

**Salida**

```text
umbral elegido con CV en train: 0.05  (coste CV 17,920 €; contactar a todos: 18,000 €)
y ahora sí, la única mirada del umbral al test:
umbral 0.50 -> coste  14,100 €   (el default de predict)
umbral 0.05 -> coste   5,980 €   (decisión de negocio)
```

La curva deja una lectura de negocio incómoda pero real: con costes 10:1 y un 42% de churners, el óptimo cae en el extremo inferior de la rejilla (0.05), apenas 80 € por debajo de contactar a todo el train — la política óptima es, en la práctica, "contactar a casi todos". Y la verificación única en test confirma la decisión: 5 980 € frente a los 14 100 € del umbral por defecto, un ahorro conseguido sin tocar el modelo, solo la política — y creíble precisamente porque el 0.05 no se eligió mirando esa cifra.

Este es el puente que Huyen señala como condición de supervivencia del proyecto: ligar la métrica de ML a la de negocio. Los casos de uso estrella del ML industrial — CTR de anuncios, detección de fraude — lo son precisamente porque el mapeo métrica→dinero es directo (cada click es ingreso, cada fraude parado es ahorro); cuando el mapeo no es obvio, empresas como Netflix se fabrican métricas intermedias (su *take-rate*: reproducciones de calidad / recomendaciones mostradas) y las correlacionan con las de negocio (Huyen, cap. 2). Y la respuesta definitiva a "¿este modelo gana dinero?" no sale del test set sino de **experimentos**: un A/B test donde una parte de los clientes recibe la campaña guiada por el modelo y otra la campaña de siempre, eligiendo el modelo que mueva la métrica de negocio — aunque no sea el de mejor F1. Nota también quién aparece en la fórmula: $C_{\text{fuga}}$ y $C_{\text{ret}}$ los pone finanzas/marketing, no el data scientist. *Quién decidió el umbral* es una pregunta con varios apellidos.

:::caution[ERROR TÍPICO]
Optimizar F1 durante todo el desarrollo y luego desplegar con `predict()` y su 0.5 implícito, sin que nadie haya discutido costes. El F1 pondera precision y recall a partes iguales, pero tu negocio casi nunca los valora a partes iguales — la asimetría FN/FP del churn pide bajar el umbral. El modelo (las probabilidades) y la política de decisión (el umbral) son dos artefactos distintos: el segundo puede recalibrarse en producción sin reentrenar el primero.
:::

### Empaquetar el modelo: joblib

Para que todo nuestro trabajo sirva de algo, el modelo tiene que salir del notebook e integrarse con alguna aplicación — y el primer paso es guardarlo como un fichero que otra aplicación pueda cargar (Albon, cap. 21). El formato estándar para scikit-learn es pickle vía **joblib**, una librería que extiende pickle para manejar eficientemente los arrays de NumPy grandes que viven dentro de los modelos entrenados (Albon, cap. 21):

```python
# Adicional: guardar y cargar el pipeline COMPLETO (Albon, cap. 21)
import joblib, sklearn
version = sklearn.__version__            # versión en el nombre del fichero
joblib.dump(gs_gb.best_estimator_, f"churn_gb_sklearn-{version}.pkl")

# ... y en la aplicación de destino (otro proceso, otro servidor):
modelo_prod = joblib.load(f"churn_gb_sklearn-{version}.pkl")
nuevo = pd.DataFrame([{"antiguedad_meses": 3, "cargo_mensual": 95.0,
                       "tickets_soporte": 4, "plan": "básico",
                       "region": "norte"}])
print("p(churn) del cliente nuevo:", modelo_prod.predict_proba(nuevo)[0, 1].round(3))
print("decisión con umbral de negocio:",
      int(modelo_prod.predict_proba(nuevo)[0, 1] >= mejor))
```

Tres detalles profesionales. Primero, guardamos `gs_gb.best_estimator_` — el **pipeline completo**, preprocesamiento incluido — y no solo el clasificador: la aplicación de destino le pasa un DataFrame crudo y el pickle se encarga de escalar y codificar exactamente como en entrenamiento. Romper esa unidad (guardar solo el modelo y reimplementar el preprocesado a mano en producción) es la receta clásica del *training-serving skew*. Segundo, los pickles de scikit-learn **no son compatibles entre versiones** de la librería, por lo que Albon recomienda incluir la versión en el nombre del fichero (Albon, cap. 21) — y fijarla en los requirements del servicio. Tercero, una nota de arqueología: el libro de Albon (2018) importa `from sklearn.externals import joblib`, ruta eliminada de scikit-learn hace años; hoy se instala e importa `joblib` directamente, como arriba. En equipos maduros este fichero no viaja por correo: se registra en un *model store* con sus metadatos (código, datos, hiperparámetros, dependencias) para poder reproducir y auditar el modelo después.

### Despliegue: ¿predicción batch u online?

Guardado el pipeline, queda decidir **cómo** servirá predicciones — una decisión que afecta tanto a usuarios como a ingeniería. Los dos modos fundamentales (Huyen, cap. 7):

| | **Batch** (asíncrona) | **Online** (síncrona) |
|---|---|---|
| Cuándo se genera | Periódicamente o bajo disparo (p. ej., cada noche) | En cuanto llega cada petición |
| Dónde vive el resultado | Precomputado y almacenado (tabla SQL, caché) | Se devuelve al momento (API REST) |
| Útil para | Datos acumulados sin urgencia: recomendadores, scoring de carteras | Decisiones inmediatas: fraude, traducción |
| Optimizada para | Throughput (procesar mucho) | Latencia (responder rápido) |

El churn es el caso de uso **batch** por antonomasia: nadie necesita la probabilidad de fuga de un cliente en 50 milisegundos. El patrón estándar: un job nocturno o semanal carga el pickle, puntúa toda la cartera, escribe `cliente_id, p_churn, decision` en una tabla, y el CRM del equipo de retención consume esa tabla por la mañana — predicciones generadas asíncronamente respecto a su uso, como las recomendaciones que Netflix precomputa cada pocas horas para que estén listas al hacer login (Huyen, cap. 7). La advertencia simétrica también aplica: si solo una fracción pequeña de la cartera se gestiona cada día, puntuar a todos a diario desperdicia cómputo — Huyen ilustra el extremo con apps donde solo el 2% de usuarios entra a diario y el 98% de las predicciones precalculadas se tira. El término medio es puntuar solo los segmentos activos o en riesgo.

¿Cuándo se volvería **online** este caso? Si quisiéramos reaccionar a *eventos*: el cliente acaba de abrir su cuarto ticket furioso y queremos la probabilidad recalculada ya, con **streaming features** ("tickets en la última hora") además de las features batch ("antigüedad", "plan") — la distinción de Huyen entre features calculadas de datos históricos y features calculadas de flujos en tiempo real. Eso exige otra infraestructura (API de predicción, transporte en tiempo real, feature store que garantice consistencia train/serving) y se justifica solo si la inmediatez mueve la métrica de negocio. Ambos modos pueden convivir: scoring batch semanal de toda la cartera + recálculo online de los clientes que disparan alertas.

### Monitoreo: el churn de hoy no es el de mañana

Desplegar no es terminar: los modelos de ML fallan **en silencio** — el servicio responde con normalidad, solo que cada vez acierta menos. La causa estrella es el **data distribution shift**: los datos de producción (distribución objetivo) se alejan de los de entrenamiento (distribución fuente) (Huyen, cap. 8). Con la notación $P(X, Y)$ de entradas y etiqueta, los tres tipos clásicos, traducidos a nuestro caso (Huyen, cap. 8):

- **Covariate shift**: cambia $P(X)$ pero no $P(Y|X)$. Marketing lanza una campaña que atrae clientes más jóvenes y de plan básico: la *mezcla* de clientes cambia, pero un cliente con 3 meses y 4 tickets sigue teniendo la misma probabilidad de irse. El modelo puede seguir siendo válido, pero la tasa agregada de churn que predice se moverá.
- **Label shift**: cambia $P(Y)$ pero no $P(X|Y)$. La proporción global de churners sube o baja (una crisis, un competidor agresivo) manteniendo el perfil de quien se va.
- **Concept drift**: cambia $P(Y|X)$ — "misma entrada, distinta salida". El competidor baja precios y ahora el *mismo* cliente de plan premium con 40 meses de antigüedad cancela donde antes no lo hacía. Este es el más corrosivo: las reglas que el modelo aprendió ya no son ciertas. A menudo es cíclico o estacional (los patrones de fin de año no son los de verano), y algunas empresas mantienen modelos distintos por temporada.

A esto se suman los cambios mundanos que degradan más modelos que ninguna teoría: *feature change* (la app deja de recoger una columna, un bug llena de NaNs una feature — Huyen relata caídas de rendimiento por exactamente eso) y *label schema change* (negocio decide distinguir "churn voluntario" de "impago": cambia el conjunto de clases y toca reetiquetar y reentrenar).

¿Cómo se detecta? Lo ideal es monitorear la métrica de ML (F1, recall) en producción, pero las etiquetas de churn llegan con semanas de retraso — el feedback loop largo de 18.1. Mientras llegan, se monitorea lo que sí está disponible: la distribución de las **entradas** y de las **predicciones**. El método industrial básico es comparar estadísticos resumen (mín, máx, media, mediana, varianza, cuantiles) de cada feature entre entrenamiento y producción; útil pero insuficiente — estadísticos iguales no garantizan distribuciones iguales. El siguiente nivel son los **tests de dos muestras** como Kolmogorov–Smirnov: ¿son estadísticamente distinguibles los datos de esta semana de los del entrenamiento? El KS es no paramétrico pero solo funciona en una dimensión — perfecto para la distribución de `p_churn` predicha, que es escalar — y conviene reducir dimensionalidad antes de testear features multivariantes; librerías como Alibi Detect empaquetan estos detectores. Y atención a la ventana temporal: comparar contra "la última semana" detecta cambios rápidos pero confunde estacionalidad con drift; los estadísticos *sliding* (por ventana) revelan caídas que los *cumulative* (acumulados) esconden.

¿Y cómo se corrige? En la práctica industrial, casi siempre **reentrenando con datos recientes etiquetados** — la tercera vía de Huyen, frente a entrenar con datasets masivos o adaptar el modelo sin etiquetas nuevas, que apenas han salido del laboratorio (Huyen, cap. 8). Quedan dos decisiones empíricas: reentrenar desde cero (*stateless*) o continuar desde el último checkpoint (*stateful*, fine-tuning), y con qué ventana de datos (¿último mes? ¿últimos seis?) — muchas empresas fijan la cadencia (mensual, semanal) por intuición más que por experimento, y Huyen lo señala como asignatura pendiente del sector. También se puede diseñar **para** el drift desde el principio: preferir features estables a features potentes pero volátiles (mejor "tramo de tickets: 0 / 1–2 / 3+" que un contador hiperfino que cambia de régimen con cada rediseño del soporte), aceptando el trade-off rendimiento-estabilidad. Y antes de culpar al drift, descartar lo obvio: gran parte de los fallos de ML en producción siguen siendo errores humanos de pipeline, no cambios del mundo.

:::note[CONCEPTO CLAVE]
Covariate shift: cambia $P(X)$. Label shift: cambia $P(Y)$. Concept drift: cambia $P(Y|X)$ — el mundo reescribió las reglas. En producción rara vez sabrás cuál tienes delante y casi siempre la respuesta operativa es la misma: detectar pronto (estadísticos por feature + KS sobre las predicciones + métricas cuando lleguen las etiquetas) y reentrenar con datos frescos. El monitoreo no es un extra: es la mitad del sistema.
:::

### Humanos en el loop: quién usa estas predicciones

El consumidor final de nuestra tabla de scores no es una máquina: es un agente de retención que decide a quién llamar y qué ofrecer. Eso convierte el sistema en un **human-in-the-loop**: las predicciones del modelo son "mayormente correctas" y un humano las filtra, corrige y ejecuta — el patrón que Huyen describe como la forma natural de aprovechar modelos imperfectos cuando quien recibe la predicción puede evaluarla y corregirla (Huyen, cap. 11). De ahí tres consecuencias de diseño que un notebook nunca enseña:

- **Consistencia de la experiencia**: las predicciones de ML son probabilísticas e inconsistentes — el mismo cliente puede aparecer hoy en la lista de riesgo y mañana no, y el equipo deja de confiar en una lista que baila. Huyen relata el caso de Booking.com, que resolvió la tensión con reglas explícitas sobre cuándo el sistema debe mantener sus sugerencias y cuándo puede cambiarlas: el trade-off consistencia–accuracy. Para churn: estabilizar la lista semanalmente y documentar por qué entra y sale cada cliente.
- **Predicciones accionables y explicables**: el agente necesita saber *por qué* el cliente está en riesgo (¿tickets? ¿precio?) para elegir la oferta. Las importancias de 18.4 — o explicaciones por cliente — no son adorno académico: son la interfaz entre el modelo y la acción.
- **Expertos de dominio en el diseño**: los SME (aquí, el propio equipo de retención y marketing) no son solo usuarios finales — su conocimiento debe entrar desde el diseño de features y etiquetas, no solo al final; los sistemas de ML que los ignoran suelen fallar por razones que cualquier experto habría anticipado. Son quienes saben que "tickets de facturación" y "tickets técnicos" predicen distinto, o que cierta región tiene churn alto por una causa que ninguna feature captura.

Y el plan B: si el sistema de scoring falla una noche, mejor degradar con gracia que no degradar — una heurística simple (¿antigüedad < 6 meses y ≥ 3 tickets? → lista de riesgo) o las predicciones cacheadas de la semana anterior mantienen el proceso vivo mientras se repara el modelo, el patrón de *backup* que algunas empresas formalizan con reglas de respaldo explícitas.

:::note[PRACTÍCALO]
Cierra el caso completo: (1) calcula el umbral óptimo con otros costes ($C_{\text{ret}}=50$, $C_{\text{fuga}}=120$) y comprueba cómo se desplaza; (2) guarda el pipeline con joblib, reinicia el kernel, cárgalo y puntúa un cliente inventado con una categoría nueva (`plan="familiar"`) — verifica que `handle_unknown="ignore"` te salva; (3) simula covariate shift: genera 300 clientes nuevos con `antiguedad_meses` entre 1 y 12, compara la distribución de `p_churn` contra la del test con `scipy.stats.ks_2samp` y decide si dispararías un reentrenamiento.
:::

## Aplicaciones reales

- **Telecomunicaciones y suscripciones (SaaS, streaming, banca, seguros)**: el churn scoring batch — puntuar la cartera cada noche y alimentar al equipo de retención — es de los sistemas de ML más extendidos en industria, justo porque tiene etiquetas naturales y un mapeo claro a dinero; eso sí, con feedback loop largo: la etiqueta tarda semanas en confirmarse (Huyen, caps. 4 y 7).
- **Priorización por valor del cliente**: en churn real no todos los clientes pesan igual — los de pago importan más que los gratuitos, y la evaluación por slices (por plan, por antigüedad, por región) es la que evita desplegar un modelo bueno "en media" pero malo en el segmento que sostiene el negocio (Huyen, cap. 6).
- **Fraude y scoring crediticio**: comparten el ADN completo de este caso — datos tabulares mixtos, desbalance severo, costes asimétricos, umbral decidido por negocio y monitoreo de drift — cambiando solo la urgencia: el fraude exige predicción online de baja latencia donde el churn tolera batch (Huyen, cap. 7).
- **Campañas de marketing dirigido**: la misma maquinaria con la etiqueta invertida (¿quién *aceptará* la oferta? — *uplift modeling* en su versión avanzada); el A/B test contra la campaña tradicional es la prueba definitiva de que el modelo mueve métricas de negocio y no solo el F1 (Huyen, cap. 2).
- **Mantenimiento predictivo industrial**: predecir qué máquina "cancelará el servicio" (fallará) con sensores en lugar de tickets — idéntico framing binario desbalanceado, idéntica matriz de costes (parada no planificada ≫ revisión innecesaria), idéntico drift cuando cambian las condiciones de operación.

## Errores comunes y malinterpretaciones

- **Evaluar churn con accuracy**: con 41.8% de churn, "nadie cancela" acierta el 58%; con el 5% típico de un churn mensual real, acierta el 95%. La métrica debe corresponder al desbalance (F1, recall, AUC) — y, en última instancia, al coste de negocio (Huyen, cap. 4).
- **Celebrar una métrica sin baseline**: un F1 de 0.62 no significa nada hasta compararlo con el azar según la prevalencia, con una heurística simple y con el modelo más simple razonable — aquí la logística, que ganó la comparación (Huyen, cap. 6).
- **Preprocesar fuera del pipeline o mirar el test más de una vez**: son la misma fuga con dos disfraces — divide primero, ajusta solo con train y el test se toca una única vez (ver §5).
- **Split aleatorio en datos temporales**: el churn real está correlacionado en el tiempo; separar por tiempo siempre que el dato tenga fecha (ver §5).
- **Desplegar el modelo complejo "porque es más moderno"**: aquí el GB afinado (0.635) no superó a la logística sin afinar (0.648); a igualdad de métrica gana el modelo más simple de operar (ver §8.2).
- **Confundir modelo con política de decisión**: las probabilidades son del modelo; el umbral es de negocio. Desplegar con el 0.5 de `predict()` sin discutir $C_{FN}$ vs $C_{FP}$ regala dinero — con costes 10:1, el umbral óptimo cae muy por debajo de 0.5. Y el umbral también es un hiperparámetro: se elige con CV en train, nunca sobre el test.
- **Guardar solo el clasificador, no el pipeline**: obliga a reimplementar el preprocesado en producción y abre la puerta al training-serving skew; se serializa `best_estimator_` completo, con la versión de scikit-learn en el nombre porque los pickles no son compatibles entre versiones (Albon, cap. 21).
- **Creer que el proyecto termina en el test set**: sin monitoreo, el modelo falla en silencio cuando el mundo cambia (covariate shift, concept drift, una feature que se llena de NaNs). Detección con estadísticos y tests de dos muestras, corrección con reentrenamiento periódico (Huyen, cap. 8).

## Conexiones con otros temas

- **Secciones 3 y 5 (preprocesamiento y validación)**: este caso es su examen final — `StandardScaler` y `OneHotEncoder` dentro del `ColumnTransformer`, el split estratificado, la CV con `StratifiedKFold` y el test intocable son aquellas lecciones convertidas en arquitectura.
- **Sección 6.4 (umbral de decisión)**: la pregunta "¿qué umbral usará producción?" del checklist se responde aquí con la curva de coste — la generalización con costes explícitos de lo que allí se hizo con precision/recall.
- **Modelos lineales y ensambles (secciones de regresión logística, árboles y boosting)**: la comparación de 18.3 enfrenta a las tres familias y deja la moraleja del baseline: cuando el proceso generador es (casi) lineal en el espacio adecuado, la logística correctamente especificada gana a los árboles.
- **Data leakage**: el caso esquiva por diseño las causas catalogadas en §5 y usa las importancias como detector a posteriori.
- **MLOps / sistemas de ML**: las subsecciones añadidas a 18.4 (joblib, batch vs online, drift, humanos en el loop) son la puerta a la disciplina de Huyen: el modelo es una pieza pequeña de un sistema con datos, infraestructura, monitoreo y personas alrededor.
- **pandas (McKinney)**: `groupby` (split-apply-combine) y `crosstab` (tabla de contingencia normalizada) son las dos herramientas de EDA que aquí condensan toda la exploración — su mecánica fina vive en McKinney, cap. 10.

## Ideas clave para recordar

- Un problema de ML se define por entradas, salidas y función objetivo; traducir "se nos van los clientes" a clasificación binaria es trabajo de framing, y el éxito se mide en métricas de negocio, no solo de ML (Huyen, cap. 2).
- El churn es el ejemplo canónico de clases desbalanceadas con costes asimétricos: accuracy engaña, F1 trabaja, y el coste en euros decide (Huyen, cap. 4).
- El generador sintético es un modelo logístico ($z$ lineal → sigmoide → Bernoulli): hay ruido irreducible, y conocer el mecanismo permite verificar al final que el modelo lo redescubre.
- EDA mínimo viable: `groupby` por clase para numéricas, `crosstab(normalize="index")` para categóricas, correlaciones como tercera mirada — y una correlación "demasiado buena" como alarma de leakage (McKinney, cap. 10; Huyen, cap. 5).
- `ColumnTransformer` + `Pipeline` = preprocesamiento que se reajusta solo con el train de cada fold; `handle_unknown="ignore"` blinda contra categorías nuevas en producción.
- Compara modelos bajo condiciones idénticas (mismos folds, misma métrica) y nunca sin baseline: la logística (0.648) ganó al GB afinado (0.635) — empieza simple (ver §8.2).
- El test se mira UNA vez; su cifra (F1 churn = 0.582, AUC = la de la ROC) es la única que va al informe, y suele quedar por debajo de la CV.
- El umbral óptimo sale de $\text{Coste}(t) = C_{\text{ret}}(TP+FP) + C_{\text{fuga}} \cdot FN$, no del 0.5 por defecto, y se elige con probabilidades fuera de muestra del train (`cross_val_predict`), nunca sobre el test; con $C_{\text{fuga}} \gg C_{\text{ret}}$, baja el umbral y prioriza recall.
- Serializa el pipeline completo con joblib, con la versión de scikit-learn en el nombre (Albon, cap. 21); el churn se sirve en batch (throughput) salvo que haya eventos que exijan online (latencia) (Huyen, cap. 7).
- Tras desplegar: monitorear inputs y predicciones (estadísticos, KS), distinguir covariate shift / label shift / concept drift, y reentrenar con datos frescos; el sistema lo cierran humanos — el equipo de retención que actúa sobre las predicciones (Huyen, caps. 8 y 11).

## Preguntas de estudio

1. **¿Por qué las notas eligen F1 en lugar de accuracy como métrica de trabajo, y qué haría un modelo "tramposo" si optimizáramos accuracy?** — *Con 41.8% de churn las clases están desbalanceadas: predecir siempre "se queda" da 58% de accuracy sin aprender nada (y con el desbalance típico real, mucho más). El F1, media armónica de precision y recall sobre la clase minoritaria, castiga esa heurística; Huyen (cap. 4) añade que el desbalance trae costes de error asimétricos que la accuracy ignora por completo.*

2. **Explica cómo genera la etiqueta el código de 18.1 y qué implicación tiene para el techo de rendimiento de cualquier modelo.** — *Construye un logit lineal $z$ con pesos conocidos más ruido gaussiano, lo pasa por la sigmoide $p = 1/(1+e^{-z})$ y etiqueta como Bernoulli ($p >$ uniforme). El churn es estocástico: clientes idénticos pueden decidir distinto, así que existe un error irreducible (de Bayes) que ningún modelo puede batir — un F1 "modesto" puede ser excelente contra un proceso ruidoso.*

3. **¿Qué tres problemas resuelve a la vez el `ColumnTransformer` dentro del `Pipeline`?** — *(1) Preprocesamiento adecuado por tipo de columna; (2) sin leakage, porque todo se ajusta solo con el train de cada fold (ver §5); (3) con `handle_unknown="ignore"` tolera categorías nunca vistas en producción.*

4. **Nombra cuatro causas comunes de data leakage y di cuál aplicaría a un churn real aunque no aplique a este dataset sintético.** — *La taxonomía completa de las seis causas vive en §5; la más relevante para churn real es el split temporal: entrenar con los meses antiguos y evaluar con los recientes.*

5. **La logística obtuvo F1 = 0.648 y el gradient boosting afinado 0.635. ¿Qué dos lecciones de selección de modelos se extraen?** — *(1) Empieza por el modelo más simple — aquí además era el correctamente especificado (ver §8.2); (2) compara con esfuerzo igual: un GB afinado contra una logística por defecto es una comparación desigual.*

6. **En el test, precision de churn = 0.674 y recall = 0.512. Traduce ambas cifras a lenguaje de negocio y di cuál es más preocupante con costes $C_{\text{fuga}} = 200$ € y $C_{\text{ret}} = 20$ €.** — *Precision: de cada 100 contactados, ~67 iban a irse de verdad (33 ofertas "desperdiciadas" a 20 € cada una). Recall: solo detectamos al 51% de los que se van — el otro 49% se pierde sin intento de retención, a 200 € por cabeza. Con FN diez veces más caro que FP, el recall bajo es lo grave: conviene bajar el umbral por debajo de 0.5 aunque caiga la precision, minimizando $\text{Coste}(t) = 20(TP+FP) + 200\,FN$ sobre probabilidades de CV en train — elegirlo sobre el test inflaría el ahorro estimado.*

7. **¿Por qué el scoring de churn se despliega típicamente en batch y qué tendría que pasar para justificar predicción online?** — *Porque no exige inmediatez: un job periódico puntúa toda la cartera, guarda los scores en una tabla y el CRM los consume — el modo asíncrono optimizado para throughput (Huyen, cap. 7). Online se justificaría si hubiera que reaccionar a eventos en tiempo real (el cliente acaba de abrir un ticket crítico) usando streaming features, asumiendo el coste de una API de baja latencia y de infraestructura de features en tiempo real.*

8. **Define covariate shift, label shift y concept drift con un ejemplo de churn cada uno.** — *Covariate shift: cambia $P(X)$ — una campaña atrae clientes más jóvenes y de plan básico, pero cada perfil mantiene su probabilidad de fuga. Label shift: cambia $P(Y)$ — sube la tasa global de cancelación manteniéndose el perfil del que se va. Concept drift: cambia $P(Y|X)$ — un competidor baja precios y el mismo cliente que antes se quedaba ahora cancela: las reglas aprendidas dejaron de ser ciertas (Huyen, cap. 8).*

9. **Las etiquetas de churn tardan semanas en confirmarse. ¿Qué se monitorea mientras tanto y con qué herramientas?** — *Las distribuciones disponibles: estadísticos resumen (media, cuantiles, mín/máx) de cada feature de entrada comparados con los del entrenamiento, y la distribución de las predicciones $p_{churn}$ — que al ser unidimensional admite un test de dos muestras de Kolmogorov–Smirnov. Cuidado con la ventana temporal (estadísticos sliding vs cumulative) para no confundir estacionalidad con drift (Huyen, cap. 8).*

10. **¿Por qué Albon recomienda incluir la versión de scikit-learn en el nombre del pickle, y por qué guardamos `best_estimator_` y no solo el `GradientBoostingClassifier`?** — *Porque los modelos serializados pueden no ser compatibles entre versiones de scikit-learn: el fichero documenta con qué versión se creó (Albon, cap. 21). Y se guarda el pipeline completo para que producción aplique exactamente el mismo preprocesamiento que el entrenamiento — separar modelo y preprocesado invita al training-serving skew.*
