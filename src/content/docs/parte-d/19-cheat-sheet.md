---
title: "19 · Cheat sheet final: decisiones rápidas"
kicker: "Parte D · Complementos y cierre"
chapterMeta: "1 ejercicio"
---


Esta última sección comprime el curso en tablas consultables: qué algoritmo probar primero, qué métrica reportar, el patrón de código que se repite en todos los proyectos y el salto del notebook a producción. La premisa de fondo es la de cualquier ML engineer con plazos reales: si tuvieras tiempo y cómputo ilimitados, lo racional sería probar todas las soluciones posibles y quedarte con la mejor; como no los tienes, la selección de modelos es una decisión **estratégica**, no exhaustiva (Huyen, cap. 6). Estas tablas son exactamente eso: la estrategia destilada.

## El mapa de costos: todo el curso en una tabla

| Modelo | Hipótesis | Función que optimiza | Cómo la optimiza |
|---|---|---|---|
| Regresión lineal | $\hat{y} = X\theta$ | MSE | Ecuación normal o gradiente |
| Ridge / Lasso | $\hat{y} = X\theta$ | MSE + $\alpha\,\lVert\theta\rVert^2$ / $\alpha\,\lVert\theta\rVert_1$ | Cerrada (Ridge) / descenso coordinado |
| Logística | $\sigma(X\theta)$ | Entropía cruzada (−log-verosimilitud) | Gradiente (mismo $\nabla$ que la lineal) |
| Perceptrón | escalón$(X\theta)$ | Nº de errores (implícita) | Regla $\theta + \eta \cdot \text{err} \cdot x$ al fallar |
| Adaline | $X\theta$ (lineal al entrenar) | Suma de cuadrados | Gradiente batch |
| Naive Bayes | $\arg\max P(y)\cdot\prod_j P(x_j \mid y)$ | Verosimilitud | Contar frecuencias (cerrada) |
| Red neuronal | capas $g(W^\top a + b)$ | Entropía cruzada / MSE | Backprop + SGD/Adam |
| Árbol | particiones por umbral | Impureza (Gini/entropía) | Codicioso, corte a corte |
| Gradient Boosting | $\sum_j \eta \cdot h_j(x)$ | Pérdida diferenciable $L$ | Gradiente en el espacio de funciones |
| SVM | signo$(w^\top x + b)$ | Margen máximo (hinge + $\lVert w\rVert^2$) | Optimización convexa (duales) |
| k-medias | centroide más cercano | Inercia | Lloyd: asignar ↔ promediar |
| GMM | $\sum_k p_k \cdot \mathcal{N}(\mu_k, \Sigma_k)$ | Verosimilitud marginal | EM: responsabilidades ↔ ponderar |

:::note[CONCEPTO CLAVE]
Léela por columnas y el curso se comprime: casi todo es elegir una **hipótesis** + elegir un **costo** + elegir un **optimizador**. Cambia una celda y tienes otro algoritmo: ese es el patrón que un ML engineer reconoce al instante. Por ejemplo: la logística es la lineal cambiando hipótesis ($\sigma$ en vez de identidad) y costo (entropía cruzada en vez de MSE); Ridge es la lineal cambiando solo el costo; Gradient Boosting es "descenso por gradiente" cambiando el espacio donde se desciende (funciones en vez de parámetros).
:::

**La tabla que falta: los supuestos.** Cada fila del mapa de costos lleva supuestos implícitos sobre los datos. Como resumió el estadístico George Box en 1976, *"todos los modelos están equivocados, pero algunos son útiles"*: el mundo real es intratablemente complejo y los modelos solo lo aproximan mediante supuestos; entender qué asume cada modelo — y si tus datos los cumplen — es uno de los criterios más sólidos para elegir entre ellos (Huyen, cap. 6). Esta tabla complementa el mapa de costos con esa columna invisible:

| Supuesto | Qué afirma | Quién lo asume (en este curso) |
|---|---|---|
| Predictibilidad | Es posible predecir $y$ a partir de $X$ | Todo modelo supervisado |
| Suavidad (*smoothness*) | Entradas parecidas producen salidas parecidas | Todo método supervisado; especialmente k-NN y SVM-RBF |
| IID | Las muestras son independientes e idénticamente distribuidas | Redes neuronales y, en la práctica, todo lo que entrena con SGD |
| Fronteras lineales | La frontera de decisión es un hiperplano | Logística, perceptrón, Adaline, SVM lineal |
| Independencia condicional | Las features son independientes entre sí dada la clase | Naive Bayes — de ahí el "naive" |
| Relación lineal + residuos bien portados | $y$ es combinación lineal de $X$; errores ~normales y homocedásticos | Regresión lineal (para inferencia sobre coeficientes) |
| Normalidad | Los datos siguen distribuciones gaussianas | GMM (mezcla de gaussianas), Gaussian Naive Bayes, muchos métodos estadísticos clásicos |
| Clústeres esféricos de tamaño similar | Cada grupo es una "bola" alrededor de un centroide | k-medias (distancia euclídea + inercia) |
| Aditividad de árboles débiles | La función objetivo se aproxima sumando correcciones pequeñas | Gradient Boosting |

:::tip[NIVEL EXPERTO]
Esta tabla explica fallos que de otro modo parecen misteriosos: k-medias "falla" con clústeres elípticos porque su supuesto esférico se rompe (y GMM lo arregla relajando justo ese supuesto); Naive Bayes funciona "sorprendentemente bien" en texto porque, aunque la independencia condicional es falsa, el $\arg\max$ solo necesita que la clase correcta gane, no que las probabilidades sean exactas. Cuando un modelo rinde mal, antes de cambiar de algoritmo pregúntate: ¿qué supuesto suyo están violando mis datos?
:::

## 19.1 · ¿Qué algoritmo pruebo?

| Situación | Empieza por | Por qué |
|---|---|---|
| Regresión, relación ~lineal, interpretar coeficientes | Regresión lineal (+ Ridge/Lasso) | Rápida, interpretable; regularizada controla varianza |
| Clasificación binaria, baseline sólido y probabilidades | Regresión logística | Lineal, calibrada, coeficientes legibles como odds |
| Texto / conteos, muchísimas features, pocos datos | Naive Bayes (Multinomial) | Barato, sorprendentemente competitivo |
| Tabular con interacciones no lineales (el caso típico) | Random Forest → Gradient Boosting/XGBoost | Estado del arte tabular; RF casi sin afinar, GB afinando |
| Imágenes, audio, texto largo | Redes (CNN / Transformers) + transfer learning | Aprenden la representación; preentrenado si hay pocos datos |
| Frontera compleja con pocos datos y pocas features | SVM con kernel RBF | Margen máximo + kernel; escala mal con $n$ grande |
| Sin etiquetas: segmentar clientes "globulares" | k-medias (escalado + codo/silueta) | Simple, rápido, centroides interpretables |
| Sin etiquetas: grupos solapados o elípticos | GMM (+ BIC para elegir K) | Asignación blanda y covarianzas flexibles |
| Sin etiquetas: formas raras y outliers | DBSCAN / HDBSCAN | Densidad: cualquier forma y detecta ruido |
| Demasiadas features correlacionadas / visualizar | PCA | Comprime reteniendo varianza |

La tabla responde "¿por dónde empiezo?", pero la decisión final rara vez se toma solo con la métrica de validación. Chip Huyen condensa la experiencia de selección de modelos en producción en **seis consejos** que conviene tener al lado de la tabla (Huyen, cap. 6):

1. **Evita la trampa del estado del arte.** Que un modelo sea SOTA significa que rinde mejor que los anteriores *en datasets académicos estáticos*; no significa que sea suficientemente rápido o barato para tu caso, ni siquiera que vaya a rendir mejor *con tus datos*. Si una solución más simple y barata resuelve tu problema, úsala.
2. **Empieza por el modelo más simple.** Se despliega antes, se depura mejor y es el baseline contra el que justificar cualquier complejidad — y *más simple* no es *menos esfuerzo*: lo preentrenado arranca fácil pero mejora difícil (desarrollo en §8.2).
3. **Evita los sesgos humanos al comparar.** Si un ingeniero está más entusiasmado con una arquitectura, le dedicará más experimentos y más tuning, y "ganará" la comparación por esfuerzo, no por mérito. Compara arquitecturas bajo presupuestos comparables: si corres 100 experimentos para una, corre ~100 para la otra.
4. **Evalúa el rendimiento de hoy contra el de mañana.** El mejor modelo *ahora* no es el mejor modelo *dentro de dos meses*: con pocos datos suelen ganar los árboles, pero al duplicar el dataset la red neuronal puede superarlos. Las **learning curves** no te dicen cuánto mejorarás con más datos, pero sí si cabe esperar mejora alguna (ver §4). Huyen relata un caso real: un filtrado colaborativo ganaba offline a una red simple, pero la red podía actualizarse con cada ejemplo nuevo en producción; desplegaron ambos y a las dos semanas la red ya lo superaba.
5. **Evalúa los trade-offs.** Falsos positivos vs. falsos negativos (desbloqueo por huella: minimiza FP; cribado de COVID: minimiza FN), cómputo vs. accuracy (más accuracy puede exigir GPU para servir con latencia aceptable), interpretabilidad vs. rendimiento (el modelo complejo rinde más pero se explica peor). Saber qué importa más en *tu* sistema decide el modelo.
6. **Entiende los supuestos de tu modelo.** Es la tabla de supuestos de arriba: elige el modelo cuyos supuestos tus datos violen menos.

:::caution[ERROR TÍPICO]
Elegir modelo por hype. El modelo de moda en los benchmarks tiene tres problemas para tu proyecto: se evaluó en datos que no son los tuyos, con un presupuesto de cómputo que no es el tuyo, y sin tus restricciones de latencia y mantenimiento. Las "viejas" técnicas no están muertas: los árboles con gradient boosting siguen dominando lo tabular y las tareas con latencia estricta, los sistemas de recomendación siguen usando filtrado colaborativo, y lo clásico convive con lo neuronal — k-medias generando features para una red, o embeddings de un transformer preentrenado alimentando una regresión logística.
:::

**Los criterios que no salen en la métrica.** Al comparar candidatos, además del F1 o el RMSE, un ML engineer pondera propiedades del modelo como sistema (Huyen, cap. 6). Esta tabla extiende la de "¿qué algoritmo pruebo?" con esas dimensiones:

| Criterio | Pregunta clave | Regla rápida |
|---|---|---|
| Datos necesarios | ¿Cuántos ejemplos etiquetados tengo? | Pocos datos → lineales, Naive Bayes, SVM, o transfer learning; muchas etiquetas → árboles boosted o redes |
| Coste de entrenamiento | ¿Cuánto tarda/cuesta reentrenar? | Naive Bayes y lineales: segundos; GB: minutos afinando; redes: horas + GPU |
| Latencia de inferencia | ¿Cuántos ms tengo para predecir? | Lineales y NB: microsegundos; árboles: rápidos; SVM kernel y redes grandes: cuidado |
| Interpretabilidad | ¿Debo explicar cada predicción? | Coeficientes (lineales/logística) > importancias (árboles) > atribuciones post-hoc (redes) |
| Potencial de mejora | ¿Mejorará si llegan más datos? | Mira la learning curve (§4): si la validación sigue subiendo, las redes tienen más recorrido |

**Y antes que cualquier modelo: los baselines.** Una métrica por sí sola significa poco; solo cobra sentido contra una referencia (Huyen, cap. 6). Cinco baselines útiles en casi cualquier caso de uso:

| Baseline | Qué es | Ejemplo |
|---|---|---|
| Aleatorio | Predecir al azar (uniforme o siguiendo la distribución de etiquetas) | Con 90/10 de desbalance, el azar ya logra accuracy 0.82 (ver §19.2) |
| Heurística simple | Una regla de negocio sin ML | Ordenar el feed por cronología inversa y medir el tiempo de uso |
| Regla cero (*zero rule*) | Predecir siempre la clase mayoritaria | Recomendar la app más usada del usuario: si acierta el 70%, tu modelo debe superarlo con claridad |
| Humano | Lo que lograría un experto | Conducción autónoma vs. conductor humano |
| Solución existente | El sistema actual (if/else de negocio, proveedor externo) | Tu modelo no necesita ganarle si es mucho más barato u operable |

:::note[PRACTÍCALO]
Antes de entrenar nada en tu próximo proyecto, calcula la regla cero con `sklearn.dummy.DummyClassifier(strategy="most_frequent")` (o `DummyRegressor` con la media) y anótala. Toda métrica que reportes después debe leerse como distancia a ese número. Distinguir entre "un buen sistema" y "un sistema útil" empieza ahí: un modelo ligeramente peor que la solución existente puede ser útil si es más simple o barato, y uno espectacular puede ser inútil si nadie confía en él.
:::

## 19.2 · ¿Qué métrica reporto?

| Problema | Métrica principal | Cuidado con… |
|---|---|---|
| Regresión | RMSE (unidades de $y$) + R² | Outliers inflan RMSE: mira también MAE |
| Clasificación balanceada | Accuracy + matriz de confusión | Esconde qué clase falla: mira la matriz |
| Clasificación desbalanceada | F1 / curva P-R (average precision) | Accuracy y hasta ROC-AUC pueden verse bien siendo inútiles |
| Ranking / scoring por probabilidad | ROC-AUC | No depende del umbral, pero ignora calibración |
| Costos asimétricos de error | Recall o precision según el costo + umbral ajustado | El umbral 0.5 casi nunca es el óptimo de negocio |
| Clustering | Silueta (o BIC en GMM) | No hay $y$: valida también con conocimiento del dominio |

**Ninguna métrica significa nada sin baseline.** Huyen cuenta el caso de un equipo eufórico porque su clasificador alcanzaba F1 = 0.90… en una tarea donde la clase positiva era el 90% de los datos: un modelo que predijera al azar la clase positiva el 90% de las veces lograría aproximadamente el mismo F1 (Huyen, cap. 6). Los números del azar son más altos de lo que la intuición sugiere. Para una tarea con NEGATIVE al 90% y POSITIVE al 10%:

| Predicción aleatoria | Qué hace | F1 | Accuracy |
|---|---|---|---|
| Uniforme | Predice cada clase con probabilidad 50% | 0.167 | 0.5 |
| Según la distribución de etiquetas | Predice NEGATIVE el 90% y POSITIVE el 10% | 0.1 | 0.82 |

Ese accuracy de 0.82 "gratis" es exactamente lo que la fila de clasificación desbalanceada de la tabla advierte: con desbalance, accuracy alto puede ser indistinguible de no haber aprendido nada.

**Calibración: la dimensión que ROC-AUC ignora.** Un modelo está **calibrado** si, cuando predice probabilidad 0.7, el evento ocurre ~70% de las veces. Para *rankear* no hace falta; para *estimar cantidades* (conteos de clics, presupuesto de la campaña de retención) sí. Diagnóstico con `calibration_curve`, arreglo con `CalibratedClassifierCV`; la logística sale calibrada de fábrica — por eso la tabla de 19.1 dice "lineal, **calibrada**" (desarrollo y código en §9.3).

**Costos asimétricos: ponles cara.** La fila "Recall o precision según el costo" se entiende mejor con los dos ejemplos canónicos del trade-off FP/FN: en el desbloqueo por huella dactilar, un falso positivo (dejar entrar a un intruso) es mucho peor que un falso negativo (pedirte el dedo otra vez) → prioriza **precision** y sube el umbral; en el cribado de una enfermedad contagiosa, un falso negativo (mandar a casa a un enfermo) es mucho peor → prioriza **recall** y baja el umbral. El umbral 0.5 solo es óptimo cuando ambos errores cuestan lo mismo, que en negocio es casi nunca.

:::caution[ERROR TÍPICO]
Reportar una métrica sin tres acompañantes: el **baseline** (¿cuánto da el azar / la regla cero / el sistema actual?), la **matriz de confusión** (¿qué clase falla y en qué dirección?) y el **contexto de costo** (¿qué error es más caro?). "F1 = 0.90" sin baseline es ininterpretable — §19.2 arriba.
:::

## 19.3 · El recetario sklearn (se repite en todos los proyectos)

```python
from sklearn.model_selection import GridSearchCV
pipe = Pipeline([("escala", StandardScaler()),
                 ("modelo", LogisticRegression(max_iter=2000))])
malla = {"modelo__C": [0.01, 0.1, 1, 10]}
busqueda = GridSearchCV(pipe, malla, scoring="f1",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
Xtr, Xte, ytr, yte = train_test_split(X_bc, y_bc, test_size=.2,
                                      stratify=y_bc, random_state=SEMILLA)
busqueda.fit(Xtr, ytr)                       # CV solo dentro del train
print("mejores hiperparámetros:", busqueda.best_params_,
      f"| F1 (CV): {busqueda.best_score_:.3f}")
print(f"F1 en test (UNA sola vez, al final): "
      f"{f1_score(yte, busqueda.predict(Xte)):.3f}")
```

**Salida**
```text
mejores hiperparámetros: {'modelo__C': 0.1} | F1 (CV): 0.986
F1 en test (UNA sola vez, al final): 0.979
```

:::note[CONCEPTO CLAVE]
Este bloque condensa el curso entero: partición estratificada honesta → Pipeline (sin fugas) → validación cruzada para elegir hiperparámetros → test tocado una única vez. Si solo memorizas un patrón de código, que sea este. En la terminología de Albon, lo que hace `GridSearchCV` se llama **model selection** en sentido amplio: no solo elegir hiperparámetros de un algoritmo, sino potencialmente elegir entre algoritmos distintos — 10 configuraciones de una SVM y 10 de un Random Forest son simplemente 20 modelos candidatos compitiendo (Albon, cap. 12). Y al terminar, `GridSearchCV` reentrena el mejor modelo con todos los datos: eso es `best_estimator_`.
:::

**Cuánto cuesta la fuerza bruta.** `GridSearchCV` entrena *todas* las combinaciones por *todos* los folds: en el ejemplo de arriba, 4 valores de `C` × 5 folds = 20 ajustes; con 10 valores de `C`, 2 penalizaciones y 5 folds ya son 10 × 2 × 5 = 100 modelos entrenados. El producto cartesiano explota rápido. Tres aceleradores estándar:

1. **`RandomizedSearchCV`**: en vez de la malla completa, muestrea `n_iter` combinaciones de distribuciones que tú defines (por ejemplo, `C` uniforme en un rango, o log-uniforme). Controlas el presupuesto exacto de cómputo y, en la práctica, encuentra modelos comparables a la búsqueda exhaustiva con una fracción del coste — es el método respaldado por el clásico *Random Search for Hyper-Parameter Optimization* de Bergstra y Bengio.
2. **`n_jobs=-1`**: paraleliza el entrenamiento de candidatos usando todos los núcleos de la máquina; el mismo grid puede pasar de minutos a segundos sin cambiar nada más.
3. **Métodos específicos del algoritmo**: para algunos modelos existe una versión `*CV` que explota la estructura del problema y es mucho más rápida que el grid genérico — `LogisticRegressionCV(Cs=100)`, `RidgeCV`, `LassoCV`, `ElasticNetCV`. Su limitación: suelen buscar solo sobre *un* hiperparámetro (el de regularización), no sobre combinaciones arbitrarias.

```python
# ADICIONAL: búsqueda aleatoria con presupuesto fijo (Albon, cap. 12)
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV
busqueda_rnd = RandomizedSearchCV(
    pipe, {"modelo__C": loguniform(1e-3, 1e2)},
    n_iter=20, scoring="f1", n_jobs=-1,           # 20 candidatos, todos los núcleos
    cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
    random_state=SEMILLA)
busqueda_rnd.fit(Xtr, ytr)
print("C elegido:", round(busqueda_rnd.best_params_["modelo__C"], 3),
      f"| F1 (CV): {busqueda_rnd.best_score_:.3f}")
```

**Buscar también el algoritmo (no solo sus hiperparámetros).** El espacio de búsqueda de sklearn admite una lista de diccionarios donde el propio paso `"modelo"` del Pipeline es un "hiperparámetro" más: así una sola búsqueda compara logística contra Random Forest, cada uno con su propia malla. Es la versión automatizada de la tabla 19.1 — y, ojo, sigue aplicando el consejo 3 de Huyen: dale a cada algoritmo un presupuesto de búsqueda comparable o la comparación estará sesgada.

```python
# ADICIONAL: un solo GridSearchCV que elige entre dos algoritmos (Albon, cap. 12)
from sklearn.ensemble import RandomForestClassifier
espacio = [{"modelo": [LogisticRegression(max_iter=2000)],
            "modelo__C": [0.01, 0.1, 1, 10]},
           {"modelo": [RandomForestClassifier(random_state=SEMILLA)],
            "modelo__n_estimators": [100, 300],
            "modelo__max_depth": [None, 5, 10]}]
buscador = GridSearchCV(pipe, espacio, scoring="f1", n_jobs=-1,
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
buscador.fit(Xtr, ytr)
print("ganador:", type(buscador.best_estimator_.named_steps["modelo"]).__name__)
```

El mismo truco vale para el preprocesamiento: si el Pipeline incluye un paso de PCA, `"pca__n_components": [5, 10, 20]` entra en la malla como un hiperparámetro más, y la validación cruzada decide cuántos componentes retener. La clave: el preprocesamiento vive *dentro* de la búsqueda — preprocesar todo el dataset y *luego* lanzar `GridSearchCV` es data leakage (ver §5); la moraleja del curso, confirmada por Albon, cap. 12.

:::tip[NIVEL EXPERTO]
¿Y si no puedes permitirte apartar un test set? El F1 de CV que reporta `busqueda.best_score_` está **optimistamente sesgado**: usaste esos mismos datos para *elegir* los hiperparámetros, así que no pueden servir también para *evaluar* el resultado de la elección. La solución de las notas es el test set final tocado una sola vez. La alternativa cuando los datos escasean es la **validación cruzada anidada** (*nested CV*): la CV "interior" (el `GridSearchCV`) selecciona el mejor modelo y una CV "exterior" lo evalúa sin sesgo — en código, basta envolver el buscador: `cross_val_score(busqueda, X, y)`. El coste es multiplicativo: candidatos × folds interiores × folds exteriores. En el snippet de abajo: 4 candidatos de `C` × 5 folds interiores × 5 folds exteriores (el default de `cross_val_score`) = 100 ajustes, más 5 reentrenamientos del mejor modelo (uno por fold exterior). Y escala rápido: el ejemplo del libro de Albon, con 20 candidatos y k=3 folds exteriores, ya entrena 300 modelos. Ambas estrategias responden a la misma regla: **el dato que eligió no puede ser el dato que evalúa**.
:::

```python
# ADICIONAL: nested CV — evaluación insesgada sin test set aparte (Albon, cap. 12)
from sklearn.model_selection import cross_val_score
f1_insesgado = cross_val_score(busqueda, X_bc, y_bc, scoring="f1").mean()
print(f"F1 (nested CV, insesgado): {f1_insesgado:.3f}")
```

## 19.4 · Del notebook a producción: guardar, cargar y vigilar

```python
import joblib
joblib.dump(gs_gb.best_estimator_, "/tmp/modelo_churn.joblib")   # pipeline COMPLETO
modelo_cargado = joblib.load("/tmp/modelo_churn.joblib")
cliente_nuevo = pd.DataFrame([{"antiguedad_meses": 4, "cargo_mensual": 96.0,
                               "tickets_soporte": 3, "plan": "básico",
                               "region": "sur"}])
p = modelo_cargado.predict_proba(cliente_nuevo)[0, 1]
print(f"p(churn) del cliente nuevo: {p:.2f}",
      "-> priorizar retención" if p > .5 else "-> riesgo bajo")
import os; print("tamaño en disco:",
                 round(os.path.getsize("/tmp/modelo_churn.joblib")/1024), "KB")
```

**Salida**
```text
p(churn) del cliente nuevo: 0.96 -> priorizar retención
tamaño en disco: 157 KB
```

:::tip[NIVEL EXPERTO]
Se serializa el pipeline completo (preprocesamiento + modelo), nunca el modelo solo, y se fijan las versiones de librerías — un joblib de sklearn 1.8 puede no abrir en otra (flujo completo en §18.4). El matiz propio de esta tabla: el *training-serving skew* — transformaciones distintas en train y en serving — se detecta desplegando pronto, no en el notebook; es el argumento práctico del "empieza simple" (§8.2).
:::

**El drift tiene apellidos.** Con la descomposición $P(X, Y) = P(Y \mid X)\,P(X) = P(X \mid Y)\,P(Y)$, los tres tipos canónicos de *data distribution shift* son (Huyen, cap. 8):

| Tipo | Qué cambia | Qué se mantiene |
|---|---|---|
| Covariate shift | $P(X)$ — la distribución de las entradas | $P(Y \mid X)$ — la relación entrada→salida |
| Label shift | $P(Y)$ — la proporción de cada clase | $P(X \mid Y)$ — cómo se ven las entradas dada la clase |
| Concept drift | $P(Y \mid X)$ — el significado de las entradas | $P(X)$ — las entradas se ven igual |

En producción importa menos clasificar el shift que decidir qué hacer: monitorizar, diagnosticar, reentrenar con datos recientes (ejemplos y detección en §18.4).

## Aplicaciones reales

- **Priorización de retención (churn).** El flujo completo de esta sección es el estándar de la industria: pipeline serializado sirviendo `predict_proba`, umbral ajustado al costo de la campaña (llamar a un cliente que no se iba cuesta poco; perder uno que se iba cuesta mucho → recall), y monitoreo de label shift cuando el mercado cambia.
- **Detección de fraude.** Caso de manual de desbalance extremo: accuracy y ROC-AUC engañan, manda la curva precision-recall; y el concept drift es estructural, porque los defraudadores se adaptan al detector — el reentrenamiento periódico no es opcional.
- **Click-through rate y publicidad.** El ejemplo de Huyen de por qué la calibración importa: para rankear anuncios basta el orden, pero para facturar y presupuestar hay que *contar* clics, y eso exige probabilidades calibradas (Huyen, cap. 6). Es también el nicho donde los ensembles sobreviven en producción: una mejora pequeña de métrica se traduce en mucho dinero.
- **Scoring crediticio.** Donde la columna "interpretabilidad" de la tabla de criterios manda por regulación: la logística con coeficientes legibles como odds sigue ganando contratos frente a modelos más potentes pero opacos.
- **Sistemas con latencia estricta.** Buscadores, pricing en tiempo real: gradient boosting sobre features tabulares sigue siendo el caballo de batalla precisamente por su relación rendimiento/latencia (Huyen, cap. 6).

## Errores comunes y malinterpretaciones

- **"El modelo SOTA será el mejor para mi problema."** SOTA significa mejor *en benchmarks académicos estáticos*: ni tus datos, ni tu presupuesto, ni tu latencia (Huyen, cap. 6). Empieza por la tabla 19.1, no por arXiv.
- **Reportar `best_score_` de la CV como rendimiento final.** Ese número eligió los hiperparámetros, luego está sesgado al alza. Rendimiento honesto = test apartado tocado una vez, o nested CV (Albon, cap. 12).
- **Comparar algoritmos con presupuestos desiguales.** 100 experimentos para tu favorito y 3 para el rival no es una comparación, es una profecía autocumplida (Huyen, cap. 6).
- **Celebrar un F1 alto sin mirar el baseline aleatorio.** Sin baseline, ininterpretable (el caso F1=0.90, en §19.2).
- **Confundir ranking con probabilidad.** Un ROC-AUC alto garantiza buen *orden*, no buenas *probabilidades*; si el negocio consume las probabilidades (conteos, presupuestos), verifica la calibración (Huyen, cap. 6).
- **Serializar el modelo sin el preprocesamiento.** Producción aplicará otras transformaciones y el modelo fallará en silencio — los modelos de ML no lanzan excepciones cuando se equivocan, solo predicen mal.
- **Asumir que el modelo desplegado sigue vigente.** Las métricas de validación describen el mundo del día del entrenamiento; covariate shift, label shift o concept drift las invalidan sin avisar (Huyen, cap. 8).

## Conexiones con otros temas

- **El mapa de costos es el índice del curso entero**: cada fila remite a su clase (lineal y gradiente, regularización, logística, árboles y boosting, SVM, clustering). La columna "cómo la optimiza" conecta con descenso por gradiente (clases iniciales) y EM/Lloyd (clustering).
- **Métricas y umbrales**: la tabla 19.2 resume las clases de evaluación; la calibración añade la tercera pata (orden, umbral, probabilidad) y enlaza con la regresión logística como modelo calibrado por construcción (Huyen, cap. 6).
- **Learning curves y bias-varianza**: el consejo "rendimiento hoy vs. mañana" es la versión de producción del diagnóstico bias-varianza: si la curva de validación sigue subiendo con más datos, estás limitado por datos, no por el modelo (Huyen, cap. 6).
- **Drift y el ciclo de vida MLOps**: 19.4 abre la puerta a lo que sigue después de este curso — monitoreo, reentrenamiento continuo, feature stores y versionado de modelos (Huyen, caps. 6 y 8).

## Ideas clave para recordar

- Casi todo algoritmo = **hipótesis + costo + optimizador**. Cambiar una pieza genera otro algoritmo: ese patrón comprime el curso en una tabla.
- Cada modelo lleva **supuestos** implícitos (linealidad, independencia condicional, IID, esfericidad…); elegir modelo es elegir los supuestos que tus datos violan menos: "todos los modelos están equivocados, pero algunos son útiles" (Huyen, cap. 6).
- **Empieza simple**: baseline, depurable, desplegable (ver §8.2).
- **Evita la trampa SOTA y los sesgos humanos**: compara bajo presupuestos iguales y en *tus* datos (Huyen, cap. 6).
- Una métrica sin **baseline** (azar, regla cero, heurística, humano, sistema actual) es ininterpretable (§19.2).
- ROC-AUC mide orden; la **calibración** mide si las probabilidades son creíbles — y solo la necesitas cuando el negocio consume probabilidades, no rankings (Huyen, cap. 6).
- El patrón sklearn: **split estratificado → Pipeline → CV para hiperparámetros → test una sola vez**. Variantes: `RandomizedSearchCV` para presupuesto fijo, espacio de búsqueda multi-algoritmo, nested CV cuando no hay test que apartar (Albon, cap. 12).
- A producción va el **pipeline completo serializado**, y desde el día uno: registrar predicciones y vigilar covariate/label/concept drift, porque toda métrica de validación caduca (Huyen, cap. 8).

## Preguntas de estudio

1. **¿Qué tres decisiones definen casi cualquier algoritmo del curso según el mapa de costos?** *Elegir la hipótesis (la forma de $\hat{y}$), la función de costo que se optimiza y el algoritmo de optimización; cambiar una sola celda produce otro algoritmo (p. ej., logística = lineal + sigmoide + entropía cruzada).*
2. **¿Por qué "estado del arte" no implica "mejor para tu problema"?** *Porque SOTA se mide en benchmarks académicos estáticos: no garantiza buen rendimiento en tus datos ni cumple tus restricciones de coste y latencia; si algo más simple resuelve el problema, es la mejor solución (Huyen, cap. 6).*
3. **Da las tres razones por las que conviene empezar con el modelo más simple.** *Despliegue temprano, depurabilidad y baseline — el consejo 2 de 19.1; desarrollo completo en §8.2.*
4. **En un dataset con 90% de clase negativa, ¿qué accuracy logra un modelo que predice al azar siguiendo la distribución de etiquetas, y qué implica?** *Aproximadamente 0.82 (0.9·0.9 + 0.1·0.1); implica que un accuracy de ~0.82 con ese desbalance es indistinguible de no haber aprendido nada — toda métrica necesita su baseline (Huyen, cap. 6).*
5. **¿Qué significa que un modelo esté calibrado y cuándo es imprescindible?** *Que cuando predice probabilidad p, el evento ocurre ~p de las veces. Es imprescindible cuando el negocio consume las probabilidades (estimar conteos, presupuestos); para rankear basta el orden. Se diagnostica con calibration_curve y se corrige con CalibratedClassifierCV (Huyen, cap. 6).*
6. **¿Por qué el `best_score_` de un `GridSearchCV` no es una estimación honesta del rendimiento, y qué dos remedios existen?** *Porque esos datos se usaron para elegir los hiperparámetros, sesgando la métrica al alza. Remedios: evaluar una única vez en un test apartado (el patrón de las notas) o usar nested CV envolviendo el buscador en cross_val_score (Albon, cap. 12).*
7. **¿Cuándo preferirías `RandomizedSearchCV` sobre `GridSearchCV`?** *Cuando el producto cartesiano de la malla es demasiado caro: la búsqueda aleatoria muestrea n_iter combinaciones de distribuciones definidas por el usuario, fija el presupuesto de cómputo y suele hallar modelos comparables con mucho menos coste (Albon, cap. 12).*
8. **En el desbloqueo por huella y en el cribado de una enfermedad, ¿qué métrica priorizas en cada caso y por qué?** *Huella: precision (un falso positivo deja entrar a un intruso, el error caro). Cribado: recall (un falso negativo manda a casa a un enfermo). El trade-off FP/FN se decide por el costo de cada error, no por el umbral 0.5 (Huyen, cap. 6).*
9. **Según la advertencia pragmática de Huyen, ¿por qué en producción importa menos clasificar el tipo de shift que decidir qué hacer?** *Porque ante un shift real la respuesta operativa es casi siempre la misma: monitorizar, diagnosticar y reentrenar con datos recientes (ver §18.4).*
10. **¿Por qué se serializa el pipeline completo y no solo el modelo?** *Para que producción aplique exactamente las mismas transformaciones con las estadísticas aprendidas en train (μ, σ, categorías); serializar solo el modelo invita al training-serving skew, un fallo silencioso que solo se detecta desplegando (notas; Huyen, cap. 6).*
