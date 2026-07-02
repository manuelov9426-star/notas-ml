---
title: "5 · Diseño experimental: train / validación / test (Clase 4)"
kicker: "Parte B · Conceptos transversales"
chapterMeta: "Clase 4 del curso · 4 figuras · 2 ejercicios"
---


Si eliges hiperparámetros mirando el conjunto de prueba, el test deja de ser una medida honesta: ya lo usaste para decidir. Por eso el curso separa tres roles:

| Conjunto | Para qué sirve | Cuántas veces lo miras |
|---|---|---|
| Entrenamiento | Ajustar los parámetros $\theta$ del modelo | Muchas (cada época / cada ajuste) |
| Validación | Comparar modelos e hiperparámetros | Varias (una por configuración) |
| Prueba (test) | Estimación final y honesta del error de generalización | Una sola vez, al final |

La lógica detrás de esta separación es simple pero profunda: nuestro objetivo nunca es saber qué tan bien predice el modelo sobre los datos que ya vio, sino sobre datos que *no ha visto jamás* — un cliente nuevo, una imagen nueva, una transacción nueva. Evaluar sobre el propio entrenamiento es un ejercicio fundamentalmente erróneo, porque el modelo puede haber memorizado en lugar de aprendido (Albon, cap. 11). El test simula ese "dato del futuro": por eso solo puede tocarse una vez. Cada mirada adicional al test lo convierte, de facto, en un segundo conjunto de validación, y la estimación que produce deja de ser insesgada.

Chip Huyen añade una advertencia de producción que conviene tener presente desde ya: si los datos están correlacionados con el tiempo (precios, clics, demanda), la división ni siquiera debe ser aleatoria, sino *temporal* — entrenar con el pasado y validar/testear con el futuro —, porque una división aleatoria filtra información del futuro hacia el entrenamiento (Huyen, cap. 5). Esto se desarrolla en 5.4.

:::note[DE LAS DIAPOSITIVAS]
Tras elegir hiperparámetros con validación, se reentrena el modelo final con todos los datos disponibles (train + validación). Desventaja de un único split: con pocos datos la estimación queda inestable (alta varianza del estimador del error) — ahí entra la validación cruzada k-fold.
:::

:::note[CONCEPTO CLAVE]
El hold-out (un único split) tiene dos debilidades estructurales: (1) la estimación del error depende fuertemente de *qué* observaciones cayeron en el test — con pocos datos, dos splits distintos pueden dar métricas muy diferentes —, y (2) el modelo no se entrena con todos los datos disponibles ni se evalúa sobre todos ellos, desperdiciando información en ambas direcciones. La validación cruzada k-fold resuelve exactamente estas dos debilidades, señala Albon.
:::

## 5.1 · Validación cruzada k-fold y la versión estratificada

k-fold divide los datos en k partes, entrena k veces (cada vez validando en una parte distinta) y promedia. Se obtiene la media (qué tan bueno es el modelo) y la desviación (qué tan estable es la estimación). Para clasificación con clases desbalanceadas, `StratifiedKFold` mantiene la proporción de clases en cada fold:

```python
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
n = 40
y_des = np.array([0] * 32 + [1] * 8)        # desbalanceado y ORDENADO: peor caso
fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
mapa_split = ListedColormap(["#c9dcf9", ROJO]); mapa_clase = ListedColormap([GRIS, VERDE])
for ax, cv, nombre in zip(axes, [KFold(5), StratifiedKFold(5)],
                          ["KFold(5)", "StratifiedKFold(5)"]):
    for fold, (tr, va) in enumerate(cv.split(np.zeros(n), y_des)):
        marca = np.zeros(n); marca[va] = 1
        ax.scatter(range(n), [fold]*n, c=marca, cmap=mapa_split, marker="s", s=42)
    ax.scatter(range(n), [-1.4]*n, c=y_des, cmap=mapa_clase, marker="s", s=42)
    ax.set_yticks(list(range(5)) + [-1.4],
                  [f"fold {i+1}" for i in range(5)] + ["clase real"])
    ax.set_title(nombre); ax.set_xlabel("índice de la instancia"); ax.grid(False)
axes[0].set_ylabel("rojo = validación")
plt.suptitle("Con clases desbalanceadas y ordenadas, KFold deja folds sin clase minoritaria",
             y=1.04, weight="bold", fontsize=10)
plt.tight_layout(); plt.show()
```

![KFold vs StratifiedKFold con clases desbalanceadas](../../../assets/figuras/fig_p025.png)
*Figura 5.1 — Comparación de los folds de validación (rojo) de `KFold(5)` y `StratifiedKFold(5)` sobre 40 instancias ordenadas por clase (la fila inferior "clase real" muestra la minoritaria en verde, concentrada al final). Con `KFold`, solo el fold 5 contiene ejemplos de la clase minoritaria; `StratifiedKFold` reparte unos pocos índices verdes en cada fold, garantizando su presencia en los cinco.*

Formalmente, si $E_i$ es el error medido en el fold $i$, el estimador de validación cruzada es

$$\hat{E}_{\text{CV}} = \frac{1}{k}\sum_{i=1}^{k} E_i, \qquad s_{\text{CV}} = \sqrt{\frac{1}{k}\sum_{i=1}^{k}\left(E_i - \hat{E}_{\text{CV}}\right)^2},$$

donde la media estima la calidad del modelo y la desviación $s_{\text{CV}}$ cuantifica cuánto fluctúa esa estimación de un fold a otro. Tres consideraciones prácticas de la receta de validación cruzada de Albon (cap. 11):

1. **k-fold asume datos i.i.d.** (independientes e idénticamente distribuidos). Si lo son, conviene barajar antes de asignar a folds (`shuffle=True`); si no lo son (series de tiempo, grupos), barajar es justamente lo prohibido — ver 5.4.
2. **En clasificación, estratifica.** Cada fold debe contener aproximadamente el mismo porcentaje de cada clase que el dataset completo: si el 80% de las observaciones son de la clase mayoritaria, cada fold debe tener ~80% de esa clase. Eso es exactamente lo que hace `StratifiedKFold`, y el gráfico de arriba muestra el desastre cuando no se hace: con datos ordenados y desbalanceados, `KFold` produce folds de validación sin un solo ejemplo de la clase minoritaria, con lo que métricas como recall o F1 quedan indefinidas o engañosas.
3. **Todo preprocesamiento se ajusta solo con el train de cada fold** y luego se *aplica* (transform, no fit) a la parte de validación. La forma estructural de garantizarlo es el `Pipeline` (la receta anti-leakage, en 5.6).

La estratificación no es una idea exclusiva de la validación cruzada: es un caso particular del *muestreo estratificado* clásico — dividir la población en los grupos que importan (estratos) y muestrear de cada uno por separado, garantizando que ninguna clase rara quede fuera de la selección. Su límite aparece cuando una muestra puede pertenecer a varios grupos a la vez, como en tareas multietiqueta, donde estratificar deja de estar bien definido (Huyen, cap. 4).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
X_bc, y_bc = load_breast_cancer(return_X_y=True)
modelo = Pipeline([("escala", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=2000))])
scores = cross_val_score(modelo, X_bc, y_bc, scoring="f1",
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
print("F1 por fold:", scores.round(3))
print(f"F1 = {scores.mean():.3f} ± {scores.std():.3f}   (media alta + desviación baja = bueno y estable)")
```

**Salida**

```text
F1 por fold: [0.979 0.959 0.973 0.993 0.993]
F1 = 0.979 ± 0.013   (media alta + desviación baja = bueno y estable)
```

Nota sobre el uso de F1 aquí y no accuracy: con clases desbalanceadas, accuracy y tasa de error son métricas insuficientes porque tratan todas las clases por igual y quedan dominadas por la clase mayoritaria — recuerda el baseline trivial de 4.2: un modelo que siempre predice la clase mayoritaria ya logra un accuracy alto sin haber aprendido nada útil. De ahí que el curso use `scoring="f1"`: penaliza al modelo que ignora la clase minoritaria. Huyen recomienda además la curva precision-recall sobre la ROC cuando el desbalance es severo, porque da una imagen más informativa del desempeño en la clase positiva rara.

**¿Y si el desbalance es severo?** El desbalance de clases es la norma en el mundo real, no la excepción: fraude (≈0.07% de las transacciones), churn, cribado de enfermedades, filtrado de currículums. Además de elegir la métrica correcta, existen dos familias de remedios:

- **Métodos a nivel de datos (remuestreo)**: *oversampling* (añadir copias o ejemplos sintéticos de la clase minoritaria — SMOTE genera puntos nuevos como combinaciones convexas de vecinos minoritarios) y *undersampling* (eliminar ejemplos de la mayoritaria — Tomek links elimina el ejemplo mayoritario de cada par cercano de clases opuestas, aclarando la frontera a costa de perder sus sutilezas). El oversampling arriesga overfitting a las copias; el undersampling arriesga perder información valiosa; y ambos han demostrado eficacia sobre todo en datos de baja dimensión.
- **Métodos a nivel de algoritmo (pesos)**: mantener los datos intactos y modificar la función de pérdida. En su forma simple, dar a cada clase un peso inversamente proporcional a su frecuencia, $W_i = N / n_i$, de modo que equivocarse en la clase rara cueste más; versiones más finas usan una matriz de costos $C_{ij}$ (*cost-sensitive learning*: $L(x;\theta)=\sum_j C_{ij}\,P(j\,|\,x;\theta)$) o la *focal loss*, que sube el peso de los ejemplos que el modelo aún clasifica mal.

**Código adicional** — en sklearn, el método a nivel de algoritmo es una sola palabra clave y, a diferencia del remuestreo, no toca los datos ni interfiere con la validación cruzada:

```python
# Pesos de clase inversos a la frecuencia: la clase rara pesa más en la pérdida
modelo_pesado = Pipeline([("escala", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=2000,
                                                     class_weight="balanced"))])
scores_w = cross_val_score(modelo_pesado, X_bc, y_bc, scoring="f1",
                           cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
print(f"F1 con class_weight='balanced': {scores_w.mean():.3f} ± {scores_w.std():.3f}")
```

:::caution[ERROR TÍPICO]
Fuga de datos (data leakage): el error que arruina proyectos. Regla: divide primero, ajusta solo con train (la receta completa y su taxonomía, en 5.6) — el `Pipeline`, como arriba, la garantiza dentro de cada fold automáticamente.
:::

:::caution[ERROR TÍPICO]
Si remuestreas (oversampling/undersampling) para combatir el desbalance, hazlo SOLO sobre el train de cada fold y **nunca evalúes sobre datos remuestreados**: estarías midiendo el desempeño sobre una distribución artificial que no existe en producción, y el modelo sobreajustará a ella. Y el oversampling hecho *antes* de dividir es la fuga de duplicados de la taxonomía de 5.6.
:::

:::tip[NIVEL EXPERTO]
Búsqueda de hiperparámetros = validación cruzada sistematizada: `GridSearchCV(modelo, malla, cv=5)` prueba cada combinación con k-fold y se queda con la mejor; `RandomizedSearchCV` muestrea la malla cuando es enorme. Para reportar un error honesto del proceso completo se usa CV anidada: un lazo externo evalúa y uno interno elige hiperparámetros. El caso extremo de k-fold es *leave-one-out* (k = número de observaciones): máximo aprovechamiento de los datos, máximo costo computacional — útil solo con datasets muy pequeños, apunta Albon.
:::

## 5.2 · Curvas de aprendizaje: ¿me sirven más datos?

La definición de las dos curvas de diagnóstico, su lectura en clave sesgo/varianza y la decisión "¿pagar por más datos?" viven en la sección 4 (ver §4). La novedad aquí es metodológica: cada punto de la curva se estima ahora con validación cruzada completa, no con una única partición.

```python
from sklearn.model_selection import learning_curve, validation_curve
tam, sc_tr, sc_va = learning_curve(
    Pipeline([("e", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]),
    X_bc, y_bc, train_sizes=np.linspace(.1, 1., 7),
    cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA), scoring="f1")
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_moons
# Setup: Xm, ym es el dataset 2D de "las lunas" del original del curso
Xm, ym = make_moons(n_samples=420, noise=0.24, random_state=SEMILLA)
prof = range(1, 13)
vtr, vva = validation_curve(DecisionTreeClassifier(random_state=SEMILLA),
                            Xm, ym, param_name="max_depth",
                            param_range=prof, cv=5, scoring="accuracy")
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1))
axes[0].plot(tam, sc_tr.mean(1), "o-", color=AZUL, label="train")
axes[0].plot(tam, sc_va.mean(1), "s-", color=ROJO, label="validación")
axes[0].fill_between(tam, sc_va.mean(1)-sc_va.std(1), sc_va.mean(1)+sc_va.std(1),
                     color=ROJO, alpha=.15)
axes[0].set(title="Curva de aprendizaje (logística)", xlabel="nº de instancias de train",
            ylabel="F1"); axes[0].legend(fontsize=8)
axes[1].plot(list(prof), vtr.mean(1), "o-", color=AZUL, label="train")
axes[1].plot(list(prof), vva.mean(1), "s-", color=ROJO, label="validación")
axes[1].set(title="Curva de validación (profundidad del árbol)",
            xlabel="max_depth", ylabel="accuracy"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
```

![Curva de aprendizaje y curva de validación](../../../assets/figuras/fig_p027.png)
*Figura 5.2 — Izquierda: curva de aprendizaje de la regresión logística — train y validación convergen altas (F1 ≈ 0.98) al crecer el número de instancias, con la banda de ±1 desviación estrechándose: modelo sano al que más datos ya aportan poco. Derecha: curva de validación del árbol según `max_depth` — el accuracy de train sube hasta ~1.0 mientras la validación se estanca en ~0.90 a partir de profundidad 2; la brecha creciente es la firma del overfitting.*

Las bandas sombreadas (`fill_between` con ±1 desviación entre folds) no son decoración: indican si la diferencia entre dos puntos de la curva es real o ruido de muestreo — la misma lógica que motivará la regla del un error estándar en 5.5. Y el máximo de la curva de validación (derecha) señala la zona de complejidad adecuada: exactamente el punto que `GridSearchCV` busca de forma automática en la sección siguiente.

:::note[PRACTÍCALO]
Antes de pedir presupuesto para etiquetar 100.000 ejemplos más, dibuja la curva de aprendizaje con los que ya tienes y diagnostica el régimen (ver §4): la curva convierte una discusión de opiniones en una decisión con evidencia.
:::

## 5.3 · GridSearchCV por dentro y CV anidada

```python
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
sub = np.random.RandomState(SEMILLA).choice(len(X_bc), 240, replace=False)
Xs_, ys_ = StandardScaler().fit_transform(X_bc[sub]), y_bc[sub]
malla = {"C": [0.1, 1, 10, 100], "gamma": [1e-3, 1e-2, 1e-1, 1]}
gs = GridSearchCV(SVC(kernel="rbf"), malla, cv=3, scoring="accuracy").fit(Xs_, ys_)
print("mejor combinación:", gs.best_params_, "| score CV:", gs.best_score_.round(3))
scores = np.array(gs.cv_results_["mean_test_score"]).reshape(4, 4)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
im = ax.imshow(scores, cmap="Blues", aspect="auto")
ax.set_xticks(range(4), malla["gamma"]); ax.set_yticks(range(4), malla["C"])
ax.set(xlabel="gamma", ylabel="C", title="GridSearchCV: accuracy media por celda")
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{scores[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if scores[i, j] > scores.mean() else "#1a2433")
fig.colorbar(im, ax=ax, shrink=.85)
plt.tight_layout(); plt.show()
# CV anidada: el lazo externo mide; el interno elige hiperparámetros
anidada = cross_val_score(GridSearchCV(SVC(), malla, cv=3), Xs_, ys_, cv=5)
print(f"CV anidada (estimación honesta del proceso completo): "
      f"{anidada.mean():.3f} ± {anidada.std():.3f}")
```

**Salida**

```text
mejor combinación: {'C': 1, 'gamma': 0.01} | score CV: 0.975
CV anidada (estimación honesta del proceso completo): 0.971 ± 0.021
```

![Mapa de calor de GridSearchCV sobre C y gamma](../../../assets/figuras/fig_p028.png)
*Figura 5.3 — Mapa de calor del accuracy medio de cada celda de la malla 4×4 de `C` × `gamma` para la SVM RBF. La zona oscura (≈0.94–0.97) ocupa el centro-izquierda de la malla, con el máximo 0.97 en C=1, gamma=0.01; toda la columna gamma=1 se desploma a 0.65, mostrando que un solo hiperparámetro mal puesto arruina el modelo.*

**La aritmética de la búsqueda.** GridSearchCV es fuerza bruta con validación cruzada: entrena un modelo por cada combinación de la malla y cada fold. Aquí: 4 valores de `C` × 4 de `gamma` × 3 folds = 48 modelos; en la CV anidada, eso se repite en cada uno de los 5 folds externos (240 ajustes más los reentrenos finales). Esta cuenta crece multiplicativamente con cada hiperparámetro añadido — la "maldición de la dimensionalidad" aplicada a la malla (Albon, cap. 12). Dos detalles prácticos de la implementación que Albon documenta:

- Al terminar, `GridSearchCV` **reentrena automáticamente** el mejor modelo sobre *todos* los datos que recibió (parámetro `refit=True`, activado por defecto), exactamente la práctica de las diapositivas de la introducción: elegir con validación, reentrenar con todo. El objeto resultante se usa como cualquier estimador (`gs.predict(...)`).
- `n_jobs=-1` paraleliza sobre todos los núcleos (las combinaciones son independientes entre sí: el problema es vergonzosamente paralelo) y `verbose=1` informa el progreso en búsquedas largas.

**Cuando la malla explota: RandomizedSearchCV.** En lugar de probar exhaustivamente cada celda, se muestrea un número fijo `n_iter` de combinaciones, ya sea de listas discretas o — más interesante — de *distribuciones continuas* (uniforme, log-uniforme, normal) sobre cada hiperparámetro. Con presupuesto fijo, la búsqueda aleatoria suele encontrar combinaciones tan buenas como la malla completa, porque en la práctica solo unos pocos hiperparámetros importan y el muestreo aleatorio explora más valores distintos de cada uno.

**Código adicional** — la misma búsqueda, en versión aleatoria con presupuesto controlado:

```python
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV
distribuciones = {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-4, 1e1)}
rs = RandomizedSearchCV(SVC(kernel="rbf"), distribuciones, n_iter=20, cv=3,
                        scoring="accuracy", random_state=SEMILLA, n_jobs=-1).fit(Xs_, ys_)
print("aleatoria:", {k: float(round(v, 4)) for k, v in rs.best_params_.items()},
      "| score CV:", rs.best_score_.round(3))
```

**Buscar también el preprocesamiento (y el algoritmo).** La malla no se limita a hiperparámetros del modelo: si el estimador es un `Pipeline`, la sintaxis `paso__parametro` permite incluir en la búsqueda decisiones de preprocesamiento — por ejemplo, `"pca__n_components": [1, 2, 3]` trata el número de componentes de PCA como un hiperparámetro más, y la CV interna garantiza que cada PCA se ajuste solo con el train de su fold. Incluso puede buscarse sobre *varios algoritmos a la vez*, pasando una lista de espacios de búsqueda donde cada uno fija un estimador distinto: la "selección de modelo" unifica elegir el algoritmo y sus hiperparámetros en un solo problema.

:::tip[NIVEL EXPERTO]
El `best_score_` de GridSearchCV es ligeramente optimista: elegiste el máximo entre muchas combinaciones evaluadas con los mismos folds (un mini-overfit a la validación). La CV anidada corrige eso: cada fold externo nunca participa en la elección de hiperparámetros. Repórtala cuando el número que des tenga consecuencias. Albon lo formula así: como usaste esos datos para *seleccionar* los mejores hiperparámetros, no puedes usar los mismos datos para *evaluar* el modelo resultante — la solución es envolver la CV de búsqueda dentro de otra CV: la interna selecciona, la externa entrega la evaluación insesgada. En el ejemplo del curso se ve el efecto en miniatura: 0.975 (optimista) frente a 0.971 ± 0.021 (honesto). La diferencia parece pequeña aquí, pero crece con el tamaño de la malla y se vuelve crítica con datasets chicos o mallas de cientos de combinaciones.
:::

:::note[CONCEPTO CLAVE]
La CV anidada responde una pregunta distinta de la que parece. No evalúa "el modelo con C=1, gamma=0.01", sino el *procedimiento completo* "buscar hiperparámetros con esta malla y esta CV interna". Por eso es la estimación correcta de lo que pasará cuando apliques ese mismo procedimiento a datos futuros, y por eso el modelo final que se despliega se obtiene ejecutando la búsqueda una última vez sobre todos los datos.
:::

## 5.4 · El catálogo de splitters: cada estructura de datos tiene el suyo

Las proporciones típicas — 60/20/20 con pocos datos, 80/10/10 o 98/1/1 con millones (1% de un millón ya son 10.000 ejemplos de test) — importan menos que respetar la estructura de los datos al partir:

| Splitter de sklearn | Cuándo es el correcto | Qué garantiza |
|---|---|---|
| `train_test_split(stratify=y)` | El caso general de clasificación | Misma proporción de clases a ambos lados |
| `KFold(shuffle=True)` | Regresión / datos i.i.d. | k estimaciones + su desviación |
| `StratifiedKFold` | Clasificación, sobre todo desbalanceada | Estratificación dentro de cada fold (5.1) |
| `GroupKFold` / `GroupShuffleSplit` | Varias filas por entidad (paciente, cliente, sesión) | Cada grupo vive completo en un solo lado (ejercicio 7) |
| `TimeSeriesSplit` | Series de tiempo | Entrena en el pasado, valida en el futuro; jamás baraja |
| `RepeatedStratifiedKFold` | Datasets chicos donde un k-fold queda ruidoso | Promedia varias corridas con semillas distintas |

Cada fila de esta tabla neutraliza una causa concreta de data leakage que Huyen documenta con casos de la industria (Huyen, cap. 5):

- **Split temporal, no aleatorio, cuando los datos están correlacionados con el tiempo.** A veces la correlación es obvia: los precios de acciones similares se mueven juntos, así que si partes al azar, los precios del día 7 caen en el train y "filtran" al modelo la condición del mercado de ese día que luego pretende predecir. A veces es sutil: si predices clics en recomendaciones musicales y un artista fallece, ese día todo el mundo escucha su música; mezclar muestras de ese día en el train le pasa al modelo la tendencia del día y le facilita "predecir" las muestras de test del mismo día. La receta de Huyen: con datos de cinco semanas, entrena con las cuatro primeras y reparte la quinta entre validación y test.
- **Group leakage: la unidad de independencia no siempre es la fila.** Un paciente con dos TAC de pulmón tomados con una semana de diferencia casi seguro comparte etiqueta entre ambos; si uno cae en train y otro en test, el modelo "reconoce al paciente" en lugar de generalizar. Lo mismo con fotos del mismo objeto tomadas con milisegundos de diferencia en detección de objetos. Evitarlo exige saber *cómo se generaron los datos* — de ahí `GroupKFold`.
- **Duplicados antes de partir.** Si hay duplicados o casi-duplicados y no los eliminas antes de dividir, la misma muestra aparece a ambos lados. No es un error de novatos: en 2019 se descubrió que el 3.3% y el 10% de las imágenes de test de CIFAR-10 y CIFAR-100 — datasets de referencia usados durante una década — tenían duplicados en el train. La duplicación nace al fusionar fuentes (un dataset que contiene a otro sin saberlo, como pasó en datasets de COVID) o del propio procesamiento (el oversampling duplica ejemplos). Regla: busca duplicados antes de partir *y también después*, por si acaso.

**Código adicional** — la inspección de duplicados es una operación pandas de dos líneas y debería ser parte del checklist previo a cualquier split (McKinney, cap. 7):

```python
# Setup: un mini-DataFrame de clientes para reproducir el checklist
df = pd.DataFrame({"id_cliente": [1, 1, 2, 2, 3],
                   "gasto":      [10, 10, 25, 30, 40]})
# Checklist anti-duplicados ANTES de dividir
print("filas duplicadas exactas:", df.duplicated().sum())          # 1
df = df.drop_duplicates()                       # conserva la primera aparición
# casi-duplicados: misma entidad con timestamps distintos → duplicado lógico
print("ids repetidos:", df.duplicated(subset=["id_cliente"]).sum())  # 1
```

McKinney también recuerda que `df.sample(n=...)` muestrea sin reemplazo y `np.random.permutation` baraja reproduciblemente con semilla — los ladrillos de bajo nivel con los que están construidos los splitters de sklearn.

**El split es un problema de muestreo.** Vale la pena situar los splitters en el mapa general de Huyen: dividir un dataset es *muestrear* de él, y el muestreo aparece en todo el ciclo de vida de un sistema de ML — al crear los datos de entrenamiento desde el mundo real, al hacer splits, al monitorear en producción. Hay dos familias: el **muestreo no probabilístico** (por conveniencia, bola de nieve, juicio experto, cuotas) produce muestras no representativas y cargadas de sesgos de selección — y aun así domina la práctica: los modelos de lenguaje se entrenan con lo fácil de recolectar (Wikipedia, Reddit), y los primeros datos de coches autónomos venían casi solo de zonas soleadas (Phoenix, Bay Area). Y el **muestreo probabilístico**: aleatorio simple (fácil, pero puede dejar fuera clases con frecuencia 0.01%), estratificado (garantiza presencia de cada grupo), ponderado (cada muestra recibe una probabilidad de selección, útil para sobre-representar datos recientes o corregir una distribución sesgada respecto al mundo real) y *reservoir sampling* para streams: mantener k elementos en un "reservorio" tal que, en todo momento, cada elemento visto del stream tiene probabilidad exactamente $k/n$ de estar dentro — clave cuando los datos llegan en flujo y no caben en memoria (Huyen, cap. 4).

:::caution[ERROR TÍPICO]
El splitter equivocado es una fuga estructural que ninguna métrica delata: todo se ve perfecto hasta producción. Pregunta guía antes de partir (la del ejercicio 7): ¿cuál es la unidad que debe ser independiente entre entrenamiento y prueba? Fila, persona, hospital, día… la respuesta elige el splitter por ti.
:::

:::note[PRACTÍCALO]
Ejercicio. Tus datos vienen ordenados por fecha de registro y la clase cambió con el tiempo. ¿Por qué `KFold(5)` sin shuffle es peligroso aquí, y cuándo NO deberías barajar?

<details>
<summary>Ver solución</summary>

Solución: Sin barajar, cada fold concentra una época distinta: entrenas con un mundo y validas con otro → estimación sesgada; `shuffle=True` (con semilla) lo reparte. La excepción es cuando el objetivo ES predecir el futuro: ahí se usa `TimeSeriesSplit` y barajar sería fuga temporal (3.8).

</details>
:::

:::tip[NIVEL EXPERTO]
El criterio para decidir entre barajar y no barajar es exactamente el supuesto i.i.d.: barajar solo es válido si las observaciones son intercambiables. Huyen señala que "dividir aleatoriamente" es como se enseña en la universidad y como se reporta en muchos papers — y es a la vez una de las causas más comunes de leakage en producción, porque la mayoría de los datos de negocio tienen correlación temporal aunque la tarea no sea formalmente una serie de tiempo.
:::

## 5.5 · Elegir el modelo más simple: la regla del 'un error estándar'

Cuando la validación cruzada te da el mejor hiperparámetro, ESL recomienda no quedarte automáticamente con el del error mínimo. La regla del un error estándar dice: calcula la desviación estándar del error entre folds, y de todos los modelos cuyo error esté dentro de un error estándar del mínimo, elige el más simple. La idea es que esos modelos son estadísticamente indistinguibles del mejor, y entre empatados gana el más parsimonioso — menos varianza, mejor generalización (es el principio de parsimonia visto en la sección 4, ahora como criterio cuantitativo).

Formalmente: si $m^{*}$ es el modelo con error medio mínimo $\bar e_{m^{*}}$ y $\widehat{SE}(m^{*})$ es su error estándar entre folds, la regla elige

$$m_{\text{1-EE}} = \arg\min_{m \,\in\, \mathcal{S}} \; \text{complejidad}(m) \quad \text{con} \quad \mathcal{S} = \{\, m : \bar e_m \le \bar e_{m^{*}} + \widehat{SE}(m^{*}) \,\},$$

es decir, el modelo más simple del conjunto de modelos cuyo error no se distingue del mínimo dentro del ruido de estimación. En el caso de Ridge, "más simple" = mayor $\alpha$ (más regularización, coeficientes más encogidos).

```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import Ridge
from sklearn.datasets import load_diabetes
# Setup: el dataset diabetes estandarizado (lo retomaremos en la sección 7)
Xd, yd = load_diabetes(return_X_y=True)
Xd = StandardScaler().fit_transform(Xd)
# Elegir alpha de Ridge: mínimo vs regla 1-SE
alphas = np.logspace(-2, 3, 20)
medias, desv = [], []
for a in alphas:
    sc = cross_val_score(Ridge(alpha=a), Xd, yd, cv=10,
                         scoring="neg_mean_squared_error")
    medias.append(-sc.mean()); desv.append(sc.std())
medias, desv = np.array(medias), np.array(desv)
i_min = int(np.argmin(medias))
umbral_1se = medias[i_min] + desv[i_min]          # mínimo + 1 error estándar
# el alpha MÁS regularizado (más simple) cuyo error sigue bajo el umbral
candidatos = np.where(medias <= umbral_1se)[0]
i_1se = candidatos[np.argmax(alphas[candidatos])]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.errorbar(alphas, medias, yerr=desv, fmt="o-", color=AZUL, ms=3,
            capsize=2, lw=1.2, alpha=.8)
ax.axhline(umbral_1se, ls="--", color=GRIS, lw=1.2, label="mínimo + 1 EE")
ax.scatter([alphas[i_min]], [medias[i_min]], color=ROJO, s=70, zorder=3,
           label=f"mínimo (α={alphas[i_min]:.2f})")
ax.scatter([alphas[i_1se]], [medias[i_1se]], color=VERDE, s=70, zorder=3,
           label=f"regla 1-EE (α={alphas[i_1se]:.1f}, más simple)")
ax.set(xscale="log", xlabel="alpha (regularización)", ylabel="MSE (CV 10-fold)",
       title="Mínimo vs regla del un error estándar")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
print(f"el mínimo elige α={alphas[i_min]:.2f}; la regla 1-EE elige α={alphas[i_1se]:.1f}")
print("→ más regularización, modelo más simple, mismo desempeño dentro del ruido")
```

**Salida**

```text
el mínimo elige α=14.38; la regla 1-EE elige α=545.6
→ más regularización, modelo más simple, mismo desempeño dentro del ruido
```

![Mínimo vs regla del un error estándar en Ridge](../../../assets/figuras/fig_p030.png)
*Figura 5.4 — MSE de validación cruzada (10-fold, con barras de ±1 desviación) en función de `alpha` de Ridge en escala logarítmica. La curva es plana en ≈3000 hasta α≈100 y luego sube; el punto rojo marca el mínimo (α=14.38) y el verde la elección de la regla 1-EE (α=545.6), el alpha más regularizado cuyo error sigue bajo la línea discontinua "mínimo + 1 EE".*

Un matiz técnico que conviene conocer para el examen y para leer implementaciones ajenas: ESL define el umbral con el *error estándar de la media* entre folds, $\widehat{SE} = s_{\text{CV}}/\sqrt{k}$ (así lo implementa, por ejemplo, `glmnet` en R), mientras que el código del curso usa directamente la desviación entre folds $s_{\text{CV}}$, que produce un umbral más ancho y por tanto una elección aún más conservadora (más regularizada). Ninguna de las dos versiones es "exacta" en sentido estricto — los k errores de fold no son independientes, porque sus conjuntos de entrenamiento se solapan, así que $s_{\text{CV}}/\sqrt{k}$ subestima la incertidumbre real —, y por eso la regla debe entenderse como una heurística de robustez bien fundada, no como un test de hipótesis formal.

:::tip[NIVEL EXPERTO]
Por qué importa: el mínimo de la curva de validación es en sí mismo una cantidad ruidosa (lo elegiste mirando estimaciones con su propia varianza, sección 5.3). Quedarte clavado en ese mínimo es una forma sutil de sobreajustar a la validación. La regla del un error estándar es una red de seguridad barata contra eso, y empuja sistemáticamente hacia modelos más robustos — exactamente el tipo de criterio que distingue a alguien que entiende la estadística detrás de la validación, no solo el `.best_params_` de sklearn.
:::

## 5.6 · La receta anti-leakage

Todo lo que este capítulo lleva diciendo sobre fugas se condensa aquí, en la subsección que el resto del manual citará una y otra vez. Hay *data leakage* cuando alguna forma de la etiqueta —o del futuro, o del test— se filtra a las features usadas para predecir, y esa misma información no estará disponible en inferencia; es peligroso precisamente porque casi nunca es obvio, y hace que modelos extensamente evaluados fallen de forma espectacular al desplegarse (Huyen, cap. 5). La regla que lo previene cabe en una línea:

:::note[CONCEPTO CLAVE]
**La receta anti-leakage: divide primero, ajusta las transformaciones solo con las estadísticas del train, y reutilízalas para transformar test y producción.** Algunos practicantes recomiendan dividir incluso antes de cualquier análisis exploratorio, para no ganar información del test ni con los ojos.
:::

**La taxonomía de causas.** El escalado-antes-del-split es solo una especie de un género amplio. Las seis causas comunes:

| Causa | Mecanismo | Prevención |
|---|---|---|
| **Escalar antes de separar** | Media y varianza del test entran al train | Dividir primero; estadísticas solo del train |
| **Imputar con estadísticas globales** | La media/mediana usada para rellenar nulos incluye al test | Imputar con estadísticas del train |
| **Split aleatorio de datos temporales** | El "futuro" cae en train: el modelo conoce las condiciones del día que debe predecir | Partir **por tiempo** (5.4) |
| **Duplicados train/test** | La misma muestra (o casi) cae en ambos lados — el caso CIFAR de 5.4 | Deduplicar antes *y después* de dividir; sobremuestrear después del split |
| **Group leakage** | Muestras fuertemente correlacionadas (dos escáneres del mismo paciente) en lados distintos | Partir por grupo: `GroupKFold` (5.4) |
| **Fuga en la generación del dato** | La etiqueta se cuela por *cómo* se recolectó el dato | Conocer el origen de los datos; involucrar expertos del dominio |

**La categoría más insidiosa: la fuga en la generación del dato.** Los ejemplos de la industria que documenta Huyen merecen estudiarse porque ninguna métrica offline los habría detectado:

- **Modelos de COVID que no sirvieron**: cientos de modelos para detectar riesgo de COVID en imágenes médicas; ninguno resultó usable en producción. Uno aprendió a predecir riesgo grave a partir de la *postura del paciente*, porque los pacientes escaneados acostados estaban más graves. Otros aprendieron la *tipografía* con la que cada hospital etiquetaba sus escáneres: la fuente de los hospitales con más casos graves se volvió "predictor" de COVID.
- **La máquina delata el diagnóstico**: un modelo de cáncer de pulmón entrenado con datos del hospital A funcionaba muy bien en test… del hospital A. Resulta que cuando los médicos de A sospechaban cáncer, enviaban al paciente a una máquina de TAC más avanzada, con imágenes ligeramente distintas: el modelo aprendió a leer *qué máquina se usó* — la sospecha del médico filtrada en los píxeles. En el hospital B, que asigna máquinas al azar, el modelo no tenía de dónde copiar.
- **Kaggle, Ion Switching (2020)**: el test se sintetizó a partir del train, y algunos equipos lograron hacer ingeniería inversa de las etiquetas del test; los dos equipos ganadores explotaron la fuga.

**La fuga que engaña a expertos: seleccionar variables antes de validar.** Hay una fuga de datos tan sutil que aparece en artículos publicados, y ESL la usa como advertencia central. La tentación es razonable: 'tengo miles de variables, primero me quedo con las más correlacionadas con el target y luego hago validación cruzada sobre esas pocas'. El problema es que la selección miró todo el dataset —incluidos los pliegues que después usarás como test—, así que esos pliegues ya no son ciegos: la elección de variables filtró información sobre ellos. El resultado es una estimación absurdamente optimista. La demostración más contundente es con datos donde no existe ninguna relación real:

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(SEMILLA)
# 200 muestras, 2000 variables de PURO RUIDO, target lanzado a moneda:
# no hay absolutamente ninguna señal real de x hacia y.
Xn = rng.standard_normal((200, 2000))
yn = rng.integers(0, 2, 200)
# MAL: elegir las 20 variables mas correlacionadas usando TODO el dataset...
X_sel = SelectKBest(f_classif, k=20).fit_transform(Xn, yn)
acc_mal = cross_val_score(LogisticRegression(max_iter=1000), X_sel, yn, cv=5).mean()
# BIEN: meter la seleccion DENTRO de la validacion cruzada, via pipeline
pipe = make_pipeline(SelectKBest(f_classif, k=20),
                     LogisticRegression(max_iter=1000))
acc_bien = cross_val_score(pipe, Xn, yn, cv=5).mean()
print("Datos 100% aleatorios (la verdad es 50% de acierto, puro azar):")
print(f"  CV MAL  (seleccion FUERA del bucle): {acc_mal:.1%}   <- falsamente alto")
print(f"  CV BIEN (seleccion DENTRO del bucle): {acc_bien:.1%}   <- ~50%, como debe ser")
```

**Salida**

```text
Datos 100% aleatorios (la verdad es 50% de acierto, puro azar):
  CV MAL  (seleccion FUERA del bucle): 83.0%   <- falsamente alto
  CV BIEN (seleccion DENTRO del bucle): 56.5%   <- ~50%, como debe ser
```

Albon llega a la misma regla desde la práctica de sklearn: en validación cruzada estamos *fingiendo* que el fold reservado no se ha visto nunca, así que no puede participar en el ajuste de ningún paso de preprocesamiento — "esta regla aplica a cualquier paso de preprocesamiento, como la selección de features" —, y la forma de no romperla nunca es que el preprocesamiento sea parte del estimador que la CV recibe, es decir, un `Pipeline` (Albon, caps. 11 y 12).

**Cómo detectarla antes de que te detecte.** Huyen propone vigilancia activa durante todo el ciclo de vida: (1) mide el poder predictivo de cada feature respecto al target — si una feature tiene correlación sospechosamente alta, investiga *cómo se genera* (y ojo: dos features inocentes por separado pueden filtrar juntas, como fecha de inicio + fecha de fin respecto a la duración del empleo); (2) haz estudios de ablación — si quitar una feature derrumba el desempeño, entiende por qué era tan importante; (3) desconfía de cada feature nueva que mejora mucho el modelo: o es muy buena, o contiene la etiqueta filtrada; (4) no mires el test salvo para el reporte final — usarlo para idear features o ajustar hiperparámetros es filtrar el futuro al entrenamiento. Y como mitigación de fondo: cuantas más features tienes, más oportunidades de fuga, así que las features inútiles no son neutras, son riesgo y deuda técnica.

**Qué resuelve el `Pipeline` — y qué no.** El `Pipeline` solo previene las fugas *de preprocesamiento*: escalado, imputación, selección de features, reajustados automáticamente dentro del train de cada fold. No te protege de partir datos temporales al azar, de los duplicados, del group leakage ni de la fuga del proceso de generación: esas se resuelven con el *diseño del split* (5.4) y con conocimiento del dominio, antes de que sklearn entre en escena.

:::caution[ERROR TÍPICO]
La versión 'mal' puede dar 65–75% de acierto sobre datos sin ninguna señal: un resultado que parece bueno y es completamente ficticio. La lección de ESL es general y va más allá de la selección de variables: cualquier decisión guiada por los datos — escalado (guardar μ y σ), codificación de categóricas por el target, imputación de faltantes, elección de umbral — debe ajustarse dentro de cada pliegue de entrenamiento, nunca sobre el dataset completo. Si la haces antes, los pliegues de test 'espían' la respuesta.
:::

## Aplicaciones reales

*(Los casos son de Huyen, caps. 4-5, y Albon, cap. 11.)*

- **Diagnóstico médico por imagen**: el caso de los hospitales A y B (máquinas de TAC distintas según la sospecha clínica) y los modelos de COVID que aprendieron posturas y tipografías muestran que en salud el leakage del proceso de generación de datos es el riesgo dominante; mitigarlo exige rastrear las fuentes, normalizar entre máquinas/hospitales y sentar a expertos de dominio en el diseño del experimento. Y la unidad de independencia es el *paciente*, no la imagen: `GroupKFold` por identificador de paciente es obligatorio.
- **Detección de fraude y churn**: desbalance extremo (≈0.07% de fraude en transacciones con tarjeta) y correlación temporal a la vez. El diseño correcto combina split temporal (entrenar en meses pasados, validar en el mes siguiente), métricas para desbalance (precision-recall, F1) y pesos de clase o remuestreo solo dentro del train.
- **Benchmarks académicos**: los duplicados de CIFAR-10/100 (5.4) inflaron durante una década los resultados publicados de visión por computador — recordatorio de que ni los datasets canónicos están libres de fugas.
- **Sistemas de recomendación**: la anécdota del artista fallecido — la tendencia del día contamina folds aleatorios — explica por qué los equipos de recomendación evalúan con cortes temporales estrictos.
- **Decisiones de presupuesto de datos**: la curva de aprendizaje (ver §4) es la herramienta estándar para justificar (o frenar) inversiones en etiquetado: si el modelo está en régimen de sesgo alto, comprar más datos es tirar el dinero.

## Errores comunes y malinterpretaciones

*(Síntesis de Huyen, caps. 4-5, y Albon, caps. 11-12.)*

- **Tocar el test más de una vez.** Cada decisión tomada mirando el test (features nuevas, umbrales, hiperparámetros) lo degrada como estimador honesto.
- **Escalar/imputar/seleccionar antes de dividir.** La fuga clásica de preprocesamiento; se previene estructuralmente con `Pipeline` (5.6).
- **Reportar `best_score_` como desempeño esperado.** Es el máximo de muchas evaluaciones correlacionadas: optimista por construcción. Para números con consecuencias, CV anidada.
- **Usar accuracy con clases desbalanceadas.** Queda dominada por la clase mayoritaria; un modelo que siempre predice "normal" parece excelente.
- **Remuestrear antes de dividir o evaluar sobre datos remuestreados.** Duplica ejemplos a ambos lados del split y mide sobre una distribución que no existe.
- **Barajar series de tiempo** (o no barajar datos i.i.d. ordenados por alguna variable). El criterio es el supuesto de independencia: la pregunta "¿qué unidad debe ser independiente entre train y test?" elige el splitter.
- **Confundir la regla 1-EE con "elegir un modelo peor".** Los modelos dentro de un error estándar del mínimo son estadísticamente indistinguibles; se elige el más simple precisamente porque el mínimo es ruidoso.
- **Creer que el leakage es un error de principiantes.** Le ha ocurrido a investigadores experimentados, a datasets de referencia y a ganadores de Kaggle; lo que protege no es la experiencia sino el procedimiento (5.6).

## Conexiones con otros temas

- **Clase 2 (normalización)**: la advertencia de ajustar el escalado solo con train es el mismo principio anti-fuga, ahora generalizado a todo preprocesamiento dentro de cada fold.
- **Sección 4 (parsimonia, sesgo-varianza)**: la regla del un error estándar convierte el principio cualitativo de parsimonia en un criterio cuantitativo; las curvas de aprendizaje y validación son el diagnóstico operativo del trade-off sesgo-varianza.
- **Sección 1.6 / 18.2 (Pipelines)**: el `Pipeline` deja de ser una comodidad de código y se revela como la garantía estructural contra el leakage en CV y en búsqueda de hiperparámetros.
- **Sección 3.8 (series de tiempo)**: `TimeSeriesSplit` y la prohibición de barajar cuando el objetivo es predecir el futuro.
- **Métricas de clasificación (sección 6)**: la elección de `scoring` en CV (F1, precision-recall con desbalance) es inseparable del diseño experimental.
- **Producción / MLOps**: el diseño experimental offline anticipa la condición de producción — la información usada para predecir debe estar disponible en inferencia; lo que el split protege es exactamente eso.

## Ideas clave para recordar

1. Tres conjuntos, tres roles: train ajusta $\theta$, validación compara configuraciones, test se mira **una sola vez**.
2. k-fold reemplaza una estimación frágil por k estimaciones promediadas: reporta siempre **media ± desviación**.
3. En clasificación, **estratifica**; con desbalance severo, además elige la métrica correcta (F1, precision-recall) y considera pesos de clase antes que remuestreo.
4. Todo lo que *aprende de los datos* (escalado, imputación, PCA, selección de variables) se ajusta **dentro de cada fold**: `Pipeline` o fuga.
5. La pregunta que elige el splitter: **¿qué unidad debe ser independiente entre train y test?** (fila → KFold; persona → GroupKFold; futuro → TimeSeriesSplit).
6. Duplicados, grupos partidos y splits aleatorios de datos temporales son fugas *estructurales*: ninguna métrica offline las delata; solo el diseño las previene.
7. `GridSearchCV` elige; la **CV anidada** evalúa el procedimiento completo y es el número honesto para reportar.
8. La **regla del un error estándar**: entre modelos estadísticamente empatados con el mínimo, gana el más simple.
9. Definición operativa de leakage: información correlacionada con la etiqueta que el modelo ve en entrenamiento pero **no estará disponible en inferencia** (5.6).
10. Desconfía de resultados demasiado buenos: una feature nueva que dispara la métrica, o una CV espectacular tras seleccionar variables, son síntomas de fuga, no de genialidad.

## Preguntas de estudio

1. **¿Por qué el test solo puede usarse una vez, y qué pasa exactamente si lo usas para elegir hiperparámetros?** — *Cada decisión tomada mirando el test filtra información de ese conjunto hacia el modelo: el test se convierte en un segundo conjunto de validación y su estimación del error de generalización deja de ser insesgada (queda inflada hacia el optimismo).*

2. **Enumera las dos debilidades del hold-out simple que la validación cruzada k-fold corrige.** — *(1) La estimación depende de qué observaciones cayeron en el test (alta varianza con pocos datos); (2) ni se entrena ni se evalúa con todos los datos disponibles. k-fold usa cada observación una vez para validar y k−1 veces para entrenar, y promedia k estimaciones (Albon, cap. 11).*

3. **¿Qué garantiza `StratifiedKFold` que `KFold` no garantiza, y en qué escenario concreto falla `KFold` catastróficamente?** — *Que cada fold conserve la proporción de clases del dataset completo. Con clases desbalanceadas y datos ordenados por clase, `KFold` sin shuffle produce folds de validación sin ningún ejemplo de la clase minoritaria, dejando métricas como recall/F1 sin sentido.*

4. **¿Por qué `best_score_` de GridSearchCV es optimista y cómo lo corrige la CV anidada?** — *Porque es el máximo entre muchas combinaciones evaluadas sobre los mismos folds: seleccionar el máximo de cantidades ruidosas sesga hacia arriba. En la CV anidada el lazo interno elige hiperparámetros y el lazo externo —cuyos folds jamás participan en la elección— mide el desempeño del procedimiento completo.*

5. **Tienes 5 imágenes médicas por paciente. ¿Qué splitter usas y qué fuga evitas?** — *`GroupKFold` con el paciente como grupo: evita el group leakage, donde imágenes del mismo paciente (etiquetas fuertemente correlacionadas) caen a ambos lados del split y el modelo "reconoce al paciente" en vez de generalizar (Huyen, cap. 5).*

6. **¿Cuándo es obligatorio el split temporal en lugar del aleatorio, incluso si tu tarea no es formalmente una serie de tiempo?** — *Cuando el momento de generación del dato afecta la distribución de la etiqueta (datos time-correlated): precios, clics, demanda, tendencias. El split aleatorio filtra condiciones del futuro al train; se entrena con el pasado y se valida/testea con el futuro.*

7. **Explica la regla del un error estándar y su justificación estadística.** — *De todos los modelos cuyo error CV está a menos de un error estándar del mínimo, se elige el más simple (más regularizado). Justificación: el mínimo de la curva de validación es una cantidad ruidosa; los modelos dentro de ese margen son estadísticamente indistinguibles, y entre empatados el más parsimonioso tiene menos varianza y generaliza mejor.*

8. **¿Por qué seleccionar variables sobre todo el dataset antes de la CV infla las métricas incluso con datos de puro ruido?** — *Porque con miles de variables aleatorias, algunas correlacionan con el target por azar en ESTE dataset concreto; al elegirlas mirando todos los datos —incluidos los futuros folds de validación— esos folds ya no son ciegos y el modelo "acierta" patrones de ruido preseleccionados. Dentro de un Pipeline, la selección se reajusta con solo el train de cada fold y el efecto desaparece.*

9. **Da tres señales de alarma para detectar data leakage según Huyen.** — *(1) Una feature con correlación sospechosamente alta con el target (investigar cómo se genera); (2) una feature nueva que mejora drásticamente el modelo; (3) deterioro desproporcionado al quitar una feature en un estudio de ablación. Y la meta-regla: cualquier uso del test distinto del reporte final es riesgo de fuga (5.6).*

10. **¿Qué métodos existen para manejar el desbalance de clases y cuál interfiere menos con el diseño experimental?** — *Tres frentes: métricas adecuadas (F1, precision-recall), métodos a nivel de datos (over/undersampling, SMOTE, Tomek links) y métodos a nivel de algoritmo (pesos de clase, cost-sensitive learning, focal loss). Los pesos de clase interfieren menos: no alteran los datos, así que no crean duplicados ni exigen cuidados extra al remuestrear dentro de los folds.*
