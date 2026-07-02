---
title: "6 · Métricas: cómo saber si el modelo sirve (Clase 3)"
kicker: "Parte B · Conceptos transversales"
chapterMeta: "Clase 3 del curso · 5 figuras · 1 ejercicio"
---


Entrenar un modelo es fácil; saber si *sirve* es lo difícil. Esta sección construye la caja de herramientas de evaluación: primero las métricas de regresión (MSE, RMSE, MAE, R²), después todo el arsenal de clasificación que nace de la matriz de confusión (accuracy, precision, recall, F1 y sus variantes), las curvas ROC y Precision–Recall, la elección del umbral de decisión, la calibración de probabilidades y, como cierre conceptual, el error de Bayes: el techo teórico que ningún modelo puede superar. Una advertencia transversal que conviene tener presente desde el principio: una métrica, por sí sola, significa muy poco — solo cobra sentido comparada contra un *baseline* y desglosada por clases o subgrupos (Huyen, cap. 6).

## 6.1 · Métricas de regresión

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
y_real = np.array([10., 12., 15., 20., 30.])
y_pred = np.array([11., 11., 16., 18., 33.])
mse = mean_squared_error(y_real, y_pred)
print(f"MSE = {mse:.2f} | RMSE = {np.sqrt(mse):.2f} (unidades de y)")
print(f"MAE = {mean_absolute_error(y_real, y_pred):.2f} (robusto a outliers)")
print(f"R²  = {r2_score(y_real, y_pred):.3f} (fracción de varianza explicada; 1 = perfecto)")
```

**Salida**

```text
MSE = 3.20 | RMSE = 1.79 (unidades de y)
MAE = 1.60 (robusto a outliers)
R²  = 0.937 (fracción de varianza explicada; 1 = perfecto)
```

Formalicemos lo que acabamos de calcular. Para $n$ observaciones, con $y_i$ el valor real, $\hat{y}_i$ la predicción y $\bar{y}$ la media del target (en las fórmulas de métricas escribimos $y_i$ en lugar del $y^{[i]}$ de la sección 4, por legibilidad y como es convención en la literatura):

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 \qquad \text{RMSE} = \sqrt{\text{MSE}} \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^{n}\lvert y_i - \hat{y}_i\rvert$$

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

El numerador de $R^2$ es el error de *tu* modelo; el denominador es el error del modelo trivial que predice siempre la media. Por eso $R^2$ se lee como "fracción de la varianza del target que el modelo explica": cuanto más cerca de 1, más varianza explicada (Albon, cap. 11).

Un ejemplo numérico de Albon deja clarísima la diferencia entre MSE y MAE. Imagina dos modelos con dos observaciones cada uno:

| Modelo | Errores | Error total absoluto | MSE (suma de cuadrados) |
|---|---|---|---|
| A | 0 y 10 | 10 | $0^2 + 10^2 = 100$ |
| B | 5 y 5 | 10 | $5^2 + 5^2 = 50$ |

Ambos acumulan el mismo error absoluto total, pero el MSE considera al modelo A el doble de malo: elevar al cuadrado penaliza pocos errores grandes más que muchos errores pequeños del mismo total. En la práctica esta propiedad rara vez es un problema — e incluso puede ser deseable si los errores grandes son los que duelen en tu negocio —, pero debes elegirla conscientemente, no por defecto.

Dos detalles prácticos de scikit-learn que ahorran confusión:

1. En `cross_val_score` el parámetro `scoring` asume que *más alto = mejor*. Como el MSE funciona al revés, scikit-learn expone `neg_mean_squared_error` (el MSE en negativo): no es un bug, es la convención.
2. El método `.score()` de los regresores devuelve $R^2$ por defecto, no MSE.

Antes de celebrar cualquier $R^2$, compáralo contra un modelo de juguete — el mismo hábito que practicamos en 4.2 con `DummyClassifier`. Su gemelo de regresión, `DummyRegressor`, construye ese baseline en dos líneas: con `strategy='mean'` predice siempre la media del train (por construcción, $R^2 \approx 0$ en datos parecidos), y con `strategy='constant'` puedes codificar la regla de negocio vigente (como la del gasto del cliente nuevo que vimos en 4.2) y cuantificar exactamente cuánto aporta tu ML sobre esa regla:

```python
# Código adicional: baseline de regresión con DummyRegressor (Albon, cap. 11)
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor

X_train, X_test, y_train, y_test = train_test_split(
    *load_diabetes(return_X_y=True), random_state=SEMILLA)
dummy = DummyRegressor(strategy="mean")      # predice siempre la media del train
dummy.fit(X_train, y_train)                  # "entrenar" = memorizar la media
print(dummy.score(X_test, y_test))           # R² ≈ 0 (o ligeramente negativo)
```

:::note[CONCEPTO CLAVE]
El MSE castiga cuadráticamente: un error de 10 pesa como cien errores de 1, así que un par de outliers dominan la métrica. El MAE trata todos los errores linealmente. RMSE devuelve el error a las unidades originales de y, por eso es el que se reporta. R² compara contra el modelo trivial 'predecir siempre la media': R²=0 es no aportar nada y puede ser negativo si lo haces peor que la media.
:::

Que R² pueda ser negativo sorprende a muchos: en test no hay ninguna garantía algebraica de que el numerador sea menor que el denominador — un modelo sobreajustado o un baseline mal elegido lo logran con facilidad (Albon reporta exactamente eso con su `DummyRegressor`: $R^2 = -0.001$).

:::caution[ERROR TÍPICO]
Comparar RMSE o MSE entre datasets con escalas distintas ("mi RMSE es 5 y el tuyo 500, mi modelo es mejor"). Estas métricas están en las unidades de $y$: un RMSE de 500 € prediciendo precios de pisos puede ser excelente y un RMSE de 5 °C prediciendo temperatura, desastroso. Para comparar entre problemas usa métricas adimensionales como $R^2$, o normaliza el error por la escala del target.
:::

## 6.2 · Clasificación: la matriz de confusión y sus derivadas

Con clases desbalanceadas el accuracy engaña: si el 99% de las transacciones son legítimas, un modelo que dice siempre 'legítima' acierta 99% y no detecta ni un fraude. De la matriz de confusión salen las métricas que sí distinguen los dos tipos de error:

| Métrica | Fórmula | Pregunta que responde |
|---|---|---|
| Accuracy | (TP+TN) / total | ¿Qué fracción total acerté? (engañosa con desbalance) |
| Precision | TP / (TP+FP) | De lo que marqué positivo, ¿cuánto lo era? (costo de falsas alarmas) |
| Recall (sensibilidad) | TP / (TP+FN) | De los positivos reales, ¿cuántos detecté? (costo de dejar escapar) |
| F1 | 2·P·R / (P+R) | Media armónica: solo es alta si precision Y recall lo son |

Las cuatro celdas de la matriz tienen nombres con solera estadística que conviene dominar porque aparecen en papers, entrevistas y documentación (Albon, cap. 11; Huyen, cap. 4):

| | Predicho positivo | Predicho negativo |
|---|---|---|
| **Real positivo** | TP — *hit* | FN — error de **tipo II** (*miss*: dejar escapar) |
| **Real negativo** | FP — error de **tipo I** (*false alarm*: falsa alarma) | TN — *correct rejection* |

Una intuición útil de Albon: un modelo con alta **precision** es *pesimista* — solo se atreve a marcar positivo cuando está muy seguro —, mientras que uno con alto **recall** es *optimista* — tiene el listón bajo para gritar "¡positivo!". Casi siempre queremos un equilibrio entre ambos, y ese papel lo cumple el F1: al ser media *armónica* (la media adecuada para razones y tasas), se hunde hacia el peor de los dos valores en lugar de promediarlos amablemente como haría la media aritmética.

```python
from sklearn.datasets import make_classification
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score, f1_score)
Xi, yi = make_classification(n_samples=1500, weights=[0.92], flip_y=0.04,
                             class_sep=0.9, random_state=SEMILLA)
Xtr_i, Xte_i, ytr_i, yte_i = train_test_split(Xi, yi, test_size=.35,
                                              stratify=yi, random_state=SEMILLA)
clf = Pipeline([("e", StandardScaler()),
                ("m", LogisticRegression(max_iter=1000))]).fit(Xtr_i, ytr_i)
y_probs = clf.predict_proba(Xte_i)[:, 1]
print("proporción de positivos:", yte_i.mean().round(3))
print("matriz de confusión (umbral 0.5):\n", confusion_matrix(yte_i, y_probs >= .5))
print(classification_report(yte_i, y_probs >= .5, digits=3))
```

**Salida**

```text
proporción de positivos: 0.093
matriz de confusión (umbral 0.5):
 [[464  12]
 [ 42   7]]
              precision    recall  f1-score   support

           0      0.917     0.975     0.945       476
           1      0.368     0.143     0.206        49
    accuracy                          0.897       525
   macro avg      0.643     0.559     0.575       525
weighted avg      0.866     0.897     0.876       525
```

Fíjate en dos detalles del código que no son casuales. Primero, el `StandardScaler` vive *dentro* del `Pipeline` — regla: divide primero, ajusta solo con train (ver §5). Segundo, `stratify=yi` garantiza que train y test conserven la misma proporción de positivos, imprescindible con clases raras.

Aprende a leer el `classification_report` fila a fila, porque es el resumen que usarás a diario:

- La clase 1 (la rara, `support` 49) tiene recall 0.143: el modelo solo detecta 7 de los 49 positivos reales (los 42 restantes son los FN de la matriz). Su precision 0.368 dice que de las 19 alarmas que dio (12 + 7), solo 7 eran verdaderas.
- El accuracy global 0.897 parece decente… hasta que lo comparas con el baseline trivial.

Y aquí entra la lección más importante de toda la sección. **Un baseline obligatorio antes de presumir cualquier métrica.** Huyen (cap. 6) propone cinco baselines que deberías calcular en casi cualquier proyecto:

1. **Baseline aleatorio**: predecir al azar, siguiendo la distribución uniforme o la distribución de etiquetas de la tarea. Es el que desenmascara métricas eufóricas — el famoso F1 = 0.90 que resultó idéntico al del azar (el caso completo, en §19.2).
2. **Heurística simple**: sin ML. ¿Cuánto tiempo pasa el usuario en el *feed* si simplemente ordenas por fecha?
3. **Regla cero (*zero rule*)**: caso particular de la anterior — predecir siempre la clase más frecuente. Si recomendar "la app que más usas" acierta el 70% de las veces, tu modelo tiene que superar eso con claridad para justificar su complejidad.
4. **Baseline humano**: ¿cómo se compara con un experto? Crucial cuando el ML automatiza trabajo humano (conducción, diagnóstico).
5. **Soluciones existentes**: la maraña de `if/else` o el proveedor externo que ya está en producción. Un modelo algo peor pero mucho más barato puede seguir siendo útil — Huyen distingue entre un sistema *bueno* y un sistema *útil*, que no son lo mismo.

En scikit-learn los dos primeros se materializan con el `DummyClassifier` que ya conocimos en 4.2, ahora aplicado a un problema desbalanceado:

```python
# Código adicional: baselines con DummyClassifier (Albon, cap. 11; Huyen, cap. 6)
from sklearn.dummy import DummyClassifier

for estrategia in ["most_frequent", "stratified", "uniform"]:
    dummy = DummyClassifier(strategy=estrategia, random_state=SEMILLA).fit(Xtr_i, ytr_i)
    print(f"{estrategia:13s} acc={dummy.score(Xte_i, yte_i):.3f} "
          f"F1={f1_score(yte_i, dummy.predict(Xte_i)):.3f}")
```

Con `most_frequent` (la regla cero) el accuracy es 476/525 ≈ **0.907** y el F1 de la clase positiva es 0. Es decir: nuestro modelo logístico, con su accuracy de 0.897, **acierta menos que no hacer nada**. Solo se justifica si su (modesta) capacidad de detectar positivos vale más que esos puntos de accuracy — lo que nos lleva directos a las curvas y al umbral. Con `stratified` la teoría predice precision ≈ recall ≈ prevalencia (F1 teórico ≈ 0.09; en esta partición concreta sale 0.154, por el ruido de muestreo con solo 49 positivos en test), y con `uniform`, recall ≈ 0.5 pero precision ≈ prevalencia (F1 teórico ≈ 0.16; observado 0.138): son los análogos de la tabla de baselines aleatorios de Huyen para nuestra prevalencia del 9.3%.

:::tip[NIVEL EXPERTO]
Precision, recall y F1 son métricas **asimétricas**: su valor depende de qué clase declares positiva. Huyen muestra dos modelos de detección de cáncer con el mismo accuracy de 0.9; tomando CANCER como clase positiva, uno tiene F1 = 0.17 y el otro F1 = 0.64 — pero si tomas NORMAL como positiva, el primero luce un F1 de 0.95. Cuando reportes F1, di siempre cuál es la clase positiva; cuando leas un F1 ajeno, pregúntalo. El accuracy, en cambio, es simétrico — y justo por eso no distingue en qué clase fallas.
:::

## 6.3 · Curva ROC vs curva Precision–Recall

```python
fpr, tpr, _ = roc_curve(yte_i, y_probs)
prec, rec, pr_thresholds = precision_recall_curve(yte_i, y_probs)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
axes[0].plot(fpr, tpr, color=AZUL, lw=2,
             label=f"AUC = {roc_auc_score(yte_i, y_probs):.3f}")
axes[0].plot([0, 1], [0, 1], ls="--", color=GRIS, label="azar")
axes[0].set(xlabel="tasa de falsos positivos", ylabel="tasa de verdaderos positivos",
            title="Curva ROC"); axes[0].legend(fontsize=8)
axes[1].plot(rec, prec, color=MORADO, lw=2,
             label=f"AP = {average_precision_score(yte_i, y_probs):.3f}")
axes[1].axhline(yte_i.mean(), ls="--", color=GRIS, label="azar = prevalencia")
axes[1].set(xlabel="recall", ylabel="precision", title="Curva Precision–Recall")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
```

![Curvas ROC y Precision-Recall del clasificador](../../../assets/figuras/fig_p033.png)

*Figura 6.1 — A la izquierda, la curva ROC (AUC = 0.794) se despega claramente de la diagonal del azar; a la derecha, la curva Precision–Recall (AP = 0.285) cuenta otra historia: la precision apenas supera 0.4 y la línea base es la prevalencia (~0.09), evidenciando que con desbalance la ROC puede verse "bonita" mientras la P-R revela las limitaciones del modelo en la clase rara.*

La curva ROC (*Receiver Operating Characteristic*) nace de una idea simple: el clasificador no produce clases, produce probabilidades, y cada **umbral** posible define un clasificador distinto. Para cada umbral se calculan dos tasas (Albon, cap. 11):

$$\text{TPR} = \frac{TP}{TP + FN} \;(= \text{recall}) \qquad \text{FPR} = \frac{FP}{FP + TN}$$

y se dibuja el punto (FPR, TPR). Recorrer todos los umbrales traza la curva completa:

- Umbral 1.0 (nadie es positivo) → punto (0, 0), esquina inferior izquierda.
- Umbral 0.0 (todos positivos) → punto (1, 1), esquina superior derecha.
- El **clasificador perfecto** pasa por la esquina superior izquierda (0, 1): detecta todo sin una sola falsa alarma — la curva "sube en vertical de inmediato".
- El **azar** es la diagonal: cualquier punto donde TPR = FPR significa que subes detección y falsas alarmas al mismo ritmo.

Albon ilustra el recorrido con números concretos en su ejemplo: con umbral ≈ 0.53, TPR = 0.81 y FPR = 0.15; al subir el umbral a ≈ 0.81 (exigir más certeza para declarar positivo), el TPR cae a 0.56 pero el FPR baja a 0.047. Subir el umbral te vuelve conservador: dejas escapar positivos a cambio de menos ruido.

El **AUC** (área bajo la curva ROC) resume todos los umbrales en un número entre 0.5 (azar) y 1 (perfecto). Tiene además una lectura probabilística elegante: es la probabilidad de que, tomando al azar un positivo y un negativo, el modelo asigne mayor puntuación al positivo. Es decir, el AUC mide calidad de **ranking**, no de probabilidades — detalle que reaparecerá en la sección de calibración.

:::note[CONCEPTO CLAVE]
La ROC mira ambas clases y con fuerte desbalance puede verse 'bonita' aunque el modelo sea inútil para la clase rara, porque la tasa de falsos positivos se diluye entre los muchísimos negativos. La curva P-R se centra en la clase positiva: su línea base es la prevalencia, no la diagonal. Con desbalance, reporta P-R (y average precision) además de — o en lugar de — la ROC.
:::

Merece la pena desmenuzar *por qué* la ROC engaña con desbalance, porque hasta los libros lo formulan distinto. Huyen (cap. 4) afirma que la ROC "se centra solo en la clase positiva"; las notas dicen que "mira ambas clases". La formulación precisa reconcilia ambas: el TPR se calcula solo sobre los positivos y el FPR solo sobre los negativos, así que la curva usa información de las dos clases — pero el denominador del FPR es el número total de negativos. Con 476 negativos, pasar de 12 a 42 falsos positivos apenas mueve el FPR de 0.025 a 0.088: en el eje X de la ROC casi no se nota, mientras que la precision permanece estancada en ~0.37–0.39 pese a triplicar las alarmas (de 19 a 69). La curva P-R, al usar precision (cuyo denominador son las *predicciones* positivas, siempre escasas y valiosas), registra ese estancamiento sin diluirlo. Esta es exactamente la tesis del trabajo clásico de Davis y Goadrich que Huyen cita: con desbalance fuerte, la curva Precision–Recall da una imagen más informativa del comportamiento del algoritmo. En la práctica ambas fuentes y las notas convergen en la misma receta: con clases desbalanceadas, P-R y *average precision* mandan.

:::tip[NIVEL EXPERTO]
El AUC es invariante ante cualquier transformación monótona de las puntuaciones: puedes estrujar las probabilidades como quieras sin moverlo, porque solo le importa el orden. Eso lo hace robusto para comparar modelos de ranking… y completamente ciego a si las probabilidades son honestas. Un AUC de 0.95 con probabilidades absurdas es perfectamente posible — por eso ranking (sección actual) y calibración (sección 6.7) se evalúan por separado.
:::

## 6.4 · El umbral de decisión es una decisión de negocio

```python
f1s = [f1_score(yte_i, (y_probs >= t).astype(int)) for t in pr_thresholds]
mejor_idx = int(np.argmax(f1s))
mejor_t, mejor_f1 = pr_thresholds[mejor_idx], f1s[mejor_idx]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.plot(pr_thresholds, f1s, color=MORADO, lw=2)
ax.axvline(mejor_t, color=VERDE, ls="--", lw=1.4)
ax.scatter([mejor_t], [mejor_f1], color=VERDE, zorder=3, s=50)
ax.annotate(f"mejor umbral = {mejor_t:.3f}\nF1 = {mejor_f1:.3f}",
            (mejor_t, mejor_f1), xytext=(mejor_t + .08, mejor_f1 - .16), fontsize=9)
ax.set(xlabel="umbral de decisión", ylabel="F1", title="F1 vs umbral")
plt.tight_layout(); plt.show()
print("umbral 0.5:\n", confusion_matrix(yte_i, (y_probs >= .5).astype(int)))
print(f"umbral óptimo {mejor_t:.3f}:\n",
      confusion_matrix(yte_i, (y_probs >= mejor_t).astype(int)))
print("Bajar el umbral detecta más positivos (sube recall) a costa de más falsas")
print("alarmas: la elección depende del costo de cada error → decisión de NEGOCIO.")
```

**Salida**

```text
umbral 0.5:
 [[464  12]
 [ 42   7]]
umbral óptimo 0.161:
 [[434  42]
 [ 22  27]]
Bajar el umbral detecta más positivos (sube recall) a costa de más falsas
alarmas: la elección depende del costo de cada error → decisión de NEGOCIO.
```

![Curva de F1 en función del umbral de decisión](../../../assets/figuras/fig_p034.png)

*Figura 6.2 — El F1 en función del umbral de decisión: el máximo (F1 = 0.458) se alcanza en el umbral 0.161, marcado con la línea verde discontinua, muy lejos del 0.5 por defecto — a partir de ahí el F1 cae en escalones hasta llegar a cero cuando el umbral es tan alto que el modelo no declara ningún positivo.*

El 0.5 que scikit-learn usa por defecto no tiene nada de sagrado: es solo el punto medio. Albon (cap. 11) lo plantea en términos de negocio: si una falsa alarma le cuesta cara a tu empresa, querrás un umbral *alto* — fallarás en detectar algunos positivos, pero cuando el modelo grite "positivo", podrás creerle. Si lo caro es dejar escapar un caso, umbral *bajo*.

Pongámosle números a la "decisión de negocio" con las matrices de arriba. Supón que cada fraude no detectado (FN) cuesta 10 unidades y cada falsa alarma (FP) cuesta 1 (revisarla manualmente):

| Umbral | FP | FN | Costo esperado = 1·FP + 10·FN |
|---|---|---|---|
| 0.5 | 12 | 42 | 12 + 420 = **432** |
| 0.161 | 42 | 22 | 42 + 220 = **262** |

Bajar el umbral reduce el costo total un 39% *aunque el accuracy empeore* (de 0.897 a 0.878). Con la matriz de costos invertida, la conclusión se invertiría. Esto es lo que significa que el umbral sea una decisión de negocio: la métrica correcta no es F1 ni accuracy, sino el costo (o beneficio) esperado de tu problema concreto. scikit-learn permite convertir esa función de costo en una métrica de primera clase con `make_scorer`, utilizable en validación cruzada y búsqueda de hiperparámetros:

```python
# Código adicional: métrica de costo personalizada (Albon, cap. 11)
from sklearn.metrics import make_scorer

def costo_negocio(y_true, y_pred, c_fn=10, c_fp=1):
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return -(c_fn * fn + c_fp * fp)        # negativo: más alto = mejor

scorer_costo = make_scorer(costo_negocio, greater_is_better=True)
```

Una idea complementaria de Huyen (cap. 6) es la **medición de confianza** (*confidence measurement*): en lugar de un único umbral global, pensar el umbral de utilidad de *cada predicción individual*. Mostrar indiscriminadamente predicciones dudosas erosiona la confianza del usuario (el smartwatch que cree que corres cuando caminas rápido) o causa daños graves (un sistema predictivo que señala a un inocente). Las predicciones por debajo del umbral de confianza pueden descartarse, derivarse a un humano o disparar una petición de más información — las métricas agregadas miden el promedio del sistema, pero la confianza se gestiona muestra a muestra.

:::caution[ERROR TÍPICO]
Elegir el umbral que maximiza F1 *sobre el test set* y reportar el F1 de ese mismo test. Acabas de filtrar información del test a tu decisión: es una forma sutil de data leakage (ver §5). El umbral se elige en un conjunto de validación (o por validación cruzada) y el test queda intacto para la evaluación final. Y segundo error encadenado: maximizar F1 por inercia cuando tus costos son asimétricos — F1 pesa precision y recall por igual, cosa que tu negocio casi nunca hace.
:::

## 6.5 · La matriz de confusión como mapa de calor y F-beta

```python
from sklearn.metrics import ConfusionMatrixDisplay, fbeta_score, log_loss
fig, ax = plt.subplots(figsize=(4.4, 3.2))
ConfusionMatrixDisplay.from_predictions(
    yte_i, (y_probs >= .5).astype(int), ax=ax, cmap="Blues", colorbar=False,
    display_labels=["negativa", "positiva"])
ax.set_title("Matriz de confusión (umbral 0.5)"); ax.grid(False)
plt.tight_layout(); plt.show()
for beta in [0.5, 1, 2]:
    print(f"F{beta}: {fbeta_score(yte_i, y_probs >= .5, beta=beta):.3f}")
print(f"log-loss: {log_loss(yte_i, y_probs):.3f} (castiga estar seguro y equivocado)")
```

**Salida**

```text
F0.5: 0.280
F1: 0.206
F2: 0.163
log-loss: 0.274 (castiga estar seguro y equivocado)
```

![Matriz de confusión como mapa de calor con umbral 0.5](../../../assets/figuras/fig_p035.png)

*Figura 6.3 — La matriz de confusión con umbral 0.5 como mapa de calor: el azul intenso de la celda de 464 verdaderos negativos domina la escala de color, mientras que las celdas de los positivos (42 falsos negativos frente a solo 7 verdaderos positivos) quedan casi blancas — el desbalance y el bajo recall de la clase positiva saltan a la vista de inmediato.*

Albon (cap. 11) destaca tres claves de lectura del mapa de calor que conviene interiorizar: (1) un modelo perfecto concentra todos los conteos en la **diagonal** y deja ceros fuera; un modelo malo los esparce de forma uniforme; (2) la matriz no solo dice *cuánto* falla el modelo sino *cómo* falla — los patrones de confusión revelan qué pares de clases se mezclan (en su ejemplo con iris, el modelo distingue *setosa* sin esfuerzo pero confunde sistemáticamente *virginica* con *versicolor*); (3) funciona con cualquier número de clases, aunque con cientos se vuelve ilegible. Revisa siempre la convención de ejes: aquí las filas son la clase real y las columnas la predicha.

Para quien viene del análisis de datos, la matriz de confusión no es más que una tabla de contingencia, y pandas la construye a mano con `pd.crosstab` — la misma función de tabulación cruzada de frecuencias que ya usabas para explorar datos (McKinney, cap. 10) —, con la ventaja de los márgenes:

```python
# Código adicional: la matriz de confusión es un crosstab (McKinney, cap. 10)
import pandas as pd
pd.crosstab(pd.Series(yte_i, name="real"),
            pd.Series((y_probs >= .5).astype(int), name="predicha"),
            margins=True)
```

**Salida**

```text
predicha    0   1  All
real
0         464  12  476
1          42   7   49
All       506  19  525
```

Los márgenes regalan lecturas inmediatas: el modelo solo emitió 19 alarmas de 525 casos, y la columna `All` recupera los `support` del `classification_report`.

La familia $F_\beta$ generaliza el F1 con un parámetro que codifica cuántas veces más te importa el recall que la precision:

$$F_\beta = (1+\beta^2)\cdot\frac{P \cdot R}{\beta^2 P + R}$$

Con $\beta = 1$ recuperas el F1; con $\beta = 2$ el recall pesa (aproximadamente) cuatro veces más ($\beta^2$); con $\beta = 0.5$ domina la precision. Comprueba la coherencia con la salida: nuestro modelo tiene precision (0.368) mayor que recall (0.143), así que F0.5 > F1 > F2 — la versión que premia su punto fuerte sale mejor parada.

El log-loss (o *entropía cruzada binaria*) evalúa directamente las probabilidades:

$$\text{log-loss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right]$$

Si el caso es positivo ($y_i=1$) y predijiste $\hat{p}_i = 0.99$, el costo $-\log(0.99)$ es casi cero; si predijiste 0.01, el costo $-\log(0.01) \approx 4.6$ es enorme. De ahí el lema "castiga estar seguro y equivocado".

:::note[CONCEPTO CLAVE]
Fβ generaliza el F1: β > 1 pesa más el recall (detectar enfermedad: dejar escapar un caso es lo grave) y β < 1 pesa más la precision (filtro de spam: una falsa alarma molesta más). El log-loss, además, evalúa las probabilidades en sí — es la entropía cruzada de la sección 9 usada como métrica: predecir 0.99 y fallar cuesta carísimo.
:::

## 6.6 · Multiclase: macro vs weighted

```python
from sklearn.metrics import f1_score as f1m
y3      = np.array([0]*50 + [1]*30 + [2]*8)
y3_pred = np.concatenate([np.full(50, 0),                     # clase 0 perfecta
                          np.where(np.arange(30) < 24, 1, 0), # clase 1 regular
                          np.where(np.arange(8) < 3, 2, 0)])  # clase 2 mal
for avg in ["macro", "weighted", "micro"]:
    print(f"F1 {avg:9s}: {f1m(y3, y3_pred, average=avg):.3f}")
```

**Salida**

```text
F1 macro    : 0.778
F1 weighted : 0.864
F1 micro    : 0.875
```

¿De dónde salen esos tres números? Precision, recall y F1 nacieron binarias; para multiclase se aplica la estrategia *one-vs-rest*: se calcula la métrica para cada clase como si fuera "la positiva" contra todas las demás, y luego se agregan los resultados con una de tres recetas (Albon, cap. 11):

- **macro**: media simple de los F1 por clase — cada clase pesa lo mismo, sea gigante o diminuta.
- **weighted**: media ponderada por el `support` (frecuencia) de cada clase.
- **micro**: agrega los TP/FP/FN de todas las combinaciones observación-clase antes de calcular la métrica; en clasificación single-label coincide con el accuracy.

Hagamos la cuenta a mano para nuestro ejemplo y se entiende todo:

| Clase | support | precision | recall | F1 |
|---|---|---|---|---|
| 0 (perfecta) | 50 | 50/61 ≈ 0.820 | 1.000 | 0.901 |
| 1 (regular) | 30 | 1.000 | 0.800 | 0.889 |
| 2 (mal) | 8 | 1.000 | 0.375 | 0.545 |

- **macro** = (0.901 + 0.889 + 0.545)/3 ≈ **0.778** — el 0.545 de la clase rara arrastra la media hacia abajo, visible.
- **weighted** = (50·0.901 + 30·0.889 + 8·0.545)/88 ≈ **0.864** — la clase 2 solo pesa 8/88: su desastre queda enterrado.
- **micro** = aciertos totales / total = 77/88 ≈ **0.875** — es el accuracy con otro nombre, dominado por las clases grandes.

:::caution[ERROR TÍPICO]
Con clases desbalanceadas, weighted (pondera por frecuencia) esconde el desastre de la clase rara; macro (promedio simple entre clases) la hace valer igual que las demás. Si la clase minoritaria importa — fraude, enfermedad, churn — reporta macro y mira el reporte por clase, no un único número.
:::

:::tip[NIVEL EXPERTO]
La evaluación por clase es el caso particular de una práctica más general que Huyen (cap. 6) considera imprescindible en producción: la **evaluación por slices** (subgrupos de los datos: móvil vs escritorio, país, tipo de cliente…). Su ejemplo canónico: el modelo A logra 98% de accuracy en el subgrupo mayoritario (90% de los datos) y 80% en el minoritario → 96.2% global; el modelo B logra 95% y 95% → 95% global. Mirando solo el agregado eliges A; mirando los slices descubres que A discrimina al subgrupo minoritario — con el riesgo ético, legal y reputacional que implica si ese subgrupo corresponde a un colectivo demográfico. Peor aún: por la **paradoja de Simpson**, un modelo puede ganar en *todos* los subgrupos y perder en el agregado (Huyen lo ilustra con el estudio de cálculos renales de Charig et al. y con las admisiones de Berkeley de 1973, donde las mujeres tenían mayor tasa de admisión que los hombres en 4 de 6 departamentos y aun así menor tasa global). Para descubrir los slices críticos, Huyen propone tres vías: heurísticas de dominio, análisis manual de errores (su equipo descubrió así que el modelo fallaba en móviles… por un botón medio oculto en pantallas pequeñas) y herramientas automáticas tipo *Slice Finder*. Con pandas, un `groupby` sobre la columna del slice aplicando tu métrica por grupo resuelve la mecánica (McKinney, cap. 10).
:::

:::note[PRACTÍCALO]
Ejercicio. Modelo A: precision 0.9, recall 0.3. Modelo B: precision 0.6, recall 0.7. ¿Cuál tiene mejor F1 y qué significa la diferencia?

<details>
<summary>Ver solución</summary>

Solución: F1(A) = 2·(0.9·0.3)/(1.2) = 0.45; F1(B) = 2·(0.6·0.7)/(1.3) ≈ 0.646. Gana B: la media armónica castiga el recall pésimo de A. A solo sirve si las falsas alarmas son carísimas — y esa ya es una decisión de negocio, no de la métrica.

</details>
:::

## 6.7 · ¿Y si la probabilidad tiene que ser de verdad? Calibración

Que un modelo diga 0.8 no garantiza que acierte el 80% de esas veces: un modelo está **calibrado** cuando sus probabilidades significan lo que dicen (Huyen, cap. 6). Aquí nos quedamos con la herramienta de *medición*; el tratamiento completo — definición desarrollada, ejemplos de producción y la corrección con Platt scaling / `CalibratedClassifierCV` — vive en §9.3. La **curva de calibración** agrupa las predicciones por probabilidad y compara contra la frecuencia real observada — la diagonal es la honestidad perfecta:

```python
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
rf_i = RandomForestClassifier(n_estimators=150,
                              random_state=SEMILLA).fit(Xtr_i, ytr_i)
p_rf = rf_i.predict_proba(Xte_i)[:, 1]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for p_, nombre, color in [(y_probs, "logística", AZUL), (p_rf, "random forest", VERDE)]:
    frac, media = calibration_curve(yte_i, p_, n_bins=8, strategy="quantile")
    ax.plot(media, frac, "o-", color=color, lw=1.6, ms=4, label=nombre)
ax.plot([0, 1], [0, 1], ls="--", color=GRIS, label="calibración perfecta")
ax.set(title="Curva de calibración (test)", xlabel="probabilidad predicha",
       ylabel="frecuencia real de positivos")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
```

![Curva de calibración de logística vs random forest](../../../assets/figuras/fig_p036.png)

*Figura 6.4 — Curva de calibración en test para la regresión logística (azul) y el random forest (verde): ambas siguen de cerca la diagonal de calibración perfecta en el rango de probabilidades que el modelo emite (concentrado por debajo de ~0.45), con pequeñas desviaciones — la frecuencia real de positivos coincide razonablemente con la probabilidad predicha.*

La regla para saber si te afecta: si solo necesitas *ordenar* (qué anuncio mostrar primero), el ranking basta; si la probabilidad se usa como *número* — conteos esperados, precios, riesgos —, la calibración es imprescindible (los ejemplos desarrollados, en §9.3).

:::tip[NIVEL EXPERTO]
La logística suele salir bien calibrada 'de fábrica' (optimiza la log-verosimilitud, que premia probabilidades honestas); los bosques tienden a ser tímidos en los extremos (promediar votos comprime hacia el centro) — es lo que muestra la figura de arriba. Ranking (AUC) y calibración son virtudes independientes: puedes tener una sin la otra; la corrección, en §9.3.
:::

## 6.8 · El techo de cualquier clasificador: el error de Bayes

Antes de frustrarte porque un modelo no llega al 100% de acierto, conviene saber que casi nunca es posible. Si conocieras las probabilidades verdaderas $P(y|x)$, la mejor regla concebible sería elegir siempre la clase más probable: ese es el **clasificador de Bayes**, y su tasa de error — el **error de Bayes** — es la cota inferior que ningún clasificador puede cruzar.

¿Por qué existe ese error mínimo aunque seas omnisciente? Porque las clases se **solapan**: en una región donde el 70% de los puntos son clase A y el 30% clase B, hasta la regla perfecta acierta el 70% y se equivoca el 30%. Ese solapamiento es el ruido irreducible σ² de la descomposición de la sección 4, ahora en versión clasificación. Lo ilustramos midiendo el error de Bayes en un problema donde sí conocemos la verdad:

```python
from scipy.stats import norm
# Dos clases gaussianas 1D que se solapan; priors 0.5/0.5
mu0, mu1, s = -1.0, 1.0, 1.2
xs = np.linspace(-5, 5, 2000)
p0, p1 = norm.pdf(xs, mu0, s), norm.pdf(xs, mu1, s)
# El clasificador de Bayes elige la clase de mayor densidad*prior
err_bayes = np.trapezoid(np.minimum(p0, p1), xs) / 2   # área del solapamiento / 2
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.fill_between(xs, np.minimum(p0, p1), color=ROJO, alpha=.35,
                label=f"zona de error inevitable")
ax.plot(xs, p0, color=AZUL, lw=2, label="P(x | clase 0)")
ax.plot(xs, p1, color=VERDE, lw=2, label="P(x | clase 1)")
ax.axvline(0, ls="--", color=GRIS, lw=1.2)
ax.set(title=f"Error de Bayes ≈ {err_bayes:.3f}: el mejor clasificador posible "
             f"falla {err_bayes:.1%}", xlabel="x")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
print(f"Ningún modelo (logística, SVM, red, bosque) puede bajar de ~{err_bayes:.1%}")
print("en este problema: el solapamiento de las clases es ruido irreducible.")
```

**Salida**

```text
Ningún modelo (logística, SVM, red, bosque) puede bajar de ~20.2%
en este problema: el solapamiento de las clases es ruido irreducible.
```

![Error de Bayes como zona de solapamiento entre dos gaussianas](../../../assets/figuras/fig_p037_1.png)

*Figura 6.5 — Dos densidades gaussianas solapadas, P(x | clase 0) en azul y P(x | clase 1) en verde, con la frontera de decisión óptima en x = 0: la zona roja sombreada bajo el mínimo de ambas curvas es el error inevitable (~20.2%) que ningún clasificador puede reducir, porque proviene del solapamiento mismo de las clases.*

Esta idea conecta de forma natural con el **baseline humano** de Huyen (cap. 6): en muchas tareas el desempeño de un experto humano funciona como estimación práctica del techo alcanzable, y medirse contra él no es solo cuestión de orgullo — en un sistema de conducción autónoma, sin esa comparación nunca convencerás a los usuarios de confiar en el sistema. Y la otra cara de la moneda, también de Huyen: un sistema puede ser *bueno* (cerca del techo, mejor que sus predecesores) sin ser *útil* (si no supera al humano donde importa), y puede ser *mediocre* respecto al techo y aun así *útil* (el autocompletado de tu teclado falla muchísimo y aun así te ahorra tiempo). El error de Bayes te dice cuánto margen de mejora queda; el negocio te dice cuánto de ese margen vale la pena perseguir.

:::tip[NIVEL EXPERTO]
Esto cambia cómo lees tus métricas. Si tu modelo acierta el 85% y el error de Bayes ronda el 14%, estás casi en el techo: buscar el último punto porcentual es perseguir ruido, y mejor inviertes en otra cosa (más features informativas, no más complejidad). En la práctica el error de Bayes no se conoce, pero se estima: el desempeño de un humano experto o de un ensamble muy potente sirve de proxy de ese techo. Saber que existe te ahorra meses peleando contra un límite teórico — una de las lecciones más valiosas de ESL.
:::

## Aplicaciones reales

*(Los casos son de Huyen, cap. 6.)*

- **Detección de fraude bancario.** El caso arquetípico de desbalance extremo (prevalencias del 0.1–1%). Accuracy es inútil; se trabaja con curvas P-R, average precision y umbrales elegidos por costo esperado: cada FN es dinero perdido, cada FP es una revisión manual o un cliente molesto con la tarjeta bloqueada.
- **Cribado y triage médico.** Dejar escapar una enfermedad grave (FN) es mucho peor que una falsa alarma que se descarta con una segunda prueba: se optimiza recall y se reporta F2. Además, si la probabilidad alimenta decisiones clínicas, debe estar calibrada (§9.3).
- **Filtros de spam y moderación de contenido.** El error caro es el FP (un correo legítimo al spam, un post inocente censurado): precision al mando, F0.5 como resumen.
- **Pricing de publicidad online.** Predicción de CTR donde la probabilidad se multiplica por el valor del clic para fijar pujas: aquí la calibración es directamente dinero — un modelo que predice 10% donde la realidad es 5% duplica tu estimación de ingresos.
- **Churn con clientes de pago.** Ejemplo de slice crítico: los usuarios de pago importan más que los gratuitos, así que la métrica se monitoriza por separado en ese segmento aunque el agregado se vea bien.
- **Robustez ante datos reales.** Los alumnos de Huyen entrenaron un detector de COVID por tos con audio limpio de hospital; en producción, con micrófonos malos y ruido de fondo, el modelo predecía casi al azar. Los *tests de perturbación* (evaluar sobre el test set con ruido inyectado) y la regla "elige el modelo que mejor funciona sobre datos perturbados, no sobre datos limpios" salen directamente de ese fracaso.
- **Equidad y sesgos.** Un estudio de Berkeley citado por Huyen encontró 1.3 millones de solicitudes de hipoteca de candidatos solventes negros y latinos rechazadas entre 2008 y 2015; al eliminar los atributos raciales, eran aceptadas. Los *tests de invarianza* (cambiar el atributo sensible y verificar que la predicción no cambia) y la evaluación por slices son la línea de defensa métrica contra estos sesgos.

## Errores comunes y malinterpretaciones

*(Síntesis de Huyen, caps. 4 y 6, y Albon, cap. 11.)*

1. **Reportar accuracy con clases desbalanceadas.** La *paradoja del accuracy*: con un cáncer presente en el 0.1% de la población, el modelo "nadie tiene cáncer" logra 99.9% de accuracy y cero utilidad. Nuestro propio ejemplo lo sufre: 0.897 de accuracy, por debajo del 0.907 de la regla cero.
2. **Presumir una métrica sin baseline.** El F1 de 0.90 que era idéntico al azar (§19.2). Siempre: aleatorio, regla cero, heurística simple, humano y solución existente antes de celebrar.
3. **Reportar F1 sin decir cuál es la clase positiva.** F1 es asimétrico: 0.17 o 0.95 según qué clase declares positiva.
4. **Fiarse de una ROC bonita con desbalance fuerte.** El FPR se diluye entre los miles de negativos; la curva P-R revela lo que la ROC maquilla.
5. **Elegir el umbral sobre el test set.** Es leakage de la decisión: umbral en validación, test virgen para el veredicto final.
6. **Promediar con `weighted` cuando la clase rara es la que importa.** El desastre de la minoritaria desaparece bajo la ponderación; usa `macro` y el reporte por clase.
7. **Usar probabilidades sin calibrar para pricing, riesgo o conteos esperados.** AUC alto no implica probabilidades honestas: son virtudes independientes.
8. **Mirar solo la métrica agregada.** Por slices puede esconderse discriminación de subgrupos o incluso invertirse la comparación entre modelos (paradoja de Simpson).
9. **Comparar MSE/RMSE entre problemas con escalas distintas.** Son métricas en unidades de $y$; para comparar entre datasets usa $R^2$ u otras adimensionales.
10. **Perseguir el 100% de acierto.** Si el error de Bayes es 14%, el 86% de accuracy ya es (casi) el techo; lo que falta es ruido irreducible, no mala ingeniería.

## Conexiones con otros temas

- **Con la descomposición sesgo-varianza (sección 4):** el error de Bayes es el ruido irreducible σ² en versión clasificación; las métricas de esta sección miden la suma de los tres componentes, y el baseline humano estima cuánto es irreducible.
- **Con la entropía cruzada (sección 9):** el log-loss *es* la entropía cruzada usada como métrica de evaluación; la misma función que la logística y las redes optimizan como pérdida de entrenamiento. Por eso la logística sale calibrada "de fábrica".
- **Con validación y data leakage (sección 5):** toda métrica debe calcularse sobre datos que el modelo no vio (Albon abre su capítulo de evaluación con esta idea); regla: divide primero, ajusta solo con train (ver §5); y la elección de umbral o la calibración consumen su propia partición de datos.
- **Con clustering (más adelante):** cuando no hay etiquetas no puedes comparar contra la verdad, pero sí medir la geometría de los grupos: el **coeficiente de silueta** $s_i = (b_i - a_i)/\max(a_i, b_i)$ — con $a_i$ la distancia media de la observación a su propio clúster y $b_i$ al clúster ajeno más cercano — vale entre −1 y 1 y premia clústeres densos y bien separados (Albon, cap. 11).
- **Con el diagnóstico de modelos:** las curvas de aprendizaje (ver §4) responden a "¿me conviene conseguir más datos?" usando estas mismas métricas como eje Y.
- **Con MLOps y monitoreo en producción:** las métricas de esta sección (accuracy, F1, AUC-ROC…) son exactamente las que se monitorizan tras el despliegue para detectar degradación, junto con los tests de perturbación, invarianza y expectativa direccional que sanean el modelo antes de salir (Huyen, cap. 6).

## Ideas clave para recordar

- RMSE se reporta porque está en las unidades de $y$; MAE es robusto a outliers; MSE amplifica los errores grandes; $R^2$ compara contra "predecir la media" y puede ser negativo.
- El accuracy con desbalance es una ilusión óptica: compáralo siempre contra la regla cero (clase mayoritaria).
- Precision = pureza de tus alarmas; recall = cobertura de los positivos reales. F1 es su media armónica: se hunde hacia el peor de los dos.
- Sin baseline no hay métrica: aleatorio, regla cero, heurística, humano y solución existente (Huyen, cap. 6; la tabla canónica, en §19.1).
- La ROC pinta TPR vs FPR para todos los umbrales; el AUC es la probabilidad de rankear un positivo por encima de un negativo. Con desbalance fuerte, la curva P-R (línea base = prevalencia) cuenta la verdad.
- El umbral 0.5 es arbitrario: el correcto minimiza el costo esperado de FP y FN — una decisión de negocio, elegida en validación, nunca en test.
- $F_\beta$ codifica la asimetría de costos: β>1 prioriza recall (medicina), β<1 prioriza precision (spam).
- En multiclase: macro da voz a las clases raras, weighted las silencia, micro es el accuracy disfrazado.
- Calibración: que "70%" signifique 70%. Independiente del ranking; imprescindible si la probabilidad alimenta conteos, precios o riesgos (§9.3).
- Evalúa por slices: el agregado esconde sesgos y la paradoja de Simpson puede invertir tus conclusiones.
- El error de Bayes es el techo: conocer (o estimar con un humano experto) ese límite te dice cuándo dejar de optimizar.

## Preguntas de estudio

1. **¿Por qué se reporta RMSE en lugar de MSE, y cuándo preferirías MAE?**
   *El RMSE devuelve el error a las unidades originales de $y$, lo que lo hace interpretable ("me equivoco en ±1.79 unidades"). El MAE se prefiere cuando hay outliers que no quieres que dominen la métrica, porque pondera todos los errores linealmente en vez de cuadráticamente.*

2. **Tu modelo de fraude tiene accuracy 0.897 y la clase legítima es el 90.7% del test. ¿Es un buen modelo?**
   *No necesariamente: la regla cero ("todo es legítimo") logra 0.907 sin ML. El modelo solo se justifica si su capacidad de detectar fraudes (recall de la clase positiva) aporta más valor que esa pérdida de accuracy. Hay que mirar la matriz de confusión y el costo de cada error, no el accuracy.*

3. **¿Qué pregunta responde la precision y cuál el recall? Da un ejemplo donde priorizarías cada una.**
   *Precision: "de lo que marqué positivo, ¿cuánto lo era?" — prioritaria cuando la falsa alarma es cara (filtro de spam). Recall: "de los positivos reales, ¿cuántos detecté?" — prioritario cuando dejar escapar un caso es lo grave (cribado de cáncer).*

4. **¿Por qué la curva ROC puede verse excelente en un problema con 1% de positivos mientras el modelo es inútil en la práctica?**
   *Porque el FPR divide los falsos positivos entre el total de negativos, que es enorme: miles de falsas alarmas apenas mueven el eje X. La curva P-R usa precision, cuyo denominador son las predicciones positivas, y delata el problema; su línea base es la prevalencia (Davis y Goadrich, vía Huyen, cap. 4).*

5. **¿Qué interpretación probabilística tiene el AUC y por qué un AUC alto no garantiza buenas probabilidades?**
   *AUC = probabilidad de que un positivo aleatorio reciba mayor puntuación que un negativo aleatorio: mide ranking. Es invariante a transformaciones monótonas de las puntuaciones, así que las probabilidades pueden estar arbitrariamente mal calibradas sin que el AUC se entere.*

6. **Enumera los cinco baselines de Huyen y explica cuál desenmascaró el "F1 de 0.90" de su anécdota.**
   *Aleatorio, heurística simple, regla cero, humano y solución existente; lo desenmascaró el aleatorio que sigue la distribución de etiquetas — con la clase positiva al 90%, el azar también da F1 ≈ 0.90 (el caso completo, en §19.2).*

7. **Con costo 10 por FN y 1 por FP, ¿por qué el umbral 0.161 es mejor que 0.5 en el ejemplo de la sección 6.4 aunque su accuracy sea peor?**
   *Porque el costo esperado baja de 432 (12 FP + 42 FN) a 262 (42 FP + 22 FN): detectar 20 fraudes más compensa de sobra las 30 falsas alarmas extra. El accuracy pondera ambos errores por igual, cosa que el negocio no hace.*

8. **¿Cuándo reportarías F1 macro y cuándo weighted en un problema multiclase?**
   *Macro cuando la clase minoritaria importa (fraude, enfermedad, churn): da el mismo peso a cada clase y deja ver el desastre de la rara. Weighted refleja el rendimiento "por observación", pero entierra a las clases pequeñas bajo la ponderación por frecuencia.*

9. **¿Qué significa que un modelo esté calibrado y en qué aplicación es imprescindible aunque el ranking ya sea correcto?**
   *Que de todas las predicciones de "X%", el evento ocurra el X% de las veces; imprescindible cuando la probabilidad se usa como número — clics esperados para pricing, riesgo crediticio, triage (desarrollo y corrección, en §9.3).*

10. **Tu modelo acierta 85% y estimas que un comité de expertos humanos acierta 86%. ¿Qué decisión de ingeniería se deriva?**
    *Que estás prácticamente en el techo (el desempeño humano experto es un proxy del error de Bayes): invertir en más complejidad de modelo es perseguir ruido irreducible. Si necesitas mejorar, busca nuevas features informativas que reduzcan el solapamiento entre clases, o reevalúa si el margen restante vale el esfuerzo.*
