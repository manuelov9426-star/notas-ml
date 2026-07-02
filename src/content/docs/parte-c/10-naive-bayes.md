---
title: "10 · Regla de Bayes y Naive Bayes (Clase 5)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 5 del curso · 1 figura · 1 ejercicio"
---


Esta sección presenta el primer clasificador *probabilístico generativo* del curso. Naive Bayes combina tres ideas — el teorema de Bayes, un supuesto de independencia deliberadamente ingenuo y el conteo de frecuencias como "entrenamiento" — para producir el modelo más rápido del curso y el baseline canónico de la clasificación de texto. Albon (cap. 18) resume sus cuatro virtudes prácticas: es intuitivo, funciona con pocos datos, tiene un coste computacional bajísimo tanto en entrenamiento como en predicción, y aun así da resultados sólidos en una variedad sorprendente de contextos. Eso lo convierte en el candidato ideal del principio «empieza por el modelo más simple» (ver §8.2).

## 10.1 · El teorema de Bayes, con los nombres de la clase

El teorema en su forma clásica:

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

La derivación cabe en dos líneas y conviene saberla para el examen. Por definición de probabilidad condicional, $P(A \mid B) = P(A \cap B)/P(B)$ y $P(B \mid A) = P(A \cap B)/P(A)$. Despejando la probabilidad conjunta de la segunda igualdad, $P(A \cap B) = P(B \mid A)\,P(A)$, y sustituyendo en la primera se obtiene el teorema. No es un axioma misterioso: es álgebra sobre la definición de condicional. Su poder está en que permite **invertir** la condicional: convierte algo fácil de estimar a partir de datos históricos — "¿qué tan probables son estos síntomas/palabras/medidas si la clase fuera A?" — en lo que realmente queremos — "¿qué tan probable es la clase A dado lo que observo?".

| Término | Nombre (diapositivas) | En clasificación significa… |
|---|---|---|
| $P(A \mid B)$ | Probabilidad posterior | $p(\text{clase} \mid \text{datos observados})$: lo que queremos |
| $P(A)$ | Probabilidad previa (*prior*) | Qué tan frecuente es la clase antes de ver nada |
| $P(B \mid A)$ | Verosimilitud (*likelihood*) | Qué tan probables son estos datos si la clase fuera A |
| $P(B)$ | Evidencia | Normalizador; igual para todas las clases → se puede ignorar al comparar |

Traducido a la notación de clasificación con $m$ features, que es como lo presenta Albon (cap. 18):

$$P(y \mid x_1, \dots, x_m) = \frac{P(x_1, \dots, x_m \mid y)\,P(y)}{P(x_1, \dots, x_m)}$$

donde el denominador recibe también el nombre de **probabilidad marginal** (*marginal probability*): es la probabilidad de observar esos datos sumando sobre todas las clases posibles, $P(x) = \sum_k P(x \mid y{=}k)\,P(y{=}k)$. Como ese denominador es el mismo para todas las clases que comparamos, la regla de decisión solo necesita los **numeradores**: para cada observación, gana la clase con el mayor numerador del posterior. Esta regla tiene nombre propio en la literatura: estimación **MAP** (*maximum a posteriori*):

$$\hat{y} = \arg\max_{y}\; P(x_1, \dots, x_m \mid y)\,P(y)$$

:::note[CONCEPTO CLAVE]
La evidencia $P(B)$ se ignora al clasificar porque es constante entre clases: solo reescala todos los numeradores por el mismo factor y no altera cuál es el mayor. Pero ojo: si lo que necesitas es la *probabilidad* posterior (no solo la clase ganadora), entonces sí hay que dividir por la evidencia para que las probabilidades sumen 1 — exactamente lo que hace el ejercicio resuelto al final de esta sección.
:::

## 10.2 · Generativo vs discriminativo

:::note[DE LAS DIAPOSITIVAS]
La Clase 5 introduce la gran división. Un modelo **discriminativo** (la logística) aprende directamente $p(y|x)$: solo le importa la frontera. Un modelo **generativo** aprende $p(x|y)$ y $p(y)$ — cómo se generan los datos de cada clase — y clasifica vía Bayes: $y = \arg\max p(x|y)\cdot p(y)$. El modelo generativo gaussiano de la clase estima por máxima verosimilitud la media $\mu_k$ de cada clase, la covarianza $\Sigma$ y el prior $\phi$; con esas piezas puede incluso **generar datos sintéticos**, cosa que la logística no puede.
:::

Vale la pena detenerse en qué compra cada enfoque, porque esta división reaparece durante todo el máster (de LDA a los modelos generativos de imágenes):

| | Discriminativo (logística) | Generativo (Naive Bayes, modelo gaussiano) |
|---|---|---|
| Qué aprende | $p(y \mid x)$ directamente | $p(x \mid y)$ y $p(y)$, combina vía Bayes |
| En qué gasta su capacidad | Solo en la frontera de decisión | En modelar la distribución completa de cada clase |
| ¿Puede generar datos sintéticos? | No | Sí (muestrear de $p(x \mid y)$) |
| ¿Incorpora priors de clase explícitos? | No de forma natural | Sí, $P(y)$ es un parámetro explícito |
| Entrenamiento | Iterativo (descenso de gradiente) | Una pasada: contar / estimar medias y varianzas |
| Supuesto fuerte | Frontera (log-odds) lineal | Independencia condicional de las features |

La fila de supuestos es la clave. Huyen (cap. 6) insiste en que "todos los modelos están equivocados, pero algunos son útiles" (la cita es de George Box): cada modelo aproxima la realidad mediante supuestos, y elegir modelo es en gran parte preguntarse si tus datos los satisfacen. En su lista de supuestos típicos aparecen exactamente los dos bandos de esta tabla: el clasificador lineal asume fronteras de decisión lineales, y Naive Bayes asume que **los valores de los atributos son independientes entre sí dada la clase**. Ninguno de los dos supuestos suele ser literalmente cierto; la pregunta práctica es cuál se rompe de forma menos dañina en tu problema.

Naive Bayes y la regresión logística forman además la pareja generativo–discriminativo más estudiada de la literatura (con supuestos gaussianos de igual varianza, el posterior de NB tiene exactamente la forma sigmoide de la logística). El resultado clásico de Ng y Jordan (2002), que ya citamos en 9.4, es que el generativo, al apoyarse en supuestos fuertes, alcanza su techo con **muy pocos datos**, mientras que el discriminativo necesita más datos pero suele alcanzar un techo más alto. Este duelo es, de hecho, el caso de estudio de la curva de aprendizaje de la Figura 6-1 de Huyen, que enfrenta un Naive Bayes a un SVM (ver §4). Moraleja práctica: con un dataset pequeño, NB es difícil de batir; con datos abundantes, la logística (y modelos mayores) lo adelantan.

## 10.3 · El supuesto 'inocente'

Calcular $p(x_1,\dots,x_m \mid y)$ completo exigiría la cadena

$$P(x_1 \mid y)\cdot P(x_2 \mid x_1, y)\cdot P(x_3 \mid x_2, x_1, y)\cdots$$

— inviable de estimar. ¿Por qué inviable, exactamente? Cuenta parámetros: con $m$ features binarias, la distribución conjunta $p(x_1,\dots,x_m \mid y)$ tiene $2^m - 1$ parámetros libres **por clase**. Con un vocabulario de spam de solo 1 000 palabras serían $2^{1000}$ combinaciones — más que átomos en el universo observable; ningún dataset contiene suficientes ejemplos para estimar eso. Naive Bayes corta por lo sano: asume que las features son **independientes dado y**, y la cadena colapsa en un producto simple:

$$p(x_1, \dots, x_m \mid y) = \prod_{j=1}^{m} p(x_j \mid y) \qquad \Rightarrow \qquad \hat{y} = \arg\max_y \; P(y)\prod_{j=1}^{m} P(x_j \mid y)$$

El recuento de parámetros pasa de exponencial a **lineal**: $m$ parámetros por clase. Ese es el trato que hace NB: sesga el modelo con un supuesto casi seguramente falso a cambio de poder estimarlo con datasets pequeños. De ahí el nombre — el supuesto es *naive* (ingenuo/inocente) porque ignora todas las correlaciones entre features: que 'gratis' y 'premio' tiendan a aparecer juntas en el spam, que la altura y el peso de una persona estén correlacionados. Y sin embargo, como subraya Albon (cap. 18), ese supuesto está "frecuentemente equivocado en la práctica", pero eso apenas impide construir clasificadores de alta calidad.

```python
from sklearn.naive_bayes import GaussianNB
from scipy.stats import norm
Xn, yn = make_blobs(n_samples=300, centers=[[-1.8, -1.],[1.8, 1.]],
                    cluster_std=[1.0, 1.35], random_state=SEMILLA)
nb = GaussianNB().fit(Xn, yn)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
xs = np.linspace(-6, 6, 300)
for k, color in [(0, AZUL), (1, ROJO)]:
    mu, var = nb.theta_[k, 0], nb.var_[k, 0]
    axes[0].plot(xs, norm.pdf(xs, mu, np.sqrt(var)), color=color, lw=2,
                 label=f"p(x1 | y={k})")
    axes[0].hist(Xn[yn == k, 0], bins=18, density=True, alpha=.25, color=color)
axes[0].set(title="Lo que aprende GaussianNB: una gaussiana por clase y feature",
            xlabel="x1"); axes[0].legend(fontsize=8)
frontera_decision(nb, Xn, yn, ax=axes[1], titulo="Frontera resultante (vía Bayes)")
plt.tight_layout(); plt.show()
print("priors P(y):", nb.class_prior_.round(3))
print("medias por clase (θ̂ ):\n", nb.theta_.round(2))
```

**Salida**

```text
priors P(y): [0.5 0.5]
medias por clase (θ̂ ):
 [[-1.83 -0.98]
 [ 1.82  0.93]]
```

![Gaussianas aprendidas por GaussianNB y frontera de decisión resultante](../../../assets/figuras/fig_p055.png)

*Figura 10.1 — A la izquierda, las dos gaussianas que GaussianNB ajusta sobre la feature x1 (una por clase, azul para y=0 y roja para y=1), superpuestas a los histogramas de los datos: las curvas calcan la media y la dispersión de cada clase. A la derecha, la frontera de decisión curva que resulta de combinar esas verosimilitudes vía Bayes sobre los dos blobs.*

Lo que el código deja a la vista es el "motor" completo de `GaussianNB`. Para cada feature $j$ y cada clase $k$ asume una verosimilitud normal:

$$p(x_j \mid y{=}k) = \frac{1}{\sqrt{2\pi\sigma_{jk}^2}}\;\exp\!\left(-\frac{(x_j - \mu_{jk})^2}{2\sigma_{jk}^2}\right)$$

y "entrenar" consiste solo en estimar $\mu_{jk}$ (atributo `theta_`) y $\sigma_{jk}^2$ (atributo `var_`) — la media y la varianza muestrales de cada feature dentro de cada clase — más el prior `class_prior_` (la frecuencia de cada clase). Nota que en la salida `theta_` recupera casi exactamente los centros verdaderos `[-1.8, -1.]` y `[1.8, 1.]` con los que `make_blobs` generó los datos: el modelo generativo *aprende cómo se generaron los datos*. Por el supuesto de normalidad, GaussianNB rinde mejor cuando todas las features son continuas. Un detalle útil para producción y exámenes: `GaussianNB` acepta el parámetro `priors=[...]` para imponer creencias previas sobre las clases — por ejemplo `GaussianNB(priors=[0.25, 0.75])` si sabes que la clase 1 es tres veces más frecuente en el mundo real que en tu muestra de entrenamiento; si no lo especificas, los priors se estiman de los datos.

## 10.4 · Variantes, suavizado de Laplace y por qué funciona

| Variante | Para qué tipo de X | $p(x_j \mid y)$ modelada como | Caso típico |
|---|---|---|---|
| `GaussianNB` | Continuas | Normal$(\mu_{jk}, \sigma^2_{jk})$ — varianza por clase | Medidas físicas, sensores |
| `MultinomialNB` | Conteos / frecuencias | Multinomial sobre conteos | Clasificación de texto (bolsa de palabras) |
| `BernoulliNB` | Binarias (aparece o no) | Bernoulli por feature | Presencia de palabras, flags |

Algunas precisiones de Albon (cap. 18) que completan la tabla. `MultinomialNB` sirve para cualquier dato discreto — su ejemplo: valoraciones de películas de 1 a 5 —, pero su uso estrella es texto representado como *bag of words* o tf-idf. `BernoulliNB` asume features estrictamente binarias (por ejemplo categóricas tras *one-hot encoding*) y es el adecuado cuando la matriz codifica solo presencia/ausencia de cada palabra, no cuántas veces aparece. En las tres variantes puedes fijar el prior a mano (`priors` en GaussianNB, `class_prior` en las otras dos) o dejar que se estime de los datos. Ojo con el matiz en Multinomial/Bernoulli: es `fit_prior=False` lo que fuerza un prior uniforme entre clases; con `fit_prior=True` (el valor por defecto) los priors se estiman de los datos, como confirma la documentación de scikit-learn.

Con conteos aparece el problema de la **probabilidad cero**: si la palabra 'gratis' nunca salió en correos legítimos del entrenamiento, $P(\text{'gratis'} \mid \text{legítimo}) = 0$ y el producto entero se anula por una sola palabra. Es un fallo catastrófico: un solo conteo ausente veta a la clase completa, por abrumadora que sea la evidencia del resto de palabras. El **suavizado de Laplace** suma $\alpha$ (típicamente 1) a cada conteo:

$$\hat{P}(x_j \mid y) = \frac{N_{jy} + \alpha}{N_y + \alpha\,V}$$

donde $N_{jy}$ es el conteo de la palabra $j$ en la clase $y$, $N_y$ el total de palabras de la clase y $V$ el tamaño del vocabulario. Intuición: es como haber visto cada palabra del vocabulario $\alpha$ veces "de regalo" en cada clase (*pseudo-conteos*), de modo que ninguna probabilidad estimada llega a cero exacto. Con $\alpha = 1$ se llama suavizado de Laplace; con $\alpha < 1$, de Lidstone. Una lectura más profunda que conecta con la regularización de la Clase 4: el suavizado equivale a poner un *prior* sobre las frecuencias de palabras y encoge las estimaciones extremas hacia la uniformidad — exactamente el papel que cumplía la penalización L2 sobre los pesos de la regresión. Aquí hay un matiz donde el libro afina a las notas: las notas dicen "típicamente 1", y Albon precisa que `alpha` **es un hiperparámetro que conviene afinar** con las técnicas de selección de modelos (validación cruzada); 1.0 es solo el valor por defecto, y 0.0 desactiva el suavizado por completo.

:::caution[ERROR TÍPICO]
Elegir la variante por inercia en lugar de por el tipo de feature. `GaussianNB` sobre conteos de palabras funciona mal (los conteos no son gaussianos: son no negativos, discretos y asimétricos); `MultinomialNB` sobre features continuas con negativos directamente lanza error. Y poner `alpha=0` "porque ya tengo muchos datos" reintroduce el veto de la probabilidad cero: basta una palabra nueva en test que no apareció en una clase del train.
:::

:::tip[NIVEL EXPERTO]
En la práctica se suman **log-probabilidades** en lugar de multiplicar probabilidades: el producto de cientos de números menores que 1 desborda a 0 en punto flotante (*underflow*); log convierte el producto en suma estable. Y aunque el supuesto de independencia casi nunca es cierto, NB suele clasificar bien: para acertar el argmax basta **ordenar bien las clases**, no calibrar perfectamente las probabilidades. Albon describe el mismo fenómeno desde el otro lado: el *ranking* de probabilidades de NB es válido, pero los valores crudos tienden a pegarse a 0 y 1 — por eso clasifica bien aunque sus probabilidades no sean creíbles (ver calibración en 10.5). Por eso es el baseline clásico de spam: rapidísimo, funciona con pocos datos y maneja miles de features. Huyen (cap. 6) lo lista entre los modelos estándar de clasificación de texto junto a la logística, las RNN y los transformers tipo BERT — y aun con BERT en el horizonte, primero se mide el modelo simple (§8.2). El laboratorio de la Clase 5 pide justamente comparar Gaussiano y Multinomial contra una logística multiclase de sklearn.
:::

## 10.5 · Mini-clasificador de spam (el caso de uso canónico, ejecutado)

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
correos = ["gana dinero gratis ya", "reunión de proyecto mañana",
           "oferta exclusiva gratis premio", "informe de ventas adjunto",
           "premio millonario reclama ya", "agenda de la reunión semanal",
           "dinero rápido oferta limitada", "notas de la clase de máquina"]
es_spam = np.array([1, 0, 1, 0, 1, 0, 1, 0])
vec = CountVectorizer()                       # texto -> matriz de conteos
Xtxt = vec.fit_transform(correos)
print("vocabulario:", len(vec.vocabulary_), "palabras | matriz:", Xtxt.shape)

nb_txt = MultinomialNB(alpha=1.0).fit(Xtxt, es_spam)   # alpha = Laplace
nuevos = ["reclama tu premio gratis", "minuta de la reunión de mañana"]
probs = nb_txt.predict_proba(vec.transform(nuevos))
for c, p in zip(nuevos, probs):
    print(f"  p(spam | '{c}') = {p[1]:.3f}")
```

**Salida**

```text
vocabulario: 24 palabras | matriz: (8, 24)
  p(spam | 'reclama tu premio gratis') = 0.957
  p(spam | 'minuta de la reunión de mañana') = 0.002
```

Merece la pena desmenuzar la pieza de *feature engineering* que hace posible todo esto: el modelo **bag of words** que implementa `CountVectorizer` (Albon, cap. 6). Crea una feature por cada palabra única del corpus, y cada documento se convierte en el vector de conteos de sus palabras — perdiendo el orden por completo ("bolsa" de palabras), lo cual encaja a la perfección con el supuesto de independencia de NB, que tampoco mira el orden. Como la mayoría de las palabras no aparece en la mayoría de los documentos, la matriz resultante está llena de ceros, y `CountVectorizer` devuelve por defecto una **matriz dispersa** (*sparse*) que solo almacena los valores no nulos — la razón de que esto escale a vocabularios de cientos de miles de palabras sin reventar la memoria. Tres parámetros que conviene conocer para el laboratorio:

- `ngram_range=(1, 2)`: además de palabras sueltas usa pares consecutivos (*2-grams*), recuperando algo del orden que la bolsa pierde ("oferta limitada" como feature propia).
- `stop_words`: elimina palabras vacías de poca información ("de", "la", "ya") con una lista incorporada o una propia.
- `vocabulary=[...]`: restringe las features a una lista cerrada de términos de interés.

Una mejora habitual sobre los conteos crudos es **tf-idf** (*term frequency–inverse document frequency*), que pondera cada palabra por lo informativa que es: cuanto más aparece en *este* documento (tf), más importante para él; cuanto más aparece en *todos* los documentos (df), menos distingue a ninguno. En scikit-learn:

$$\text{tf-idf}(t, d) = tf(t, d) \times idf(t), \qquad idf(t) = \log\frac{1 + n_d}{1 + df(t)} + 1$$

donde $n_d$ es el número de documentos y $df(t)$ en cuántos aparece el término $t$; los vectores resultantes se normalizan con la norma euclídea (L2).

```python
# Código adicional: tf-idf como alternativa a los conteos crudos (Albon, cap. 6)
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()
Xtfidf = tfidf.fit_transform(correos)        # misma forma (8, 24), valores ponderados
nb_tfidf = MultinomialNB(alpha=1.0).fit(Xtfidf, es_spam)
print(nb_tfidf.predict_proba(tfidf.transform(nuevos))[:, 1].round(3))
```

**Salida**

```text
[0.734 0.212]
```

La decisión es la misma que con conteos crudos — el primer correo es spam, el segundo no —, aunque las probabilidades salen menos extremas que los 0.957 y 0.002 de antes.

(Estrictamente, `MultinomialNB` está derivado para conteos enteros, pero en la práctica funciona bien con pesos tf-idf fraccionarios — Albon menciona ambas representaciones como entradas habituales del multinomial.)

:::caution[ERROR TÍPICO]
`fit_transform` solo sobre el train, `transform` sobre lo nuevo — es la receta de §5 aplicada al vectorizador. Corolario: una palabra de test que no esté en el vocabulario del train simplemente se ignora, otra razón por la que el suavizado y un corpus representativo importan.
:::

Fíjate también en los valores de la salida: 0.957 y 0.002, casi en los extremos. No es casualidad: las probabilidades crudas de `predict_proba` en Naive Bayes **no están calibradas** — al multiplicar evidencias correlacionadas como si fueran independientes, NB "cuenta la misma evidencia varias veces" y exagera su confianza, de modo que el ranking entre clases es válido pero los valores saturan cerca de 0 y 1 (Albon, cap. 18). Si las probabilidades van a usarse para decisiones con umbral o para comunicar riesgo, calíbralas con `CalibratedClassifierCV` (tratamiento completo y código en §9.3).

:::tip[NIVEL EXPERTO]
`CalibratedClassifierCV` ofrece dos métodos de calibración: la **sigmoide de Platt** (`method='sigmoid'`, la de 9.3) y la **regresión isotónica** (`method='isotonic'`, no paramétrica: solo exige monotonicidad). La isotónica es más flexible pero, justamente por no asumir forma, **sobreajusta con muestras pequeñas** (~100 observaciones o menos); con pocos datos usa la sigmoide, aconseja Albon. Esto conecta directamente con las curvas de calibración de la Clase 3: NB es el ejemplo de libro de modelo con buen ranking (buena ROC-AUC) y mala calibración.
:::

## 10.6 · Por qué se trabaja en log-espacio (demostración del underflow)

```python
p_palabra = 0.01
producto_directo = p_palabra ** 400            # 400 palabras 'raras'
suma_de_logs = 400 * np.log(p_palabra)
print("producto directo :", producto_directo, " <- ¡underflow a 0.0!")
print("suma de logs     :", round(suma_de_logs, 1), " <- finito y comparable")
print("por eso sklearn expone .predict_log_proba además de .predict_proba")
```

**Salida**

```text
producto directo : 0.0  <- ¡underflow a 0.0!
suma de logs     : -1842.1  <- finito y comparable
por eso sklearn expone .predict_log_proba además de .predict_proba
```

La justificación matemática es una sola línea: como el logaritmo es estrictamente creciente, no cambia dónde está el máximo, así que

$$\hat{y} = \arg\max_y \left[\, \log P(y) + \sum_{j=1}^{m} \log P(x_j \mid y) \,\right]$$

da exactamente la misma clase que la versión multiplicativa, pero con números del orden de $-10^3$ en lugar de $10^{-800}$ — perfectamente representables en `float64`, cuyo número positivo más pequeño ronda $10^{-308}$: el producto directo de 400 factores de 0.01 ($10^{-800}$) está cientos de órdenes de magnitud por debajo y colapsa a 0.0. Por eso la implementación interna de sklearn trabaja siempre en log-espacio (y para recuperar probabilidades normalizadas sin desbordar usa el truco *log-sum-exp* sobre los log-numeradores).

Y para interiorizar que "entrenar NB = contar", se puede construir la tabla de verosimilitudes a mano con la herramienta de conteo cruzado de pandas, `pd.crosstab`, que calcula frecuencias de grupo en una línea (McKinney, cap. 10):

```python
# Código adicional: el "entrenamiento" de NB es literalmente una tabla de frecuencias
# (conteo cruzado con pandas — McKinney, cap. 10)
import pandas as pd

df = pd.DataFrame({
    "clase":           ["spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham"],
    "contiene_gratis": ["sí",   "no",  "sí",   "no",  "no",   "no",  "no",   "no"],
})  # los 8 correos del mini-clasificador, en el mismo orden
print(pd.crosstab(df.clase, df.contiene_gratis, normalize="index"))
```

**Salida**

```text
contiene_gratis   no   sí
clase
ham              1.0  0.0
spam             0.5  0.5
```

Cada fila es una distribución condicional estimada: $\hat P(\text{'gratis'} \mid \text{spam}) = 0.5$ y $\hat P(\text{'gratis'} \mid \text{ham}) = 0.0$ — y ahí está, a la vista, el problema de la probabilidad cero de 10.4 que el suavizado de Laplace corrige sumando pseudo-conteos a cada celda. No hay gradientes, no hay iteraciones, no hay tasa de aprendizaje: el "modelo" es esta tabla más el prior.

:::note[CONCEPTO CLAVE]
Resumen mental de Naive Bayes: **contar + Bayes + independencia**. El entrenamiento es literalmente contar frecuencias (una pasada por los datos, sin gradiente ni iteraciones): por eso es el modelo más rápido del curso y un baseline obligatorio antes de cualquier red para texto — «empieza simple» (§8.2) hecho algoritmo.
:::

:::note[PRACTÍCALO]
Ejercicio. $P(\text{spam}) = 0.3$, $P(\text{'gratis'} \mid \text{spam}) = 0.2$, $P(\text{'gratis'} \mid \text{no spam}) = 0.01$. Llega un correo que contiene 'gratis': ¿$P(\text{spam} \mid \text{'gratis'})$?

<details>
<summary>Ver solución</summary>

**Solución:** Numeradores: spam $0.2 \cdot 0.3 = 0.06$; no spam $0.01 \cdot 0.7 = 0.007$. Posterior $= 0.06 / (0.06 + 0.007) \approx 0.896$. La evidencia (denominador) solo normaliza — por eso al comparar clases se puede ignorar.
*Extensión recomendada:* repite el cálculo en log-espacio ($\ln 0.06 \approx -2.81$ vs $\ln 0.007 \approx -4.96$; gana spam por el mismo margen) y observa que la decisión es idéntica — es exactamente lo que hace sklearn por dentro.

</details>
:::

## Aplicaciones reales

*Síntesis de Huyen (cap. 6) y Albon (cap. 18).*

- **Filtrado de spam**: el caso canónico desde los años 90. NB maneja vocabularios de decenas de miles de palabras, se entrena en segundos y se actualiza barato cuando llega correo nuevo etiquetado — crítico en un dominio donde los spammers cambian de táctica continuamente.
- **Clasificación de texto en general**: detección de tweets tóxicos, análisis de sentimiento, enrutado de tickets de soporte, clasificación de noticias por tema. Huyen lista NB entre los modelos estándar para clasificación de texto junto a la logística, las RNN y los transformers.
- **Baseline de sistemas de ML en producción**: un baseline "honesto", casi gratis de entrenar — si BERT solo le saca dos puntos de F1, esa diferencia tiene que pagar el coste de servir BERT (§8.2).
- **Diagnóstico médico de cribado**: los priors explícitos encajan con las prevalencias de enfermedades, y el razonamiento bayesiano (prevalencia × verosimilitud de los síntomas) es exactamente cómo se enseña a interpretar tests diagnósticos. Las probabilidades, eso sí, deben calibrarse antes de comunicarse (§9.3).
- **Sistemas con restricciones duras de latencia o memoria**: predicción en NB es una suma de logaritmos precalculados — apto para dispositivos embebidos o para puntuar millones de documentos por segundo.
- **Datasets pequeños**: con pocas decenas o cientos de ejemplos etiquetados, los supuestos fuertes de NB son una ventaja, no un lastre — la zona de la curva de aprendizaje donde el modelo simple gana (ver §4).

## Errores comunes y malinterpretaciones

*Síntesis de Albon (cap. 18).*

1. **Creerse las probabilidades crudas de `predict_proba`**. El ranking es válido; los valores, no — tienden a saturar cerca de 0 y 1. Si necesitas probabilidades de verdad, calibra con `CalibratedClassifierCV` (§9.3).
2. **"El supuesto de independencia es falso, así que el modelo no sirve"**. Falso el supuesto, útil el modelo: para clasificar bien basta ordenar bien las clases. La violación del supuesto degrada la *calibración* mucho antes que la *clasificación*.
3. **Desactivar el suavizado (`alpha=0`)**. Una sola palabra no vista en una clase del train veta esa clase por completo en test. Y el extremo opuesto también es error: tratar `alpha=1` como ley en vez de hiperparámetro a afinar.
4. **Variante equivocada para el tipo de feature**: GaussianNB sobre conteos, MultinomialNB sobre continuas, BernoulliNB sobre frecuencias no binarizadas. La elección de la distribución de verosimilitud es parte del diseño del modelo.
5. **Confundir $P(A \mid B)$ con $P(B \mid A)$** (la "falacia del fiscal"): $P(\text{'gratis'} \mid \text{spam}) = 0.2$ no es $P(\text{spam} \mid \text{'gratis'})$; para invertir la condicional hacen falta el prior y la evidencia — esa inversión es todo el contenido del teorema.
6. **Ignorar el prior cuando las clases están desbalanceadas**: con 1% de spam, una verosimilitud alta puede no bastar para superar el prior de 0.99 de la clase mayoritaria. Si la distribución de clases del train no refleja la real, fija el prior a mano (`priors` / `class_prior`).
7. **Comparar productos de probabilidades en lugar de sumas de logs en implementaciones propias**: con más de unas decenas de features, el underflow convierte todos los numeradores en 0.0 y el argmax en una lotería.

## Conexiones con otros temas

- **Regresión logística (sección 9, Clase 3)**: su contraparte discriminativa. Misma forma sigmoide del posterior bajo supuestos gaussianos; la diferencia es qué se estima y con qué supuestos. El laboratorio de la Clase 5 las enfrenta directamente.
- **Métricas y calibración (Clase 3, sección 6)**: NB es el ejemplo perfecto de modelo con buena ROC-AUC (ranking) y mala calibración — las curvas de calibración y `CalibratedClassifierCV` (§9.3) cierran ese círculo.
- **Regularización (Clase 4)**: el suavizado de Laplace es a las frecuencias lo que L2 es a los pesos — un prior que encoge estimaciones extremas y compra generalización a cambio de sesgo.
- **Baselines y desarrollo de modelos**: NB encarna el «empieza simple» (§8.2); la curva de aprendizaje (§4) dice cuándo saltar a un modelo más capaz.
- **Feature engineering de texto (Albon, cap. 6)**: bag of words, n-grams, stop words y tf-idf son la antesala de los embeddings y transformers que llegarán más adelante en el máster — la progresión histórica completa de la representación de texto.
- **LDA/QDA y modelos generativos**: el "modelo generativo gaussiano" de las diapositivas con covarianza compartida es exactamente LDA; relajar el supuesto de independencia manteniendo gaussianas por clase lleva de GaussianNB a QDA. Y la idea de "aprender $p(x \mid y)$ para poder generar" es la semilla conceptual de los modelos generativos modernos.
- **pandas y agregaciones (McKinney, cap. 10)**: `pd.crosstab` y `groupby` son la maquinaria con la que un Data Analyst ya sabe construir las tablas de frecuencias condicionales que NB usa como parámetros — el puente perfecto del perfil analista al de ML engineer.

## Ideas clave para recordar

*Síntesis de Albon (cap. 18) y Huyen (cap. 6).*

- El teorema de Bayes invierte la condicional: posterior $\propto$ verosimilitud $\times$ prior; la evidencia solo normaliza y se ignora al comparar clases (regla MAP).
- Generativo aprende $p(x|y)$ y $p(y)$ (y puede generar datos); discriminativo aprende $p(y|x)$ directo (solo la frontera). NB es generativo; la logística, discriminativa.
- El supuesto *naive* — independencia condicional dada la clase — reduce los parámetros de exponenciales ($2^m$) a lineales ($m$) y hace estimable el modelo con pocos datos.
- Tres variantes según la verosimilitud: Gaussian (continuas), Multinomial (conteos/texto), Bernoulli (binarias). Elegir la distribución es elegir el modelo.
- Suavizado de Laplace: pseudo-conteos $\alpha$ que eliminan las probabilidades cero; `alpha` es un hiperparámetro a afinar, no una constante sagrada.
- Siempre log-espacio: el producto de cientos de probabilidades hace underflow; la suma de logs es estable y preserva el argmax.
- Las probabilidades de NB ordenan bien pero saturan: calibrar con `CalibratedClassifierCV` (sigmoide con pocos datos, isotónica con muchos — §9.3) antes de usarlas como probabilidades reales.
- Entrenar NB = contar frecuencias en una pasada: el baseline obligatorio de texto y la encarnación de «empieza simple» (§8.2).

## Preguntas de estudio

1. **Deriva el teorema de Bayes a partir de la definición de probabilidad condicional.** *De $P(A|B) = P(A \cap B)/P(B)$ y $P(B|A) = P(A \cap B)/P(A)$ se despeja $P(A \cap B) = P(B|A)P(A)$ y se sustituye: $P(A|B) = P(B|A)P(A)/P(B)$.*
2. **¿Por qué se puede ignorar la evidencia $P(B)$ al clasificar, pero no al reportar una probabilidad?** *Porque es constante entre clases: no altera el argmax. Pero sin ella los numeradores no suman 1, así que para obtener probabilidades posteriores hay que normalizar dividiendo por la evidencia.*
3. **Explica la diferencia entre un modelo generativo y uno discriminativo, con un ejemplo de cada uno.** *El generativo aprende $p(x|y)$ y $p(y)$ — cómo se generan los datos de cada clase — y clasifica vía Bayes (Naive Bayes); el discriminativo aprende $p(y|x)$ directamente, solo la frontera (regresión logística). Solo el generativo puede producir datos sintéticos.*
4. **¿Qué afirma exactamente el supuesto "naive" y qué gana el modelo al asumirlo?** *Que las features son independientes entre sí condicionadas a la clase: $p(x_1,\dots,x_m|y) = \prod_j p(x_j|y)$. Reduce los parámetros de exponenciales a lineales en $m$, haciendo el modelo estimable con pocos datos.*
5. **Si el supuesto de independencia casi nunca es cierto, ¿por qué NB clasifica bien igualmente?** *Porque clasificar solo requiere ordenar bien los posteriores entre clases (acertar el argmax), no estimarlos con precisión. La violación del supuesto distorsiona los valores (probabilidades sobreconfiadas) mucho antes que el orden.*
6. **¿Qué problema resuelve el suavizado de Laplace y cómo? Escribe la fórmula.** *El problema de la probabilidad cero: una palabra nunca vista en una clase anula el producto entero. Suma $\alpha$ pseudo-conteos a cada celda: $\hat P(x_j|y) = (N_{jy} + \alpha)/(N_y + \alpha V)$, con $V$ el tamaño del vocabulario.*
7. **¿Por qué las implementaciones reales suman log-probabilidades en lugar de multiplicar probabilidades?** *El producto de cientos de factores menores que 1 cae por debajo del mínimo representable en float64 (underflow a 0.0). El logaritmo, por ser estrictamente creciente, convierte el producto en suma estable sin cambiar el argmax.*
8. **¿Cuándo usarías GaussianNB, MultinomialNB y BernoulliNB?** *GaussianNB con features continuas (asume normal por clase y feature); MultinomialNB con conteos o frecuencias (texto en bag of words / tf-idf); BernoulliNB con features binarias de presencia/ausencia.*
9. **Las probabilidades de `predict_proba` de un NB salen 0.999 y 0.001. ¿Te las crees? ¿Qué harías si las necesitas?** *No: las probabilidades crudas de NB no están calibradas y saturan hacia los extremos, aunque el ranking sea válido. Se calibran con `CalibratedClassifierCV` — sigmoide de Platt con muestras pequeñas, isotónica con muestras grandes (§9.3).*
10. **Un correo contiene 'premio'. $P(\text{spam}) = 0.4$, $P(\text{'premio'}|\text{spam}) = 0.25$, $P(\text{'premio'}|\text{no spam}) = 0.05$. ¿$P(\text{spam}|\text{'premio'})$?** *Numeradores: $0.25 \cdot 0.4 = 0.10$ y $0.05 \cdot 0.6 = 0.03$. Posterior $= 0.10/(0.10+0.03) \approx 0.769$.*
