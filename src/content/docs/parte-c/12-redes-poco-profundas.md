---
title: "12 · Redes neuronales poco profundas (Clase 7)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 7 del curso · 6 figuras · 2 ejercicios"
---


Una neurona (McCulloch–Pitts, 1943: entradas ponderadas → suma → activación) es una logística. Una red apila capas de neuronas: cada capa $l$ aplica una transformación lineal y una activación, con la notación de las diapositivas:

$$z^{[l]} = W^{[l]\top} a^{[l-1]} + b^{[l]} \qquad a^{[l]} = g\!\left(z^{[l]}\right)$$

donde $a^{[0]} = x$ (la entrada), $W^{[l]}$ y $b^{[l]}$ son los pesos y sesgos de la capa $l$, y $g$ es la función de activación. Merece la pena desmenuzar la anatomía de una sola unidad, porque toda la red es esto repetido: la unidad recibe una o más entradas, multiplica cada entrada por un parámetro (su *peso*), suma las entradas ponderadas junto con un valor de sesgo (*bias*), pasa el resultado por una función de activación y envía la salida a las unidades de la capa siguiente (Albon, cap. 20). A estas redes se las llama *feedforward* (o perceptrón multicapa, MLP) porque los valores de las features fluyen solo "hacia adelante": de la capa de entrada — una unidad por feature —, a través de las capas ocultas — que transforman sucesivamente la representación —, hasta la capa de salida — que traduce la última representación a algo útil para la tarea. Cuando las capas ocultas se cuentan por decenas o cientos hablamos de redes "profundas", y su aplicación es el *deep learning*; en esta clase nos quedamos en redes *poco profundas* (1–2 capas ocultas), que ya bastan para romper la barrera de la linealidad.

:::note[DE LAS DIAPOSITIVAS]
¿Por qué activaciones no lineales? «Para realizar cosas interesantes, la red debe incluir activaciones no lineales — por ejemplo, para resolver el problema XOR». Si $g$ es lineal, componer capas sigue dando una función lineal (un perceptrón disfrazado) y XOR — que no es linealmente separable — queda imposible. La visión geométrica del video de clase: la red aplica series de transformaciones geométricas de tensores que doblan el espacio hasta que las clases quedan separables por un hiperplano.
:::

La prueba algebraica del primer punto cabe en una línea y es pregunta de examen clásica: si $g(z) = z$, entonces $a^{[2]} = W^{[2]\top}(W^{[1]\top}x + b^{[1]}) + b^{[2]} = \underbrace{(W^{[2]\top}W^{[1]\top})}_{W'}x + \underbrace{(W^{[2]\top}b^{[1]} + b^{[2]})}_{b'}$ — una única transformación lineal $W'x + b'$, por muchas capas que apiles. La no linealidad de $g$ es lo único que impide ese colapso.

Las cuatro activaciones que dibuja el código siguiente son las protagonistas del curso. Sus fórmulas y rangos:

$$\sigma(z) = \frac{1}{1+e^{-z}} \in (0,1) \qquad \tanh(z) = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}} \in (-1,1)$$

$$\text{ReLU}(z) = \max(0, z) \qquad \text{Leaky ReLU}(z) = \max(\alpha z,\, z),\ \alpha \approx 0.01\text{–}0.1$$

```python
fig, ax = plt.subplots(figsize=(7.2, 3.0))
z = np.linspace(-4, 4, 300)
ax.plot(z, 1/(1+np.exp(-z)), color=AZUL, lw=2, label="sigmoide")
ax.plot(z, np.tanh(z), color=MORADO, lw=2, label="tanh")
ax.plot(z, np.maximum(0, z), color=VERDE, lw=2, label="ReLU")
ax.plot(z, np.where(z > 0, z, 0.1*z), color=NARANJA, lw=1.6, ls="--", label="Leaky ReLU")
ax.set(title="Funciones de activación", xlabel="z", ylabel="g(z)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
```

![Funciones de activación](../../../assets/figuras/fig_p061_1.png)

*Figura 12.1 — Las cuatro activaciones del curso sobre el mismo eje: la sigmoide comprimida en (0,1), la tanh centrada en cero con rango (−1,1), la ReLU que es 0 a la izquierda y la identidad a la derecha, y la Leaky ReLU (discontinua) que deja pasar una pequeña pendiente en la zona negativa. Nótese cómo sigmoide y tanh se aplanan (saturan) en las colas mientras ReLU crece sin límite para z>0.*

Cómo leer la figura: la **sigmoide** comprime todo a $(0,1)$ — útil como salida-probabilidad, problemática como activación oculta porque *se satura*: para $|z|$ grande la curva es casi plana y su derivada casi cero (lo cuantificamos en 12.4). La **tanh** es una sigmoide reescalada y centrada en cero — sus salidas tienen media ≈ 0, lo que facilita el aprendizaje de las capas siguientes, pero satura igual. La **ReLU** es trivialmente barata de calcular (un `max`), no satura para $z>0$ y es hoy la opción por defecto en capas ocultas; su talón de Aquiles son las neuronas "muertas" — unidades cuyo $z$ es siempre negativo y que por tanto emiten 0 y reciben gradiente 0 para siempre. La **Leaky ReLU** las rescata dejando pasar una pequeña pendiente $\alpha$ en la zona negativa.

:::note[DE LAS DIAPOSITIVAS]
Capa de salida según el problema (tal cual la diapositiva): regresión → una única unidad con el valor a predecir (activación lineal); clasificación binaria → una unidad con activación logística; multiclase → activación softmax (una probabilidad por clase). La capa de salida la dicta el problema; las ocultas, tú.
:::

Albon completa la receta de la diapositiva con la pieza que falta: cada capa de salida lleva *su* función de pérdida emparejada. La tabla completa, que conviene memorizar porque es la primera decisión de diseño de cualquier red:

| Problema | Capa de salida | Activación | Pérdida (loss) |
|---|---|---|---|
| Regresión | 1 unidad | Ninguna (lineal/identidad) | MSE |
| Clasificación binaria | 1 unidad | Sigmoide | Binary cross-entropy |
| Clasificación multiclase | $k$ unidades (una por clase) | Softmax | Categorical cross-entropy |

La **softmax** generaliza la sigmoide a $k$ clases: $\text{softmax}(z)_k = e^{z_k} / \sum_j e^{z_j}$ devuelve $k$ valores positivos que suman 1 — una distribución de probabilidad sobre las clases. Y las **cross-entropy** son la generalización del costo logístico que ya conoces:

$$J_{\text{bin}} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right] \qquad J_{\text{cat}} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} y_{ik}\log\hat{y}_{ik}$$

Para usar la categorical cross-entropy el target debe ir *one-hot encoded* — una matriz con un 1 en la columna de la clase verdadera — exactamente como hace Albon con `to_categorical` antes de entrenar su clasificador de 46 clases.

:::note[CONCEPTO CLAVE]
Antes de que ningún dato entre a la red: **estandariza las features**. Los parámetros se inicializan como números aleatorios pequeños, y las redes se comportan mal cuando los valores de las features son mucho mayores que los de los parámetros; además, como las features se *combinan* dentro de cada unidad ($\sum w_j x_j$), una feature con escala mil veces mayor domina la suma. Es práctica obligada (salvo excepciones como features todas binarias) llevar cada feature a media 0 y desviación 1 con `StandardScaler`. Fíjate en que el código de 12.1 lo hace antes de entrenar: no es decorativo.
:::

## 12.1 · Backpropagation en una idea

Entrenar la red es el mismo plan de Adaline — minimizar un costo diferenciable con gradiente — solo que ahora $\theta$ son todos los $W$ y $b$ de todas las capas. **Backpropagation es la regla de la cadena organizada**: el paso *forward* calcula activaciones capa a capa y guarda los valores intermedios; el paso *backward* propaga el error desde la salida hacia atrás, reutilizando esos valores para obtener $\partial J/\partial W$ de cada capa al costo de una sola pasada extra. Luego, cada parámetro da su paso de gradiente.

Vale la pena escribir la "idea" con símbolos, porque el algoritmo entero son tres ecuaciones. Define el *error de la capa* $\delta^{[l]} \equiv \partial J / \partial z^{[l]}$ (cuánto cambiaría el costo si movieras la pre-activación de esa capa). Entonces:

1. **Arranque en la salida** — el error de la última capa combina la derivada del costo con la de la activación de salida:
$$\delta^{[L]} = \frac{\partial J}{\partial a^{[L]}} \odot g'\!\left(z^{[L]}\right)$$
2. **Recurrencia hacia atrás** — el error de una capa es el de la siguiente, devuelto a través de los pesos y filtrado por la derivada de la activación local:
$$\delta^{[l]} = \left(W^{[l+1]}\,\delta^{[l+1]}\right) \odot g'\!\left(z^{[l]}\right)$$
3. **Gradientes de los parámetros** — cada gradiente es "error de la capa × activación que entró":
$$\frac{\partial J}{\partial W^{[l]}} = a^{[l-1]}\,\delta^{[l]\top} \qquad \frac{\partial J}{\partial b^{[l]}} = \delta^{[l]}$$

($\odot$ es el producto elemento a elemento.) Esto es literalmente la regla de la cadena: el costo depende de $W^{[l]}$ *a través de* todas las capas posteriores, y la recurrencia del paso 2 va acumulando esos jacobianos de uno en uno, reutilizando el $\delta^{[l+1]}$ ya calculado en vez de recomputar la cadena entera para cada parámetro. Por eso el costo computacional del backward es del mismo orden que el del forward — una red con millones de parámetros obtiene *todos* sus gradientes por el precio de ~2 pasadas — y por eso guardar los valores intermedios ($z^{[l]}$, $a^{[l]}$) en el forward no es opcional: el backward los necesita. En 12.3 verás estas tres ecuaciones convertidas en seis líneas de NumPy, línea por línea.

El ciclo de entrenamiento completo, con el vocabulario que usarás en cualquier librería (Albon, cap. 20): se toma un **batch** (lote) de observaciones, se hace forward, se mide la pérdida, se hace backward, y el optimizador actualiza los parámetros; cuando *todas* las observaciones del set de entrenamiento han pasado por la red una vez, se ha completado una **época** (epoch), y el entrenamiento típico consiste en muchas épocas. El tamaño del batch interpola entre dos extremos que ya conoces de las clases de gradiente: `batch_size = n` es el descenso de gradiente *batch* clásico (gradiente exacto, paso caro), `batch_size = 1` es el SGD puro (pasos ruidosos y baratos), y los valores intermedios (32–256, típicamente) son el *mini-batch* estándar que combina estabilidad estadística con eficiencia vectorizada. Cada época hace $\lceil n/\text{batch\_size}\rceil$ actualizaciones de parámetros.

```python
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
Xm, ym = make_moons(n_samples=420, noise=0.24, random_state=SEMILLA)
Xm = StandardScaler().fit_transform(Xm)
lin = LogisticRegression().fit(Xm, ym)
red = MLPClassifier(hidden_layer_sizes=(12,), activation="relu", alpha=1e-3,
                    learning_rate_init=0.05, max_iter=900,
                    random_state=SEMILLA).fit(Xm, ym)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
frontera_decision(lin, Xm, ym, ax=axes[0],
                  titulo=f"Logística (lineal) · acc={lin.score(Xm, ym):.2f}")
frontera_decision(red, Xm, ym, ax=axes[1],
                  titulo=f"Red 1 capa oculta (12 ReLU) · acc={red.score(Xm, ym):.2f}")
plt.tight_layout(); plt.show()
```

![Frontera lineal vs. red de una capa oculta en las dos lunas](../../../assets/figuras/fig_p062.png)

*Figura 12.2 — Fronteras de decisión sobre el dataset de las dos lunas: la regresión logística (izquierda, acc=0.86) solo puede trazar una recta y corta mal la zona donde las lunas se entrelazan; la red con una capa oculta de 12 ReLU (derecha, acc=0.93) dobla la frontera alrededor de las lunas.*

La comparación visual es el argumento completo de la clase en una figura: la logística solo puede trazar una recta y deja mal clasificada la zona donde las dos lunas se entrelazan; la red de una sola capa oculta dobla la frontera alrededor de las lunas. Cada una de las 12 neuronas ReLU define un semiplano "activo"; la capa de salida combina esos 12 semiplanos en una frontera curva a trozos. Más neuronas = más trozos = fronteras más flexibles (y más riesgo de overfitting, como siempre).

Para que veas el mismo modelo en el vocabulario que usarás fuera de scikit-learn, así se escribe y entrena el equivalente en Keras — definir arquitectura, *compilar* (elegir pérdida, optimizador y métricas) y *ajustar*. Los bloques «Código adicional» de Keras de esta sección y la siguiente son esquemas ilustrativos: `X_entrena`/`y_entrena`/`X_test`/`y_test` representan tu split de entrenamiento/test y `n_features` el número de columnas; ejecutarlos requiere `pip install keras tensorflow`, fuera del entorno base del libro:

```python
# Código adicional: la misma idea en Keras (Albon, cap. 20)
from keras import models, layers

red_keras = models.Sequential()
red_keras.add(layers.Dense(units=16, activation="relu", input_shape=(10,)))  # oculta 1
red_keras.add(layers.Dense(units=16, activation="relu"))                     # oculta 2
red_keras.add(layers.Dense(units=1, activation="sigmoid"))                   # salida binaria

red_keras.compile(loss="binary_crossentropy",   # pérdida acorde al problema
                  optimizer="rmsprop",          # estrategia para 'caminar' la pérdida
                  metrics=["accuracy"])         # métrica para humanos

historia = red_keras.fit(X_entrena, y_entrena,
                         epochs=15,             # pasadas completas por los datos
                         batch_size=100,        # observaciones por actualización
                         validation_data=(X_test, y_test))  # para vigilar overfitting
```

Detalles que importan, según Albon: `Sequential` apila capas densas (*fully connected*: cada unidad conectada a todas las de la capa siguiente); la primera capa declara `input_shape` (la capa de entrada no se "añade", se infiere y no tiene parámetros que aprender); y a diferencia de scikit-learn, `fit` no devuelve solo el modelo entrenado sino un objeto `History` con la pérdida y las métricas de *cada época* — la materia prima de las curvas de diagnóstico de 12.2.

:::tip[NIVEL EXPERTO]
¿Por qué los pesos se inicializan como números aleatorios pequeños (gaussianos o uniformes) y no en cero? Por **simetría**: si todas las neuronas de una capa empiezan idénticas, reciben gradientes idénticos y se actualizan idénticas — la capa entera colapsa a una sola neurona repetida, para siempre. La aleatoriedad rompe la simetría; "pequeños" evita arrancar en la zona saturada de sigmoide/tanh. La Clase 8 refina esto con inicializaciones que calibran la varianza según el tamaño de la capa (Xavier/Glorot para tanh, He para ReLU) justamente para que ni las activaciones ni los gradientes se desvanezcan o exploten al atravesar muchas capas (se desarrolla en la sección 13). Corolario práctico: dos entrenamientos con semillas distintas dan redes distintas; fija siempre la semilla — inicialización, dropout y barajado de datos son todos aleatorios — o no podrás saber si una mejora vino de tu cambio o del azar (Huyen, cap. 6).
:::

## 12.2 · Tasa de aprendizaje y regularización en redes

```python
fig, ax = plt.subplots(figsize=(7.0, 3.0))
for lr, color in [(0.5, ROJO), (0.05, AZUL), (0.005, GRIS)]:
    r = MLPClassifier(hidden_layer_sizes=(12,), learning_rate_init=lr,
                      max_iter=300, random_state=SEMILLA).fit(Xm, ym)
    ax.plot(r.loss_curve_, color=color, lw=1.7, label=f"η = {lr}")
ax.set(title="Curvas de pérdida según la tasa de aprendizaje",
       xlabel="época", ylabel="pérdida"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
print("η grande: baja rápido pero fluctúa (o diverge); η chico: estable pero lentísimo.")
```

**Salida**

```text
η grande: baja rápido pero fluctúa (o diverge); η chico: estable pero lentísimo.
```

![Curvas de pérdida con tres tasas de aprendizaje](../../../assets/figuras/fig_p063.png)

*Figura 12.3 — Curvas de pérdida de la misma red con tres tasas de aprendizaje: η=0.5 (rojo) baja rápido pero oscila violentamente; η=0.05 (azul) desciende rápido y estable; η=0.005 (gris) es estable pero tras 300 épocas aún no alcanza la pérdida que las otras logran en 50.*

:::note[DE LAS DIAPOSITIVAS]
Dos recetas de la Clase 7: (1) Reducir la tasa de aprendizaje durante el proceso «reduce las fluctuaciones aleatorias de los gradientes de cada época… se llega a mejores errores más pronto», a costa de velocidad de convergencia (Hinton). (2) Regularización L2 en redes: penalizar $W$ empuja a «$Z$ más pequeños en las capas, más peso al bias, la activación se limita» — la red queda más cerca de su zona lineal, es decir, más simple. La clase cierra anunciando RMSProp y ADAM, que la sección 13 desarrolla.
:::

La curva de pérdida del código anterior es solo media historia: está calculada sobre el *train*. La herramienta de diagnóstico completa — la receta 20.7 de Albon — dibuja **las dos curvas a la vez**, train y validación, época a época, usando el objeto `History` de Keras:

```python
# Código adicional: visualizar el historial de entrenamiento (Albon, cap. 20)
perdida_train = historia.history["loss"]
perdida_val   = historia.history["val_loss"]
epocas = range(1, len(perdida_train) + 1)

plt.plot(epocas, perdida_train, "r--", label="Pérdida train")
plt.plot(epocas, perdida_val, "b-", label="Pérdida validación")
plt.xlabel("Época"); plt.ylabel("Pérdida"); plt.legend(); plt.show()
```

Cómo leerla (Albon, cap. 20): al principio ambas pérdidas bajan — la red está aprendiendo patrones generales. Pero en algún punto la red empieza a "memorizar" el train: la pérdida de train sigue bajando mientras la de validación **toca fondo y empieza a subir**. Ese mínimo de la curva de validación es el *sweet spot* — en el ejemplo de Albon con reseñas de IMDB ocurre hacia la época 5 —, y todo lo que entrenes más allá es overfitting puro. Esta lectura te da el panel de diagnóstico de las redes:

| Síntoma en las curvas | Diagnóstico | Acción |
|---|---|---|
| Ambas pérdidas altas y planas | Subajuste / η demasiado pequeño | Más capacidad, más épocas, sube η |
| Pérdida oscila violentamente o sube | η demasiado grande (diverge) | Baja η o usa decaimiento |
| Train baja, validación sube | Overfitting (pasaste el sweet spot) | Early stopping, dropout, L2, más datos |
| Ambas bajan y siguen bajando | Aún hay margen | Sigue entrenando |
| Train no llega a ~0 ni con datos diminutos | Bug en la implementación | Depura antes de tunear (Huyen, cap. 6) |

De esa lectura nace la tercera arma anti-overfitting (además del L2 de la diapositiva y del dropout): **early stopping** — dejar de entrenar cuando la pérdida de validación deja de mejorar, que es de los métodos más comunes y efectivos contra el sobreajuste en redes. En Keras se implementa como *callback*:

```python
# Código adicional: early stopping + guardar el mejor modelo (Albon, cap. 20)
from keras.callbacks import EarlyStopping, ModelCheckpoint

callbacks = [EarlyStopping(monitor="val_loss", patience=2),
             ModelCheckpoint(filepath="mejor_modelo.h5",
                             monitor="val_loss", save_best_only=True)]

historia = red_keras.fit(X_entrena, y_entrena,
                         epochs=20, callbacks=callbacks,
                         batch_size=100,
                         validation_data=(X_test, y_test))
```

El matiz de `patience=2` es importante, advierte Albon: tolera 2 épocas sin mejora antes de cortar — para no abortar por una fluctuación —, pero eso significa que cuando corta, el modelo en memoria es el de *dos épocas después* del mejor. Por eso se acompaña de `ModelCheckpoint(save_best_only=True)`, que va guardando en disco solo el mejor modelo visto. (Bonus mundano pero real: `ModelCheckpoint` también te salva de perder un entrenamiento de días porque se cayó el servidor o alguien cerró tu laptop.)

La cuarta arma es el **dropout** (Albon, cap. 20): en cada batch de entrenamiento, una proporción aleatoria de unidades se multiplica por cero (se "apaga"). Cada batch entrena así una versión ligeramente distinta de la arquitectura — los mismos parámetros, distinta red efectiva —, lo que obliga a cada unidad a aprender valores robustos al ruido de que sus vecinas desaparezcan, e impide que la red memorice el train apoyándose en co-adaptaciones frágiles entre neuronas concretas. Valores típicos: apagar el 20% de las unidades de entrada y el 50% de las ocultas:

```python
# Código adicional: dropout en Keras (Albon, cap. 20)
red_do = models.Sequential()
red_do.add(layers.Dropout(0.2, input_shape=(n_features,)))  # 20% de la entrada
red_do.add(layers.Dense(units=16, activation="relu"))
red_do.add(layers.Dropout(0.5))                             # 50% tras cada oculta
red_do.add(layers.Dense(units=16, activation="relu"))
red_do.add(layers.Dropout(0.5))
red_do.add(layers.Dense(units=1, activation="sigmoid"))
```

Y la versión Keras del L2 de la diapositiva — *weight regularization* o *weight decay* — añade la penalización a la pérdida capa por capa: `layers.Dense(units=16, activation="relu", kernel_regularizer=regularizers.l2(0.01))`, donde el `0.01` gradúa cuánto se castigan los pesos grandes. Es exactamente el mismo mecanismo que Ridge en regresión lineal, con la lectura geométrica extra de la diapositiva: pesos pequeños → $z$ pequeños → la activación trabaja cerca de su zona lineal → red efectivamente más simple.

:::tip[NIVEL EXPERTO]
Tasa de aprendizaje y tamaño de batch no son perillas independientes. Con batches más grandes el gradiente es menos ruidoso y *puedes* permitirte una η mayor — la intuición de "escalar la learning rate con el batch" que se usa en entrenamiento distribuido, donde mil máquinas procesando batches de 1.000 equivalen a un batch efectivo de un millón. Pero el truco tiene techo: η demasiado grande desestabiliza la convergencia, y en la práctica crecer el batch más allá de cierto punto da retornos decrecientes, señala Huyen. Para esta clase, la moraleja utilizable: si cambias el batch_size en un factor grande, re-tunea η; no son transferibles por separado.
:::

## 12.3 · Una red desde cero en NumPy: resolver XOR de verdad

Forward, backward y actualización en ~25 líneas. Es el mismo patrón $Z = W^{\top}a + b$ de las diapositivas con una capa oculta tanh, costo MSE y la regla de la cadena escrita a mano — exactamente lo que las librerías automatizan con autodiff:

```python
rng = np.random.default_rng(SEMILLA)
W1 = rng.normal(0, 1, (2, 4)); b1 = np.zeros(4)      # capa oculta: 4 neuronas tanh
W2 = rng.normal(0, 1, (4, 1)); b2 = np.zeros(1)      # salida: 1 sigmoide
Y = y_xor.reshape(-1, 1).astype(float)
eta, perdidas = 0.8, []
for epoca in range(4000):
    # ---- forward ----
    Z1 = X_xor @ W1 + b1;  A1 = np.tanh(Z1)
    Z2 = A1 @ W2 + b2;     A2 = 1/(1 + np.exp(-Z2))
    perdidas.append(((A2 - Y)**2).mean())
    # ---- backward (regla de la cadena, capa por capa) ----
    dZ2 = (A2 - Y) * A2 * (1 - A2)                   # σ' = σ(1-σ)
    dW2 = A1.T @ dZ2 / 4;        db2 = dZ2.mean(0)
    dZ1 = (dZ2 @ W2.T) * (1 - A1**2)                 # tanh' = 1 - tanh²
    dW1 = X_xor.T @ dZ1 / 4;     db1 = dZ1.mean(0)
    # ---- paso de gradiente ----
    W1 -= eta * dW1; b1 -= eta * db1
    W2 -= eta * dW2; b2 -= eta * db2
print("predicciones finales:", A2.ravel().round(3), " -> clases:",
      (A2.ravel() > .5).astype(int), "| reales:", y_xor)
fig, ax = plt.subplots(figsize=(6.4, 2.5))
ax.plot(perdidas, color=VERDE, lw=1.6)
ax.set(title="La red de 4 neuronas ocultas SÍ aprende XOR", xlabel="época",
       ylabel="MSE", yscale="log")
plt.tight_layout(); plt.show()
```

**Salida**

```text
predicciones finales: [0.012 0.974 0.978 0.027]  -> clases: [0 1 1 0] | reales: [0 1 1 0]
```

![Curva de MSE de la red XOR desde cero](../../../assets/figuras/fig_p064.png)

*Figura 12.4 — Curva de pérdida (MSE, eje y en escala logarítmica) de la mini-red de 4 neuronas ocultas durante 4.000 épocas: tras una meseta inicial hacia la época 300, la pérdida cae varios órdenes de magnitud hasta ~5×10⁻⁴ — la red SÍ aprende XOR.*

Mapea cada línea del backward a las tres ecuaciones de 12.1 y backpropagation deja de ser magia:

- `dZ2 = (A2 - Y) * A2 * (1 - A2)` es la **ecuación 1** (error de la salida): $\partial J/\partial A_2 = \frac{2}{n}(A_2 - Y)$ por el MSE (la constante la absorbe η), multiplicado elemento a elemento por la derivada de la sigmoide $\sigma'(Z_2) = \sigma(Z_2)\,(1-\sigma(Z_2)) = A_2(1-A_2)$ — nota cómo se reutiliza $A_2$, ya calculado en el forward: nada se recomputa.
- `dW2 = A1.T @ dZ2 / 4` y `db2 = dZ2.mean(0)` son la **ecuación 3**: gradiente = activación entrante × error de la capa, promediado sobre los 4 ejemplos del dataset XOR (de ahí el `/ 4`).
- `dZ1 = (dZ2 @ W2.T) * (1 - A1**2)` es la **ecuación 2** (la recurrencia): el error de la salida vuelve *a través de los pesos* `W2` y se filtra por la derivada local $\tanh'(Z_1) = 1 - \tanh^2(Z_1) = 1 - A_1^2$ — otra vez reutilizando la activación guardada.
- `dW1 = X_xor.T @ dZ1 / 4` cierra el ciclo: para la capa 1, la "activación entrante" es la propia entrada $X$.

Las dos identidades de derivadas que hacen esto tan limpio merecen quedar demostradas una vez en la vida: $\sigma'(z) = \sigma(z)(1-\sigma(z))$ se obtiene derivando $(1+e^{-z})^{-1}$ y reagrupando, y $\tanh'(z) = 1-\tanh^2(z)$ sale de la regla del cociente. Su consecuencia práctica: el backward *no necesita* $z$ si guardaste $a = g(z)$ — ambas derivadas se expresan con la propia activación.

Fíjate también en que no hay ni un solo bucle sobre ejemplos o neuronas: `@` hace la multiplicación de matrices y `np.tanh`/`np.exp` son *ufuncs* — funciones universales que operan elemento a elemento sobre arrays completos en C compilado. Esa vectorización es lo que hace viable escribir (y ejecutar) una red en NumPy: las operaciones vectorizadas son uno o más órdenes de magnitud más rápidas que sus equivalentes con bucles de Python puro (McKinney, cap. 4). Las cuatro filas de `X_xor` atraviesan la red *a la vez* como un batch — exactamente la razón por la que las librerías de deep learning procesan batches y no ejemplos sueltos.

:::tip[NIVEL EXPERTO]
Cuenta de parámetros de esta mini-red: capa 1 = 2×4 + 4 = 12; capa 2 = 4×1 + 1 = 5; total 17. La fórmula general por capa, $m_\text{entrada} \times m_\text{salida} + m_\text{salida}$, es la misma con la que la Clase 8 llega a los 201 millones de la 'aproximación inocente'. Saber contar parámetros de cabeza es la forma rápida de detectar arquitecturas imposibles.
:::

:::tip[NIVEL EXPERTO]
¿Por qué `dZ2` arrastra el factor $A_2(1-A_2)$? Porque el costo es MSE. Si en su lugar usas **cross-entropy** con salida sigmoide (el emparejamiento canónico de la tabla de la introducción), la regla de la cadena produce una cancelación elegante: $\delta^{[L]} = A_2 - Y$, sin el factor $\sigma'$. Consecuencia práctica: con MSE, una salida muy equivocada pero saturada ($A_2 \approx 0$ o $1$) recibe gradiente casi nulo — la red aprende *más despacio cuanto peor va*; con cross-entropy el gradiente es proporcional al error y ese estancamiento desaparece. Es la razón profunda por la que clasificación usa cross-entropy y no MSE, más allá de la convención.
:::

## 12.4 · El gradiente desvaneciente: por qué ReLU ganó

Al retropropagar por $L$ capas, los gradientes se multiplican por $g'(z)$ en cada una. La sigmoide tiene $\sigma' \le 0.25$ (lo medimos en 9.2): tras $L$ capas el gradiente llega multiplicado por $\le 0.25^L$ y las primeras capas dejan de aprender. ReLU tiene derivada 1 en su zona activa: el gradiente pasa intacto.

```python
z = np.linspace(-5, 5, 300)
sig_d  = (1/(1+np.exp(-z))) * (1 - 1/(1+np.exp(-z)))
tanh_d = 1 - np.tanh(z)**2
relu_d = (z > 0).astype(float)
fig, ax = plt.subplots(figsize=(7.0, 2.8))
ax.plot(z, sig_d, color=AZUL, lw=2, label="σ' (máx 0.25)")
ax.plot(z, tanh_d, color=MORADO, lw=2, label="tanh' (máx 1, pero se apaga)")
ax.plot(z, relu_d, color=VERDE, lw=2, label="ReLU' (1 en zona activa)")
ax.set(title="Derivadas de las activaciones: lo que sobrevive al backprop",
       xlabel="z", ylabel="g'(z)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
print("factor tras L capas sigmoides (peor caso 0.25^L):",
      {L: f"{0.25**L:.1e}" for L in [2, 5, 10, 20]})
```

**Salida**

```text
factor tras L capas sigmoides (peor caso 0.25^L): {2: '6.2e-02', 5: '9.8e-04', 10: '9.5e-07', 20: '9.1e-13'}
```

![Derivadas de las activaciones](../../../assets/figuras/fig_p065.png)

*Figura 12.5 — Las derivadas que sobreviven al backprop: σ' (azul) nunca pasa de 0.25 y se apaga en las colas; tanh' (morado) alcanza 1 pero solo en el origen y muere igual al alejarse; ReLU' (verde) es un escalón que vale exactamente 1 en toda la zona activa (z>0) y 0 en la inactiva.*

El mecanismo exacto está en la recurrencia de 12.1: cada aplicación de $\delta^{[l]} = (W^{[l+1]}\delta^{[l+1]}) \odot g'(z^{[l]})$ multiplica el error por *dos* factores — los pesos y la derivada de la activación. Si $|g'| < 1$ sistemáticamente (sigmoide siempre; tanh fuera de su zona central), el producto de $L$ factores se hunde geométricamente: **gradiente desvaneciente**. Si los pesos son grandes y empujan el producto por encima de 1, el mismo mecanismo lo dispara geométricamente: **gradiente explosivo**. Son las dos caras del mismo producto de $L$ términos, y por eso la profundidad agrava ambos.

Conviene distinguir dos problemas que la figura mezcla visualmente. (1) **Saturación**: sigmoide y tanh son planas en las colas — si una neurona cae en $|z| > 4$, su derivada local es ≈ 0 y *ella misma* deja de aprender, da igual cuán superficial sea la red. (2) **Atenuación compuesta**: aunque todas las neuronas estén en su zona buena, la sigmoide aporta *como máximo* 0.25 por capa, así que el producto decae sí o sí con la profundidad — eso es lo que cuantifica la salida del código: con 10 capas, factor ~$10^{-6}$; con 20, ~$10^{-13}$. Ojo al matiz numérico: float32 representa $10^{-13}$ sin problema como número aislado (su mínimo normal es ~$1.2\times10^{-38}$); lo que se pierde es la *suma*. Una actualización de ~$10^{-13}$ sobre un peso de orden 1 cae por debajo del épsilon de máquina de float32 (~$1.2\times10^{-7}$): al redondear, $w + \Delta w$ devuelve exactamente $w$ y el paso de gradiente se esfuma. La tanh es estrictamente mejor (máximo 1, no 0.25, y salida centrada en cero), pero solo *en el origen*: en cuanto se aleja, se apaga igual. ReLU rompe el dilema por construcción: derivada exactamente 1 en toda la zona activa — el gradiente atraviesa sin atenuarse —, a cambio del riesgo de neuronas muertas (derivada exactamente 0 en la zona inactiva), que es lo que las variantes Leaky/ELU vienen a parchear.

:::note[CONCEPTO CLAVE]
Con 10 capas sigmoides el gradiente puede llegar atenuado por ~10⁻⁶: las capas cercanas a la entrada quedan congeladas. Las soluciones modernas: ReLU y familia, inicializaciones cuidadosas, batch normalization y las conexiones residuales; el problema gemelo — gradiente explosivo — se trata con gradient clipping (todo se desarrolla en la sección 13).
:::

:::caution[ERROR TÍPICO]
Diagnosticar "la red no aprende" y subir la tasa de aprendizaje a lo bruto. Si el problema es gradiente desvaneciente, η multiplica un gradiente que ya es ~0 en las primeras capas: las últimas capas se sobreajustan mientras las primeras siguen congeladas. El diagnóstico correcto es mirar la *magnitud de los gradientes por capa* (o, como proxy rápido, si cambiar la profundidad de 2 a 6 capas con sigmoide *empeora* el entrenamiento, ya sabes qué está pasando). La solución es estructural — cambiar de activación, mejorar la inicialización —, no de hiperparámetro.
:::

## 12.5 · ¿Cuántas capas, cuántas neuronas? Heurísticas honestas

| Decisión | Punto de partida razonable | Señal para cambiar |
|---|---|---|
| Nº de capas ocultas | 1–2 para tabular; la profundidad es para imágenes/secuencias (Clase 8) | Subajuste persistente con la capa llena → añade una capa antes que ensanchar sin fin |
| Neuronas por capa | Entre el tamaño de la entrada y el de la salida; potencias de 2 por costumbre | Sobreajuste → reduce o regulariza; subajuste → duplica |
| Activación oculta | ReLU | Neuronas 'muertas' (siempre 0) → Leaky ReLU |
| ¿Red o no red? | En tabular, prueba antes el gradient boosting (14.5) | La red gana cuando hay MUCHOS datos o estructura (texto, imagen, audio) |

Estas heurísticas existen porque la verdad incómoda es que **elegir arquitectura sigue siendo más arte que ciencia** — incluso Albon (cap. 20), escribiendo un libro de recetas, lo admite tal cual: hay patrones comunes, pero la arquitectura "correcta" es mayormente empírica y tema de investigación abierta. Lo que sí está sistematizado es el *proceso* para no perderse, y aquí Huyen (cap. 6) aporta tres principios de selección de modelos que aplican directamente a la fila "¿red o no red?":

1. **Empieza por el modelo más simple** (ver §8.2).
2. **Evita el sesgo humano en la comparación.** Si pasas dos semanas tuneando la red y dos horas tuneando el boosting, "la red ganó" no es un resultado experimental, es un sesgo de esfuerzo. Compara arquitecturas con presupuestos de experimentación comparables.
3. **Evalúa el rendimiento de hoy contra el de mañana:** las redes tienden a escalar mejor con el volumen de datos que los modelos clásicos, y la curva de aprendizaje te dice si esperar ganancia de más datos (ver §4) — la justificación de la fila "la red gana cuando hay MUCHOS datos" de la tabla.

Y un dato de realidad profesional de Huyen que equilibra el hype: el deep learning no ha jubilado al ML clásico en producción — los sistemas de recomendación siguen apoyándose en filtrado colaborativo y factorización de matrices, los árboles con gradient boosting siguen dominando tareas con requisitos estrictos de latencia, y lo más común es verlos *en tándem*: redes y árboles en ensemble, k-means generando features para una red, o una red preentrenada generando embeddings que consume una humilde regresión logística.

:::tip[NIVEL EXPERTO]
La estrategia profesional no es adivinar la arquitectura perfecta: es elegir una con capacidad de sobra, comprobar que puede sobreajustar un lote pequeño (la receta 13.7, paso 7) y luego frenar con early stopping, dropout y L2. Es más fácil domar un modelo grande que agrandar uno corto.
:::

Ese paso de "sobreajustar un lote pequeño" es una de las técnicas de debugging de redes mejor establecidas (Huyen, cap. 6, citando la receta de Karpathy): entrena sobre un puñado de ejemplos — 10 imágenes, 100 pares de frases — y verifica que llegas a pérdida ~0 / accuracy 100% *sobre esos mismos datos*. Si una red con capacidad de sobra no puede memorizar 10 ejemplos, no tienes un problema de arquitectura: tienes un bug (datos mal emparejados con labels, pérdida mal elegida, gradientes rotos). Y recuerda que, como advierte Huyen, los modelos de ML **fallan en silencio**: el código compila, la pérdida baja, las predicciones salen — pero salen mal y nadie lo nota. De ahí el resto del protocolo: empieza simple y añade componentes de uno en uno, y fija la semilla para que cada cambio sea atribuible.

:::note[PRACTÍCALO]
Ejercicio. ¿Cuántos parámetros tiene una red densa 10 → 8 → 4 → 1?

<details>
<summary>Ver solución</summary>

Solución: Capa 1: 10·8 + 8 = 88; capa 2: 8·4 + 4 = 36; capa 3: 4·1 + 1 = 5. Total 129. (La fórmula entradas·salidas + salidas de la sección 12.3.)

</details>
:::

:::note[PRACTÍCALO]
Ejercicio adicional. La red multiclase de Albon (cap. 20) para clasificar 11.228 noticias de Reuters en 46 temas usa 5.000 features de entrada y dos capas ocultas de 100 unidades: 5000 → 100 → 100 → 46 (softmax). ¿Cuántos parámetros tiene, y dónde están concentrados?

<details>
<summary>Ver solución</summary>

Solución: *Capa 1: 5000·100 + 100 = 500.100; capa 2: 100·100 + 100 = 10.100; salida: 100·46 + 46 = 4.646. Total 514.846 — y el 97% vive en la primera capa, la que conecta con la entrada de alta dimensión. Moraleja: en redes densas sobre features dispersas de texto, la entrada domina el presupuesto de parámetros; reducir las features de 5.000 a 1.000 recorta la red casi en proporción.*

</details>
:::

## 12.6 · ¿Por qué una red puede aprender casi cualquier cosa?

Hay un resultado que justifica el entusiasmo con las redes: el **teorema de aproximación universal** (Cybenko, Hornik). Dice que una red con una sola capa oculta y suficientes neuronas puede aproximar cualquier función continua en un intervalo acotado, con el error que quieras. En otras palabras: la arquitectura no es el límite — en principio, expresividad sobra.

```python
# Aproximar una función ondulada con UNA capa oculta, subiendo neuronas
g = lambda x: np.sin(3*x) + 0.5*np.cos(7*x)
from sklearn.neural_network import MLPRegressor

xtr_u = np.linspace(-2, 2, 200)[:, None]; ytr_u = g(xtr_u).ravel()
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(xtr_u, ytr_u, color="k", lw=2.2, label="función objetivo")
for h, color in [(3, GRIS), (10, NARANJA), (60, AZUL)]:
    r = MLPRegressor(hidden_layer_sizes=(h,), activation="tanh",
                     max_iter=4000, random_state=SEMILLA).fit(xtr_u, ytr_u)
    ax.plot(xtr_u, r.predict(xtr_u), color=color, lw=1.6,
            label=f"{h} neuronas (1 capa)")
ax.set(title="Una sola capa oculta aproxima mejor cuantas más neuronas tenga",
       xlabel="x", ylabel="g(x)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
```

![Aproximación universal con una capa oculta](../../../assets/figuras/fig_p066.png)

*Figura 12.6 — La función objetivo ondulada (negro) frente a las aproximaciones de una red de UNA capa oculta con 3, 10 y 60 neuronas tanh: con pocas neuronas la red apenas captura la tendencia global de la curva, y solo al aumentar el número de neuronas puede ir ganando los detalles — la expresividad crece con la anchura de la capa.*

La intuición del teorema se ve en la figura: cada neurona tanh aporta un "escalón suave" colocable y escalable; con 3 escalones solo se captura la tendencia gruesa, con 10 aparecen las ondulaciones principales, con 60 la aproximación abraza la curva. Una capa oculta es, en el fondo, una *suma ponderada de funciones-escalón ajustables* — y con suficientes escalones puedes reconstruir cualquier curva continua, igual que con suficientes rectángulos aproximas cualquier integral. Nota de paso que este experimento es **regresión** — `MLPRegressor`, salida lineal, pérdida MSE — el tercer patrón de la tabla de la introducción: mismo esqueleto de red, distinta cabeza de salida (Albon, cap. 20).

:::note[CONCEPTO CLAVE]
Pero el teorema es de existencia, no de aprendizaje: garantiza que existen pesos que aproximan la función, no que el descenso de gradiente los vaya a encontrar, ni cuántos datos harán falta. Y 'suficientes neuronas' puede significar una cantidad astronómica en una sola capa. Aquí está la razón profunda de por qué la Clase 8 apuesta por la profundidad en vez de la anchura: redes profundas representan funciones complejas con exponencialmente menos neuronas que una capa ancha equivalente, construyendo la jerarquía de features (bordes → partes → objetos) que vimos en las CNN. Poder aproximar algo y poder aprenderlo con datos y cómputo razonables son cosas distintas — y todo el deep learning práctico vive en esa brecha.
:::

La brecha entre "existe" y "se aprende" tiene tres componentes que conviene saber separar en un examen: (1) **optimización** — la superficie de pérdida de una red es no convexa, y el descenso de gradiente puede quedarse en mínimos locales o mesetas (a diferencia de la logística, donde el costo era convexo y el mínimo, único); (2) **muestra** — aunque los pesos perfectos existan, estimarlos requiere datos en proporción a la capacidad de la red, o el resultado es memorización (overfitting); (3) **cómputo** — "suficientes neuronas" en una capa puede ser exponencial en la complejidad de la función, mientras que la composición en profundidad construye lo mismo con presupuesto polinómico. El teorema responde solo a la pregunta de *representación*; las clases 7 y 8 enteras son la respuesta práctica a las otras tres.

## Aplicaciones reales

- **Sentiment analysis a escala (binaria).** El ejemplo canónico de Albon (cap. 20): 50.000 reseñas de cine de IMDB (25.000 train / 25.000 test), convertidas a 1.000 features binarias de presencia de palabra. Una red mínima — dos ocultas de 16 ReLU y salida sigmoide con binary cross-entropy — alcanza ~86% de accuracy de validación en solo 3 épocas. La lección dimensional: la red es diminuta, el trabajo pesado lo hace la representación de los datos.
- **Clasificación de noticias en 46 temas (multiclase).** Mismo esqueleto, otra cabeza: 11.228 cables de Reuters, 5.000 features binarias, dos ocultas de 100 unidades y salida softmax de 46 unidades con categorical cross-entropy y target one-hot. Es la plantilla de cualquier clasificador de tickets de soporte, categorización de productos o enrutado de documentos.
- **Regresión con redes.** Quitar la activación de salida y cambiar la pérdida a MSE convierte el mismo esqueleto en un regresor — predicción de demanda, precios, tiempos de entrega. En tabular, recuerda la heurística de 12.5: compite contra gradient boosting antes de comprometerte.
- **Redes y ML clásico en tándem en producción.** Caso real de Huyen (cap. 6): un equipo comparaba una red simple contra filtrado colaborativo para recomendaciones; offline ganaba el colaborativo, pero la red podía actualizarse con cada ejemplo nuevo en producción mientras el colaborativo necesitaba recomputar su matriz completa. Desplegaron ambos, usaron el colaborativo para predecir y entrenaron la red en línea con los datos entrantes: a las dos semanas la red lo superó. Moraleja: la "mejor" arquitectura depende también de cómo vive el modelo en producción, no solo del benchmark offline.
- **Entrenamientos largos con red de seguridad.** En el mundo real las redes entrenan horas o días; `ModelCheckpoint` guardando el modelo a cada época (o solo el mejor con `save_best_only=True`) es la diferencia entre perder un corte de luz o perder tres días de GPU.

## Errores comunes y malinterpretaciones

- **No estandarizar las features.** Los pesos nacen pequeños y aleatorios; si una feature llega en escala de miles, domina cada suma ponderada y el entrenamiento se degrada o diverge. `StandardScaler` antes de la red, siempre — salvo casos como features todas binarias (Albon, cap. 20).
- **Activaciones lineales en capas ocultas.** La composición de transformaciones lineales es lineal: tu red profunda es una logística cara. La no linealidad de $g$ es el ingrediente, no un adorno.
- **Decidir con la curva de train.** La pérdida de train baja casi siempre; la señal de verdad es la de *validación*, y su mínimo (el sweet spot) marca cuándo parar. Corolario: entrenar "hasta que la loss deje de bajar" sin distinguir cuál loss es la receta del overfitting.
- **Usar MSE para clasificar.** Funciona a medias (el XOR de 12.3 lo hace adrede, por simplicidad didáctica), pero con salidas saturadas el gradiente se apaga justo cuando el error es máximo. Cross-entropy con sigmoide/softmax es el emparejamiento correcto.
- **Leer el teorema de aproximación universal como garantía.** Garantiza existencia de pesos, no que el gradiente los encuentre, ni que tus datos alcancen, ni que el tamaño necesario sea practicable. "Puede aproximar cualquier función" no es "aprenderá tu función".
- **Comparar arquitecturas con esfuerzos desiguales.** Dos semanas tuneando la red contra la configuración por defecto del boosting no es una comparación, es una profecía autocumplida (Huyen, cap. 6).
- **No fijar la semilla.** Inicialización, dropout y barajado son aleatorios; sin semilla fija no puedes distinguir una mejora real de una corrida con suerte, ni reproducir un error para depurarlo.
- **Validar redes con k-fold por inercia.** Con redes suele ser innecesario y hasta desaconsejable: los datasets típicos de deep learning son grandes — un held-out de validación ya estima bien — y entrenar $k$ redes multiplica un costo de cómputo que ya es alto. Si el dataset es pequeño (donde k-fold sí aportaría), pregúntate primero si la red es la herramienta correcta.
- **Olvidar el bias al contar parámetros.** La fórmula es $m_\text{in} \times m_\text{out} + m_\text{out}$; el término extra parece menudencia pero delata en un examen (y en una entrevista) a quien nunca contó una red de verdad.

## Conexiones con otros temas

- **Adaline y descenso de gradiente (clases previas):** el plan de entrenamiento es idéntico — costo diferenciable, gradiente, paso —; backpropagation solo organiza el cálculo del gradiente para muchísimos parámetros con la regla de la cadena. La sección 9.2 ya había medido $\sigma' \le 0.25$, la semilla del gradiente desvaneciente.
- **Regresión logística:** una neurona sigmoide *es* una logística; la softmax de la capa de salida es su generalización multiclase. La red completa puede verse como una logística entrenada sobre features aprendidas por las capas ocultas.
- **Regularización (Ridge/Lasso):** el L2 de la diapositiva es exactamente el mismo mecanismo que Ridge, con lectura geométrica nueva — pesos pequeños mantienen las activaciones en su zona lineal, simplificando la función. Dropout y early stopping son las variantes propias de redes (Albon, cap. 20).
- **Clase 8 (deep learning):** todo lo que esta clase deja anunciado — RMSProp y ADAM, inicializaciones Xavier/He, batch normalization, conexiones residuales, profundidad sobre anchura, los 201 millones de parámetros de la aproximación inocente — son las respuestas a los problemas diagnosticados aquí (gradiente desvaneciente, elección de arquitectura); todo se desarrolla en la sección 13.
- **Gradient boosting (14.5):** el rival a batir en datos tabulares; la comparación honesta — mismo presupuesto de tuning para ambos (Huyen, cap. 6) — es parte del oficio.
- **Receta 13.7 (protocolo de proyecto):** el paso 7 (sobreajustar un lote pequeño como test de implementación) viene del repertorio estándar de debugging de redes.
- **NumPy y vectorización (herramientas del curso):** la red desde cero de 12.3 es un ejercicio aplicado de ufuncs, broadcasting y álgebra matricial — la razón por la que funciona sin bucles es la misma por la que pandas y NumPy son rápidos (McKinney, cap. 4).

## Ideas clave para recordar

- Una neurona = suma ponderada + bias + activación; una red = capas de neuronas componiendo $z^{[l]} = W^{[l]\top}a^{[l-1]} + b^{[l]}$, $a^{[l]} = g(z^{[l]})$.
- Sin activaciones no lineales, $L$ capas colapsan en una transformación lineal: XOR imposible. La no linealidad es lo que permite "doblar el espacio".
- La capa de salida y la pérdida las dicta el problema: lineal+MSE (regresión), sigmoide+binary cross-entropy (binaria), softmax+categorical cross-entropy (multiclase). Las ocultas las eliges tú, y ReLU es el default.
- Backpropagation = regla de la cadena organizada: forward guarda activaciones, backward propaga $\delta^{[l]}$ hacia atrás reutilizándolas; todos los gradientes por el precio de ~2 pasadas.
- Época = una pasada completa por los datos; batch = observaciones por actualización; el History/loss curve de train *y validación* es tu panel de diagnóstico, y el mínimo de validación es el sweet spot (Albon, cap. 20).
- Contra el overfitting, cuatro armas: L2 (weight decay), dropout (0.2 entrada / 0.5 ocultas), early stopping con checkpoint del mejor modelo, y más datos.
- Gradiente desvaneciente: el backward multiplica por $g'(z)$ en cada capa; con sigmoide ($\le 0.25$) el gradiente muere geométricamente con la profundidad; ReLU pasa derivada 1 en zona activa — por eso ganó.
- Parámetros por capa: $m_\text{in} \times m_\text{out} + m_\text{out}$. Cuéntalos de cabeza antes de entrenar nada.
- Protocolo profesional: modelo simple como baseline (ver §8.2) → red con capacidad de sobra → verificar que sobreajusta un lote pequeño → frenar con regularización. Semilla fija siempre.
- El teorema de aproximación universal es de *existencia*: expresividad sobra, pero aprenderla con datos y cómputo razonables es otra historia — y la profundidad es más eficiente que la anchura para cerrarla.

## Preguntas de estudio

1. **Demuestra que una red de dos capas con activaciones lineales equivale a un modelo lineal. ¿Qué problema clásico queda fuera de su alcance?**
   *Con $g(z)=z$: $a^{[2]} = W^{[2]\top}(W^{[1]\top}x+b^{[1]})+b^{[2]} = W'x + b'$ — una sola transformación lineal. XOR, que no es linealmente separable, queda imposible; con una capa oculta no lineal (tanh/ReLU) se resuelve.*

2. **¿Qué es exactamente backpropagation y por qué es eficiente?**
   *La regla de la cadena organizada en dos pasadas: el forward guarda los valores intermedios y el backward propaga el error $\delta^{[l]}$ de la salida hacia la entrada, reutilizando esos valores. Calcula los gradientes de todos los parámetros al costo de una pasada extra, en lugar de recomputar la cadena completa por cada parámetro.*

3. **¿Qué activación y qué pérdida usarías para (a) predecir el precio de una vivienda, (b) detectar spam, (c) clasificar tickets en 12 categorías?**
   *(a) Salida lineal (sin activación) + MSE; (b) una unidad sigmoide + binary cross-entropy; (c) 12 unidades softmax + categorical cross-entropy con target one-hot (Albon, cap. 20).*

4. **En la red XOR de 12.3, ¿qué papel cumple la línea `dZ1 = (dZ2 @ W2.T) * (1 - A1**2)`?**
   *Es la recurrencia del backward: devuelve el error de la salida a la capa oculta a través de los pesos $W_2$ y lo filtra por la derivada local de tanh ($1-\tanh^2 = 1-A_1^2$), reutilizando la activación guardada en el forward.*

5. **¿Por qué el gradiente "se desvanece" con sigmoides y por qué ReLU lo evita? ¿Cuál es el problema gemelo y su tratamiento?**
   *Cada capa multiplica el gradiente por $g'(z)$; como $\sigma' \le 0.25$, tras $L$ capas queda un factor $\le 0.25^L$ (~10⁻⁶ con 10 capas) y las primeras capas se congelan. ReLU tiene derivada 1 en su zona activa, así que el gradiente pasa intacto. El gemelo es el gradiente explosivo (factores > 1 compuestos), tratado con gradient clipping (sección 13).*

6. **¿Cuántos parámetros tiene una red densa 100 → 32 → 16 → 1?**
   *Capa 1: 100·32+32 = 3.232; capa 2: 32·16+16 = 528; capa 3: 16·1+1 = 17. Total 3.777 (fórmula $m_{in}·m_{out}+m_{out}$ por capa).*

7. **Describe cómo se ve el overfitting en las curvas de pérdida de train y validación, y tres técnicas para combatirlo en redes.**
   *La pérdida de train sigue bajando mientras la de validación toca fondo y empieza a subir; el mínimo de validación es el sweet spot. Remedios: early stopping (con ModelCheckpoint del mejor modelo), dropout (≈0.2 entrada / 0.5 ocultas) y regularización L2 de los pesos.*

8. **¿Qué es dropout y por qué funciona?**
   *En cada batch se "apaga" (multiplica por cero) una proporción aleatoria de unidades, de modo que cada batch entrena una variante de la arquitectura con los mismos parámetros. Obliga a cada unidad a ser robusta a la desaparición de sus vecinas e impide memorizar el train mediante co-adaptaciones frágiles.*

9. **Tu red nueva no aprende. Según el protocolo de debugging, ¿cuál es el primer test que harías y qué concluyes de su resultado?**
   *Sobreajustar un lote pequeño: si una red con capacidad de sobra no puede memorizar ~10 ejemplos, hay un bug de implementación, no un problema de hiperparámetros (§12.5).*

10. **Enuncia el teorema de aproximación universal y explica por qué no implica que las redes anchas sean la solución práctica.**
    *Una red con una capa oculta y suficientes neuronas puede aproximar cualquier función continua en un intervalo acotado con error arbitrario (Cybenko, Hornik). Pero es un teorema de existencia: no garantiza que el gradiente encuentre esos pesos, ni acota los datos necesarios, y "suficientes" puede ser astronómico en una sola capa. Las redes profundas logran la misma expresividad con exponencialmente menos neuronas, construyendo features jerárquicas — por eso la práctica apuesta por profundidad, no anchura.*
