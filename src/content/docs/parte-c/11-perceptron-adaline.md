---
title: "11 · Perceptrón y Adaline: las primeras neuronas (Clase 6)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 6 del curso · 3 figuras · 2 ejercicios"
---


Ambos calculan la misma pre-activación $z = \theta^\top x$ que ya conocemos; la diferencia — y es **LA** diferencia conceptual de la clase — está en **dónde se mide el error** para actualizar $\theta$.

Conviene situar el momento histórico antes de entrar en detalle. El perceptrón (1957) y Adaline (1960) son las dos primeras "neuronas artificiales" entrenables de la historia: modelos lineales con una regla de aprendizaje automática. Todo lo que hoy llamamos *deep learning* — las redes que en 2016 permitieron a Google Translate mejorar más en un salto que en los diez años anteriores juntos, y que renovaron el interés mundial por el ML (Huyen, cap. 1) — desciende en línea directa de estas dos ideas. Por eso esta clase no es arqueología: es la base conceptual de las Clases 7 y siguientes. Y los modelos lineales simples no son piezas de museo: en producción siguen sirviendo como *baselines* baratos, interpretables y fáciles de depurar (ver §8.2).

:::note[CONCEPTO CLAVE]
Las tres preguntas que distinguen a cualquier neurona lineal son: (1) ¿qué activación usa **durante el entrenamiento**?, (2) ¿sobre qué señal se mide el error: la clase, la salida continua o una probabilidad?, y (3) ¿la actualización minimiza una función de costo diferenciable o solo reacciona a fallos? Perceptrón, Adaline y regresión logística responden distinto a las tres — y esa progresión es exactamente la historia de cómo nacieron las redes neuronales.
:::

## 11.1 · Perceptrón (Rosenblatt, 1957)

Activación **escalón**: $\hat{y} = 1$ si $z \geq 0$, si no $0$. La regla de actualización de las diapositivas, instancia por instancia, con $\eta \in (0, 1]$:

$$\theta \leftarrow \theta + \eta \,(y_i - \hat{y}_i)\, x_i$$

donde $x_i$ incluye el término de sesgo (un 1 en la primera componente, como hace `np.c_[np.ones(len(X)), X]` en el código de abajo). El error $\text{err} = y_i - \hat{y}_i$ solo puede valer tres cosas:

| Situación | $y_i$ | $\hat{y}_i$ | err | Efecto sobre $\theta$ |
|---|---|---|---|---|
| Acierto | 0 ó 1 | igual a $y_i$ | $0$ | Nada: $\theta$ no se toca |
| Positivo clasificado como negativo | 1 | 0 | $+1$ | $\theta \leftarrow \theta + \eta x_i$ (se acerca a $x_i$) |
| Negativo clasificado como positivo | 0 | 1 | $-1$ | $\theta \leftarrow \theta - \eta x_i$ (se aleja de $x_i$) |

La intuición geométrica vista en clase: si clasificó bien, err=0 y no pasa nada; si se equivocó, el vector $\theta$ se **empuja** hacia el ejemplo positivo mal clasificado (err=+1) o se **aleja** del negativo (err=−1), rotando el hiperplano justo lo necesario. Recuerda que $\theta$ (sin el sesgo) es el **vector normal** al hiperplano de decisión: sumar $\eta x_i$ a $\theta$ aumenta el producto punto $\theta^\top x_i$, es decir, mueve a $x_i$ hacia el lado positivo de la frontera. La regla es puramente *reactiva*: no existe ninguna función de costo que se esté minimizando de forma explícita; el perceptrón solo "parchea" el hiperplano cada vez que falla.

**El teorema de convergencia del perceptrón** (Novikoff, 1962) es el resultado que dio respetabilidad matemática al algoritmo, y conviene conocer su enunciado con precisión porque explica tanto su éxito como su fracaso:

:::tip[NIVEL EXPERTO]
*Teorema de convergencia del perceptrón.* Supón que los datos son **linealmente separables con margen**: existe un $\theta^*$ con $\lVert\theta^*\rVert = 1$ y un $\rho > 0$ tales que todos los ejemplos cumplen la condición de margen (con etiquetas recodificadas a $y \in \{-1,+1\}$): $y_i \,\theta^{*\top} x_i \geq \rho$. Si además $\lVert x_i \rVert \leq R$ para todo $i$, entonces el perceptrón comete **como máximo $(R/\rho)^2$ errores** antes de encontrar un hiperplano que separa perfectamente — sin importar el orden de los datos ni el valor de $\eta$. La demostración es elegante: cada error hace crecer la proyección $\theta^\top \theta^*$ al menos en $\eta\rho$ (progreso lineal en el número de errores $k$), mientras que la norma $\lVert\theta\rVert$ crece como mucho con $\sqrt{k}$; como la proyección no puede superar a la norma, $k$ está acotado. Dos lecturas prácticas: (1) cuanto mayor es el margen $\rho$ relativo al radio $R$ de los datos, más rápido converge — y **estandarizar las features reduce $R$ sin destruir el margen relativo**, otra razón para escalar; (2) el teorema NO dice nada si los datos no son separables: en ese caso no hay garantía alguna, y de hecho el perceptrón oscila indefinidamente (lo veremos con XOR en 11.3).
:::

Tres propiedades más del perceptrón que caen en examen:

- **El learning rate $\eta$ es casi irrelevante aquí.** Si $\theta$ se inicializa en ceros (como en nuestro código), cambiar $\eta$ solo **reescala** $\theta$ por una constante, y el escalón $z \geq 0$ es invariante a reescalados positivos: las predicciones y la secuencia de errores son idénticas. Esto contrasta frontalmente con Adaline, donde $\eta$ decide entre converger y explotar — primera pista de que son algoritmos de naturaleza distinta.
- **La solución no es única ni "la mejor".** El perceptrón se detiene en el *primer* hiperplano que separa los datos, que depende del orden de presentación de las instancias. No maximiza el margen (eso lo hará la SVM, más adelante en el curso) ni produce probabilidades (eso lo hace la logística).
- **Es un algoritmo *online*:** procesa una instancia a la vez, lo que en su época era una virtud (la máquina Mark I de Rosenblatt era hardware analógico con potenciómetros que un motor ajustaba físicamente en cada error) y hoy reaparece en el aprendizaje sobre *streams* de datos.

## 11.2 · Adaline (Widrow–Hoff): el error antes del escalón

:::note[DE LAS DIAPOSITIVAS]
Adaline = ADAptive LInear NEuron. Su clave según las diapositivas: usa una función de activación **diferenciable** — la identidad $g(z) = z$ — para entrenar. El error se mide sobre la salida continua $z$, no sobre la clase, así que existe una función de costo suave $J(\theta) = \sum (y - z)^2$ y la actualización es descenso de gradiente genuino: $\theta_{t+1} = \theta_t - \eta\, \partial J / \partial \theta$. Para predecir la clase, el escalón se aplica después, **fuera del aprendizaje**.
:::

Vale la pena hacer explícito el gradiente, porque es el cálculo que se repetirá (con otra activación) en la regresión logística y (encadenado por la regla de la cadena) en *backpropagation*. Con $z_i = \theta^\top x_i$:

$$\frac{\partial J}{\partial \theta} = \frac{\partial}{\partial \theta} \sum_i (y_i - \theta^\top x_i)^2 = -2 \sum_i (y_i - z_i)\, x_i = -2\, X^\top (y - z)$$

El factor constante 2 (y el $1/n$ si se promedia) se absorbe en $\eta$. La actualización queda $\theta \leftarrow \theta + \eta\, X^\top(y - z)/n$ — exactamente la línea `self.theta_ += self.eta * Xb.T @ err / len(y)` del código. Dos observaciones importantes:

1. **Es una actualización *batch*:** usa **todos** los ejemplos en cada paso, a diferencia del perceptrón que actualiza instancia por instancia. La variante que actualiza con una instancia (o un mini-lote) cada vez es el **descenso de gradiente estocástico (SGD)**, que es el estándar para entrenar redes neuronales modernas junto con sus refinamientos (momentum, RMSProp, Adam) (Albon, cap. 20). Adaline batch y Adaline-SGD convergen al mismo mínimo porque $J$ es **convexa** (es una parábola multidimensional: tiene un único mínimo global, sin mínimos locales donde atascarse).
2. **La forma vectorizada importa:** `Xb.T @ err` calcula el gradiente completo sin un solo bucle `for` de Python — eso es la *vectorización* de NumPy, operaciones por lotes sobre arrays completos que son órdenes de magnitud más rápidas que iterar elemento a elemento (McKinney, cap. 4). El bucle del perceptrón, en cambio, es inevitable: su regla es secuencial por definición.

```python
class Perceptron:
    def __init__(self, eta=0.1, epocas=25):
        self.eta, self.epocas = eta, epocas
    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), X]
        self.theta_ = np.zeros(Xb.shape[1]); self.errores_ = []
        for _ in range(self.epocas):
            fallos = 0
            for xi, yi in zip(Xb, y):
                err = yi - (xi @ self.theta_ >= 0)        # error TRAS el escalón
                self.theta_ += self.eta * err * xi
                fallos += int(err != 0)
            self.errores_.append(fallos)
        return self
    def predict(self, X):
        return (np.c_[np.ones(len(X)), X] @ self.theta_ >= 0).astype(int)
```

```python
class Adaline:
    def __init__(self, eta=0.01, epocas=25):
        self.eta, self.epocas = eta, epocas
    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), X]
        self.theta_ = np.zeros(Xb.shape[1]); self.costos_ = []
        for _ in range(self.epocas):
            salida = Xb @ self.theta_                      # activación LINEAL
            err = y - salida                               # error ANTES del escalón
            self.theta_ += self.eta * Xb.T @ err / len(y)  # gradiente (batch)
            self.costos_.append((err**2).mean())
        return self
    def predict(self, X):
        return (np.c_[np.ones(len(X)), X] @ self.theta_ >= 0.5).astype(int)
```

Fíjate en el detalle de `predict` en Adaline: el umbral es 0.5 y no 0 porque entrenamos con etiquetas $y \in \{0, 1\}$, así que la salida continua "ideal" para cada clase es 0 ó 1 y el punto medio natural es 0.5. (En la formulación clásica de Widrow–Hoff con etiquetas $\{-1, +1\}$ el umbral vuelve a ser 0 — son convenciones equivalentes.)

```python
Xp, yp = make_blobs(n_samples=220, centers=[[-1.7,-1.3],[1.7,1.3]],
                    cluster_std=1.0, random_state=SEMILLA)
Xp_std = StandardScaler().fit_transform(Xp)
```

**¿Por qué estandarizamos antes de entrenar?** No es un ritual: el `StandardScaler` transforma cada feature a media 0 y desviación estándar 1 ($x' = (x - \bar{x})/\sigma$, el *z-score* de estadística), y es el método de escalado por defecto recomendado en preprocesamiento de ML salvo razón específica en contra (Albon, cap. 4). La razón geométrica del valle alargado ya la vimos en 8.2; lo nuevo aquí es que las features se **combinan** en la suma $\theta^\top x$ con parámetros que se inicializan como números pequeños, y sin escalar esos parámetros quedan desproporcionados frente a los valores de entrada.

:::caution[ERROR TÍPICO]
Mismo leakage que en la regresión: fit solo con train (ver §5). Y si tus datos tienen *outliers* fuertes, recuerda que media y desviación son sensibles a ellos: `RobustScaler` (mediana y rango intercuartílico) es la alternativa robusta (Albon, cap. 4).
:::

```python
per = Perceptron().fit(Xp_std, yp)
ada = Adaline(eta=0.05).fit(Xp_std, yp)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0))
axes[0].plot(range(1, 26), per.errores_, "o-", color=AZUL, ms=3)
axes[0].set(title="Perceptrón: instancias mal clasificadas", xlabel="época", ylabel="errores")
axes[1].plot(range(1, 26), ada.costos_, "s-", color=MORADO, ms=3)
axes[1].set(title="Adaline: costo MSE (baja suavemente)", xlabel="época", ylabel="J(θ)")
plt.tight_layout(); plt.show()
```

![Curvas de entrenamiento del perceptrón y de Adaline](../../../assets/figuras/fig_p058.png)

*Figura 11.1 — Izquierda: errores del perceptrón por época, una curva discreta y dentada que sube y baja sin patrón suave. Derecha: costo MSE de Adaline, que desciende de forma continua y monótona desde ~0.5 hasta ~0.07 en 25 épocas, la firma del descenso de gradiente sobre un costo convexo.*

Las dos curvas cuentan historias distintas: la del perceptrón es **discreta y dentada** (número entero de fallos por época, que puede subir y bajar), la de Adaline es **continua y monótonamente decreciente** si $\eta$ es adecuado. Esa suavidad es la firma del descenso de gradiente sobre una función de costo convexa.

**El learning rate en Adaline sí es crítico.** Como $J$ es cuadrática, el descenso de gradiente converge solo si $\eta$ es menor que un umbral que depende de la curvatura de $J$ (técnicamente, $\eta < 2/\lambda_{\max}$, donde $\lambda_{\max}$ es el mayor autovalor de la matriz Hessiana $\propto X^\top X / n$). Tres regímenes que puedes verificar tú mismo con código adicional:

```python
# Experimento ADICIONAL: el learning rate gobierna la convergencia de Adaline
for g in [0.0001, 0.05, 1.5]:
    ada_g = Adaline(eta=g, epocas=25).fit(Xp_std, yp)
    print(f"eta={g:<8} costo época 1={ada_g.costos_[0]:.4f}"
          f"  costo época 25={ada_g.costos_[-1]:.4f}")
```

Con $\eta$ minúsculo (0.0001) el costo baja de forma desesperantemente lenta — convergencia garantizada pero impráctica. Con $\eta$ adecuado (0.05) baja rápido y suave. Con $\eta$ excesivo (1.5), cada paso **sobrepasa** el mínimo y rebota cada vez más lejos: el costo *aumenta* época tras época (divergencia). Esta es otra razón por la que el escalado importa: con features estandarizadas, la curvatura de $J$ es parecida en todas las direcciones y el rango de $\eta$ "buenos" es amplio y predecible; sin escalar, puede no existir un $\eta$ que funcione bien en todas las direcciones a la vez. Elegir el learning rate sigue siendo, hoy, uno de los hiperparámetros más sensibles del deep learning: dos entrenamientos que difieren solo en el learning rate pueden dar resultados dramáticamente distintos (Huyen, cap. 6).

```python
logr = LogisticRegression().fit(Xp_std, yp)
fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0))
for ax, m, t in zip(axes, [per, ada, logr], ["Perceptrón", "Adaline", "Logística"]):
    frontera_decision(m, Xp_std, yp, ax=ax, titulo=t)
plt.tight_layout(); plt.show()
print("Las tres fronteras son lineales y casi idénticas en datos separables;")
print("lo que cambia es CÓMO se llega a ellas (la actividad de la Clase 6).")
```

**Salida**

```text
Las tres fronteras son lineales y casi idénticas en datos separables;
lo que cambia es CÓMO se llega a ellas (la actividad de la Clase 6).
```

![Fronteras de decisión de perceptrón, Adaline y regresión logística](../../../assets/figuras/fig_p058_1.png)

*Figura 11.2 — Fronteras de decisión de los tres clasificadores sobre los mismos dos blobs separables: las tres son rectas casi idénticas que dividen el plano en una región azul y otra roja. Lo que distingue a los algoritmos no es la frontera final sino el camino para llegar a ella.*

| | Perceptrón | Adaline | Regresión logística |
|---|---|---|---|
| **Activación al entrenar** | Escalón (no diferenciable) | Lineal (identidad) | Sigmoide |
| **Error medido sobre** | La clase predicha | La salida continua $z$ | La probabilidad $\sigma(z)$ |
| **Función de costo** | Nº de errores (implícita) | Suma de cuadrados (MSE) | Entropía cruzada |
| **Actualización** | Solo cuando se equivoca | Gradiente sobre todo el batch | Gradiente sobre el batch |
| **Convergencia** | Garantizada solo si los datos son linealmente separables; si no, oscila para siempre | Siempre converge (con $\eta$ adecuado), aun sin separabilidad | Siempre converge; además da probabilidades |

:::caution[ERROR TÍPICO]
El perceptrón no converge con datos no separables: como solo corrige al fallar y nunca minimiza un costo global, los errores por época oscilan sin estabilizarse. Adaline lo arregló introduciendo la idea más importante de la historia de las redes: **optimizar una función de costo diferenciable con gradiente**. La logística refina Adaline cambiando MSE por entropía cruzada, y las redes apilan estas neuronas.
:::

**Adaline es el puente.** Mira la cadena de sustituciones — cada paso cambia *una sola pieza*:

1. **Adaline → regresión logística:** sustituye la identidad $g(z) = z$ por la sigmoide $\sigma(z) = 1/(1+e^{-z})$, y el MSE por la entropía cruzada. La estructura de la actualización ($\theta \leftarrow \theta + \eta \sum (y_i - g(z_i)) x_i$) ¡es formalmente la misma! Solo cambia qué es $g$. Y la entropía cruzada no es un capricho: con la sigmoide, el MSE deja de ser convexo y produce gradientes que se desvanecen cuando la neurona está muy equivocada; la entropía cruzada restaura la convexidad y mantiene gradientes grandes justo cuando más se necesitan. Por eso en clasificación binaria con redes se usa `binary_crossentropy` como pérdida estándar y MSE queda para regresión.
2. **Adaline → neurona de una red moderna:** la "unidad" de cualquier red neuronal actual es exactamente esto: toma entradas, multiplica cada una por un peso, suma junto con un sesgo, y pasa el resultado por una función de activación. Una red *feedforward* — también llamada **perceptrón multicapa**, nombre que homenajea a esta clase — no es más que capas de estas unidades conectadas en serie.
3. **Descenso de gradiente → backpropagation:** entrenar una red es repetir el ciclo de Adaline a escala: propagar hacia delante, comparar con el valor real mediante una función de pérdida, y recorrer la red hacia atrás calculando cuánto contribuyó cada parámetro al error para ajustarlo. *Backpropagation* es, literalmente, la regla de la cadena aplicada al gradiente que acabamos de derivar a mano.

## 11.3 · El muro: XOR no es linealmente separable

El golpe histórico (Minsky y Papert, 1969): ninguna neurona lineal puede aprender el XOR. Comprobémoslo con nuestro propio perceptrón — y guardemos el resultado, porque la sección 12 lo resuelve:

```python
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([0, 1, 1, 0])                  # XOR: distinto -> 1
per_xor = Perceptron(epocas=60).fit(X_xor, y_xor)
print("errores por época (últimas 12):", per_xor.errores_[-12:])
print("predicciones:", per_xor.predict(X_xor), "vs reales:", y_xor)
fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.9))
axes[0].plot(per_xor.errores_, color=ROJO, lw=1.4)
axes[0].set(title="Perceptrón en XOR: oscila, nunca converge",
            xlabel="época", ylabel="errores")
axes[1].scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor, cmap="coolwarm",
                s=220, edgecolor="k")
for xi, yi, et in zip(X_xor[:, 0], X_xor[:, 1], y_xor):
    axes[1].annotate(et, (xi, yi), ha="center", va="center", fontsize=9,
                     weight="bold", color="white")
axes[1].set(title="No existe UNA recta que separe los 1 de los 0",
            xlim=(-.5, 1.5), ylim=(-.5, 1.5))
plt.tight_layout(); plt.show()
```

**Salida**

```text
errores por época (últimas 12): [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
predicciones: [1 1 0 0] vs reales: [0 1 1 0]
```

![El perceptrón frente a XOR: oscilación y puntos no separables](../../../assets/figuras/fig_p060.png)

*Figura 11.3 — Izquierda: los errores por época del perceptrón en XOR se clavan en 4 y permanecen ahí durante 60 épocas, sin converger jamás. Derecha: los cuatro puntos de XOR, con los 1 (rojo) y los 0 (azul) en esquinas opuestas, de modo que ninguna recta única puede separarlos.*

La gráfica no es una opinión: se puede **demostrar** que no existe la recta.

:::tip[NIVEL EXPERTO]
*Demostración de que XOR no es linealmente separable* (la pedimos con frecuencia en examen). Supón que existieran $\theta_0, \theta_1, \theta_2$ tales que el escalón sobre $\theta_0 + \theta_1 x_1 + \theta_2 x_2$ acierta los cuatro puntos. Entonces: (i) $(0,0)\to 0$ exige $\theta_0 < 0$; (ii) $(0,1)\to 1$ exige $\theta_0 + \theta_2 \geq 0$; (iii) $(1,0)\to 1$ exige $\theta_0 + \theta_1 \geq 0$; (iv) $(1,1)\to 0$ exige $\theta_0 + \theta_1 + \theta_2 < 0$. Sumando (ii) y (iii): $2\theta_0 + \theta_1 + \theta_2 \geq 0$, es decir, $\theta_1 + \theta_2 \geq -2\theta_0$. Pero (iv) dice $\theta_1 + \theta_2 < -\theta_0$, así que $-2\theta_0 \leq \theta_1 + \theta_2 < -\theta_0$, lo que implica $-2\theta_0 < -\theta_0$, o sea $\theta_0 > 0$ — contradicción directa con (i). No hay tal recta. ∎ — Ojo: el muro no es exclusivo del perceptrón. Adaline y la regresión logística también producen fronteras lineales, así que **ninguno de los tres** puede resolver XOR. El problema no es el algoritmo de entrenamiento sino la **familia de hipótesis** (hiperplanos).
:::

El impacto histórico de este resultado fue desproporcionado respecto a su contenido matemático: el libro *Perceptrons* de Minsky y Papert (1969) contribuyó a desviar la financiación de la investigación en redes neuronales durante más de una década (el primer "invierno" de las redes). La ironía es que la solución ya se intuía — apilar capas — pero faltaba el algoritmo práctico para entrenarlas (backpropagation, popularizado en 1986) y faltaba el hardware. Cuando ambos llegaron, las capas ocultas resultaron ser exactamente lo que el nombre sugiere: transformaciones sucesivas de las features de entrada hacia una representación donde el problema **sí** es separable, que la capa de salida remata (Albon, cap. 20).

:::note[CONCEPTO CLAVE]
Los errores nunca llegan a 0 ni se estabilizan: el teorema de convergencia del perceptrón exige separabilidad lineal, y XOR no la tiene. La salida histórica tampoco fue mágica: apilar neuronas con activaciones no lineales (Clase 7) crea *features* intermedias — como $x_1 \cdot x_2$ — en cuyo espacio XOR sí es separable. Ese es el puente exacto entre esta clase y la siguiente. (Comprobación inmediata: con la feature extra $x_3 = x_1 x_2$, el plano $x_1 + x_2 - 2x_3 - 0.5 = 0$ separa XOR perfectamente. Una capa oculta *aprende* transformaciones de este tipo en lugar de exigir que las diseñemos a mano.)
:::

:::note[PRACTÍCALO]
Ejercicio. Perceptrón con $\theta = (0, -1, 0.5)$ (incluye sesgo), $\eta = 1$. Llega $x = (1, 1, 1)$ con $y = 1$. ¿Predicción y nuevo $\theta$?

<details>
<summary>Ver solución</summary>

Solución: $z = 0\cdot 1 + (-1)\cdot 1 + 0.5\cdot 1 = -0.5 \to \hat{y} = 0$; $\text{err} = 1 - 0 = 1$. $\theta \leftarrow \theta + \eta\cdot\text{err}\cdot x = (1, 0, 1.5)$. Reintenta: $z = 2.5 \to \hat{y} = 1$ ✓. La regla empujó el hiperplano hacia el positivo mal clasificado.

</details>
:::

:::note[PRACTÍCALO]
Ejercicio adicional. Con el mismo punto de partida, repite el ejercicio para **Adaline** con $\eta = 0.1$ y el mismo ejemplo $x = (1,1,1)$, $y = 1$ (actualización con una sola instancia). Pista: ahora el error se mide **antes** del escalón.

<details>
<summary>Ver solución</summary>

Solución: $z = -0.5$; $\text{err} = y - z = 1 - (-0.5) = 1.5$ (¡un número real, no $\pm 1$!). $\theta \leftarrow \theta + \eta\cdot\text{err}\cdot x = (0, -1, 0.5) + 0.15\cdot(1,1,1) = (0.15, -0.85, 0.65)$. Observa la diferencia de carácter: el perceptrón da un golpe de tamaño fijo $\eta x$; Adaline da un golpe **proporcional a cuán equivocada** está la salida continua, y seguiría ajustando (cada vez menos) incluso después de que la clase predicha ya fuera correcta, porque $z$ todavía no vale exactamente 1.

</details>
:::

## Aplicaciones reales

- **Baselines en producción.** Un modelo lineal entrenado con SGD (la esencia de Adaline) sigue siendo el primer modelo que un equipo serio pone en producción: es fácil de desplegar, de depurar y sirve de vara de medir para cualquier modelo complejo posterior. Regla: empieza por el modelo más simple (ver §8.2).
- **Clasificación de texto a gran escala.** Filtros de spam y clasificadores de documentos con millones de features dispersas usan modelos lineales online tipo perceptrón/SGD porque procesan cada ejemplo en microsegundos y se actualizan al vuelo con datos nuevos — el carácter *online* del perceptrón, que parecía una reliquia, es exactamente lo que piden los *streams* de datos modernos.
- **Sistemas con latencia estricta.** Cuando la predicción debe salir en milisegundos (pujas publicitarias, scoring en tiempo real), una neurona lineal — un producto punto y un umbral — es imbatible en coste computacional.
- **Deep learning.** Cada una de los miles de millones de unidades de una red moderna es estructuralmente la neurona de esta clase: suma ponderada + sesgo + activación (Albon, cap. 20). Entender Adaline a mano es entender, en miniatura, qué hace cada parámetro de un transformer durante el entrenamiento.

## Errores comunes y malinterpretaciones

- **"El perceptrón no convergió, debo bajar el learning rate."** No: con datos no separables el perceptrón no converge con *ningún* $\eta$ (y con datos separables e inicialización en ceros, $\eta$ ni siquiera cambia la trayectoria de predicciones). El learning rate es la palanca de Adaline y del gradiente, no del perceptrón.
- **"Adaline clasifica con activación lineal, así que mide el error igual que el perceptrón."** Falso: la diferencia ES dónde se mide el error. Perceptrón: tras el escalón (error discreto $\in \{-1,0,+1\}$). Adaline: antes del escalón (error continuo). El escalón en Adaline existe solo en `predict`, nunca en `fit`.
- **"XOR demuestra que el perceptrón es un mal algoritmo."** No: demuestra que los **hiperplanos** son una familia de hipótesis limitada. Adaline y la logística chocan contra el mismo muro. La salida es cambiar la representación (features no lineales o capas ocultas), no el optimizador.
- **Escalar con estadísticas de todo el dataset antes del split.** Regla: divide primero, ajusta solo con train (ver §5).
- **Olvidar el término de sesgo.** Sin el 1 inicial en $x$, el hiperplano está obligado a pasar por el origen y el modelo pierde capacidad sin razón. Es el error de implementación más frecuente al programar estas clases desde cero.
- **Usar MSE con sigmoide "porque funcionó en Adaline".** Con activación sigmoide el MSE pierde la convexidad y produce gradientes diminutos en los errores grandes; para clasificación, entropía cruzada (Albon, cap. 20).

## Conexiones con otros temas

- **Hacia atrás — regresión lineal (clases anteriores):** Adaline con activación identidad y costo MSE *es* una regresión lineal entrenada por gradiente; si resolviéramos $\partial J/\partial\theta = 0$ en forma cerrada obtendríamos las ecuaciones normales. La novedad es el método iterativo, que escala a donde la forma cerrada no llega.
- **Hacia delante — regresión logística:** misma estructura de actualización, cambiando identidad→sigmoide y MSE→entropía cruzada; gana probabilidades calibradas y una interpretación estadística (máxima verosimilitud).
- **Clase 7 — redes neuronales:** apilar estas neuronas con activaciones no lineales resuelve XOR y cualquier frontera continua (teorema de aproximación universal); el entrenamiento es el gradiente de Adaline encadenado por la regla de la cadena (backpropagation) (Albon, cap. 20).
- **SVM (más adelante):** el perceptrón encuentra *un* hiperplano separador cualquiera; la SVM encuentra el de **margen máximo** — la cantidad $\rho$ que aparece en el teorema de convergencia deja de ser un supuesto y pasa a ser el objetivo a maximizar.
- **Preprocesamiento y pipelines:** la disciplina de `fit` en train / `transform` en test es el mismo patrón que gobierna todo el pipeline de features en producción (ver §5).
- **MLOps:** las estadísticas de escalado calculadas en entrenamiento se reutilizan en inferencia; si la distribución de los datos cambia (*drift*), esas estadísticas quedan obsoletas y hay que reentrenar (Huyen, cap. 5) — primer contacto del curso con el mantenimiento de modelos vivos.

## Ideas clave para recordar

1. Perceptrón y Adaline calculan la misma pre-activación $z = \theta^\top x$; **toda** la diferencia está en dónde se mide el error: tras el escalón (perceptrón) o antes (Adaline).
2. El perceptrón actualiza solo al fallar, con error discreto $\pm 1$; no minimiza ningún costo explícito y su convergencia está garantizada **únicamente** con datos linealmente separables (teorema de Novikoff: a lo sumo $(R/\rho)^2$ errores).
3. Adaline introduce LA idea fundacional de las redes: una función de costo **diferenciable** (MSE) minimizada por **descenso de gradiente**. Converge siempre con $\eta$ adecuado, haya o no separabilidad.
4. El learning rate en Adaline tiene tres regímenes: lento (η minúsculo), correcto (baja suave) y divergente (η grande: el costo sube). En el perceptrón con inicialización en ceros, η es irrelevante.
5. Estandarizar features (media 0, desviación 1) es prerrequisito práctico del gradiente: iguala la curvatura del costo en todas las direcciones (Albon, cap. 4).
6. La cadena Adaline → logística → red neuronal cambia una pieza por paso: activación identidad → sigmoide; MSE → entropía cruzada; una neurona → capas de neuronas con backpropagation (Albon, cap. 20).
7. XOR no es linealmente separable (demostrable en cuatro desigualdades) y bloquea a *cualquier* clasificador lineal, no solo al perceptrón. La solución es cambiar la representación: features no lineales o capas ocultas (Clase 7).

## Preguntas de estudio

1. **¿Qué calculan en común el perceptrón y Adaline, y en qué difieren exactamente?** — *Ambos calculan la pre-activación $z = \theta^\top x$; difieren en dónde miden el error para actualizar $\theta$: el perceptrón sobre la clase predicha (tras el escalón) y Adaline sobre la salida continua $z$ (antes del escalón), lo que le da una función de costo diferenciable.*
2. **Enuncia el teorema de convergencia del perceptrón y sus dos condiciones.** — *Si los datos son linealmente separables con margen $\rho$ y todos los ejemplos tienen norma acotada por $R$, el perceptrón comete a lo sumo $(R/\rho)^2$ errores antes de separar perfectamente. Sin separabilidad lineal no hay garantía: oscila indefinidamente.*
3. **¿Por qué el learning rate es crítico en Adaline pero casi irrelevante en el perceptrón (con $\theta$ inicial en ceros)?** — *En el perceptrón, cambiar $\eta$ solo reescala $\theta$ y el escalón es invariante a escalados positivos, así que las predicciones no cambian. En Adaline, $\eta$ determina el tamaño de los pasos sobre la superficie de costo: demasiado grande sobrepasa el mínimo y diverge; demasiado pequeño converge con lentitud impráctica.*
4. **¿Qué pasa si entrenas Adaline sin estandarizar features que están en escalas muy distintas?** — *La superficie de costo se vuelve un valle alargado: ningún $\eta$ único funciona bien en todas las direcciones, el gradiente zigzaguea o diverge, y las features de mayor escala dominan la suma $\theta^\top x$ sin merecerlo. Estandarizar (media 0, desviación 1) iguala las curvaturas y estabiliza el entrenamiento.*
5. **¿Por qué decimos que Adaline es "el puente" hacia la regresión logística y las redes?** — *Porque la estructura de su actualización por gradiente se conserva: la logística solo sustituye la identidad por la sigmoide y el MSE por entropía cruzada; las redes apilan unidades idénticas a Adaline (suma ponderada + sesgo + activación) y extienden su gradiente con la regla de la cadena (backpropagation).*
6. **Demuestra que XOR no es linealmente separable.** — *Las cuatro condiciones del escalón implican: $\theta_0 < 0$; $\theta_0 + \theta_1 \geq 0$; $\theta_0 + \theta_2 \geq 0$; $\theta_0 + \theta_1 + \theta_2 < 0$. Sumando la segunda y la tercera: $2\theta_0 + \theta_1 + \theta_2 \geq 0$; restando la cuarta se obtiene $\theta_0 > 0$, contradicción.*
7. **¿Resuelve Adaline (o la regresión logística) el problema XOR? ¿Por qué?** — *No: ambos producen fronteras lineales igual que el perceptrón. El muro de XOR es de la familia de hipótesis (hiperplanos), no del algoritmo de entrenamiento. Se supera con features no lineales (p. ej. $x_1 x_2$) o capas ocultas.*
8. **En el código de Adaline, ¿por qué `predict` umbraliza en 0.5 y el perceptrón en 0?** — *Porque Adaline entrena con etiquetas $\{0,1\}$ y su salida continua ideal es 0 ó 1, cuyo punto medio es 0.5; el perceptrón umbraliza $z$ directamente en 0 por definición del escalón. Con la convención clásica de etiquetas $\{-1,+1\}$, el umbral de Adaline también sería 0.*
9. **¿Qué error de preprocesamiento constituye data leakage al usar `StandardScaler` y cómo se evita?** — *Calcular las estadísticas sobre todo el dataset antes del split; se evita con `fit` del scaler solo en train y `transform` en test y producción (ver §5).*
10. **¿Qué diferencia hay entre la actualización "batch" de nuestro Adaline y el SGD que usan las redes modernas?** — *Adaline batch calcula el gradiente con todos los ejemplos en cada paso; SGD lo estima con una instancia o un mini-lote, lo que abarata cada paso y escala a datasets enormes a costa de pasos más ruidosos. Como el costo de Adaline es convexo, ambos llegan al mismo mínimo; en redes profundas (costo no convexo), SGD y sus variantes (momentum, RMSProp, Adam) son el estándar (Albon, cap. 20).*
