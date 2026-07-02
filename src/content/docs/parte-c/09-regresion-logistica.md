---
title: "9 · Regresión logística (Clase 3)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 3 del curso · 3 figuras · 2 ejercicios"
---


:::note[DE LAS DIAPOSITIVAS]
«Pese a su nombre, y aunque fuertemente relacionada con la regresión lineal, resuelve un problema de clasificación binaria» ($\hat{y} \in \{0,1\}$). Se usa para modelar la probabilidad posterior de pertenecer a una clase: $p(\text{fraude}=\text{sí} \mid \text{ip}, \text{monto}, \text{origen})$, $p(\text{enfermedad}=\text{sí} \mid \text{bpm}, \text{bmi}, \text{fuma}\ldots)$.
:::

La idea: tomar la misma combinación lineal $z = X\theta$ de la regresión lineal y pasarla por la **función logística**, que aplasta cualquier real al rango $(0, 1)$ para poder leerlo como probabilidad:

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad P(y_i = 1 \mid x_i) = \sigma(\theta^\top x_i) = \frac{1}{1 + e^{-\theta^\top x_i}}$$

Esta es exactamente la formulación que usa Albon (cap. 16): un modelo lineal "envuelto" en la sigmoide para que la salida pueda interpretarse como probabilidad, con la regla de decisión *si $P(y_i=1\mid x_i) > 0.5$, predecir clase 1; si no, clase 0*. Cuando $X\theta = 0$, la salida es $0.5$: esa es la **frontera de decisión** por defecto — un hiperplano, por eso la logística es un **clasificador lineal**. Conviene fijarse en la equivalencia que esto implica: como $\sigma$ es estrictamente creciente, decidir con $\sigma(z) > 0.5$ es exactamente lo mismo que decidir con $z > 0$. La sigmoide no cambia *qué* se predice con el umbral por defecto; cambia *cómo se lee* la salida — como una probabilidad en lugar de un puntaje arbitrario.

Tres propiedades de $\sigma$ que se usan constantemente: es monótona creciente, tiene asíntotas en 0 y 1 (nunca las alcanza, por eso una logística jamás predice probabilidad exactamente 0 o 1 — en teoría: en la práctica, con $|z|$ grande, `predict_proba` sí puede devolver 0.0 o 1.0 por redondeo en coma flotante), y es simétrica respecto al punto $(0, 0.5)$: $\sigma(-z) = 1 - \sigma(z)$.

:::note[CONCEPTO CLAVE]
La inversa de la sigmoide se llama *logit* y revela qué es realmente lineal en este modelo. Despejando $z$ de $p = \sigma(z)$ se obtiene
$$\ln\!\left(\frac{p}{1-p}\right) = \theta^\top x$$
El cociente $p/(1-p)$ son los *odds* (momios): cuántas veces es más probable la clase 1 que la 0. La regresión logística es, literalmente, una **regresión lineal sobre el log-odds**. De ahí salen las dos lecturas de los coeficientes que veremos abajo: $\theta_j$ suma al log-odds, $e^{\theta_j}$ multiplica los odds.
:::

¿Y por qué este modelo sencillo importa tanto en la práctica? Porque es el candidato que Huyen propone explícitamente como primer modelo de todo proyecto de ML en producción: interpretable, rápido de entrenar y fácil de desplegar — el principio «empieza por el modelo más simple» (ver §8.2).

## 9.1 · La función de costo: de la verosimilitud a la entropía cruzada

Cada etiqueta es una moneda cargada con probabilidad $a_i = \sigma(z_i)$. La verosimilitud de todo el dataset es el producto de Bernoullis, y maximizarla equivale a maximizar su logaritmo (las diapositivas hacen esta derivación paso a paso). Reconstruyamos esa derivación completa, porque es de las más importantes del curso:

**Paso 1 — una observación.** Si $y_i \in \{0,1\}$ y el modelo asigna $a_i = P(y_i = 1 \mid x_i)$, la probabilidad de observar la etiqueta real se escribe en una sola expresión con el truco de la Bernoulli:

$$P(y_i \mid x_i; \theta) = a_i^{\,y_i}(1 - a_i)^{1 - y_i}$$

(compruébalo: si $y_i = 1$ queda $a_i$; si $y_i = 0$ queda $1 - a_i$).

**Paso 2 — todo el dataset.** Asumiendo observaciones independientes, la verosimilitud es el producto:

$$L(\theta) = \prod_{i=1}^{n} a_i^{\,y_i}(1 - a_i)^{1 - y_i}$$

**Paso 3 — logaritmo.** Un producto de $n$ números en $(0,1)$ colapsa a cero numéricamente (*underflow*) y es horrible de derivar. Como el logaritmo es monótono, maximizar $L$ equivale a maximizar $\ln L$, que convierte el producto en suma:

$$\ell(\theta) = \sum_{i=1}^{n} \left[ y_i \ln a_i + (1 - y_i)\ln(1 - a_i) \right]$$

**Paso 4 — de maximizar a minimizar.** En la práctica se minimiza la log-verosimilitud negativa promedio — la **entropía cruzada binaria** (*binary cross-entropy*, BCE), tal como aparece en las diapositivas de las Clases 3 y 4:

$$J(\theta) = -\frac{1}{n}\sum_{i=1}^{n} \left[ y_i \ln a_i + (1 - y_i)\ln(1 - a_i) \right], \qquad a_i = \sigma(\theta^\top x_i)$$

Lee la fórmula con calma: para una observación con $y_i = 1$ el costo es $-\ln a_i$, que vale 0 si el modelo dijo $a_i = 1$ y **tiende a infinito** si dijo $a_i \to 0$. La entropía cruzada castiga sin piedad estar *confiado y equivocado* — esa es su personalidad, y es la razón por la que produce probabilidades honestas.

**¿Y por qué no usar el MSE de la sección anterior?** Es la pregunta natural — ya teníamos una pérdida que funcionaba — y la respuesta tiene dos partes:

1. **Convexidad.** Con $a_i = \sigma(\theta^\top x_i)$, la pérdida $J_{\text{MSE}}(\theta) = \frac{1}{n}\sum_i (a_i - y_i)^2$ deja de ser convexa en $\theta$: la sigmoide dentro del cuadrado crea mesetas y puede crear mínimos locales, así que el descenso de gradiente pierde su garantía de llegar al óptimo global. La BCE, en cambio, sí es convexa para la logística (reescríbela como $J = \frac{1}{n}\sum_i [\ln(1 + e^{z_i}) - y_i z_i]$, suma de funciones convexas de $z_i = \theta^\top x_i$, que es lineal en $\theta$): un solo valle, un solo mínimo.
2. **Gradientes que se apagan.** El gradiente del MSE por observación es $2\,(a_i - y_i)\,\sigma'(z_i)\,x_i$, y arrastra el factor $\sigma'(z_i) \le 0.25$ que se anula cuando $|z_i|$ es grande. Consecuencia perversa: si el modelo está *muy seguro y muy equivocado* (por ejemplo $z_i = -8$ cuando $y_i = 1$), $\sigma'(z_i) \approx 0$ y el gradiente casi no corrige — el modelo no aprende precisamente de sus peores errores. Con la BCE ese factor se cancela (lo veremos en 9.2) y el gradiente queda proporcional al error puro $a_i - y_i$.

:::caution[ERROR TÍPICO]
"La logística es como la lineal, así que la entreno con MSE." No: con la sigmoide, el MSE rompe la convexidad y apaga el gradiente justo donde el modelo más se equivoca. La pareja correcta es sigmoide + entropía cruzada — y no es una convención arbitraria, es la consecuencia directa de la máxima verosimilitud sobre Bernoullis que acabamos de derivar.
:::

:::tip[NIVEL EXPERTO]
No hay fórmula cerrada para el mínimo de $J$ (no es la ecuación normal): se resuelve con descenso de gradiente u optimizadores de segundo orden. La joya de la derivación de clase — usando que $\sigma'(z) = \sigma(z)(1-\sigma(z))$ — es que el gradiente queda con exactamente la misma forma que en la lineal:
$$\nabla J = \frac{1}{n} X^\top\!\left(\sigma(X\theta) - y\right)$$
Cambió el modelo, no la receta de optimización. Esa receta reaparecerá idéntica en Adaline y en las redes. En scikit-learn, "optimizador" se dice *solver*: `LogisticRegression` ofrece varios y casi siempre el defecto (`lbfgs`, un método cuasi-Newton) basta, pero con datasets muy grandes conviene cambiar a `sag` (*stochastic average gradient*), que entrena mucho más rápido a costa de ser muy sensible a la escala de las features — estandarizar es obligatorio con él (Albon, cap. 16).
:::

La elección de solver merece una tabla de referencia rápida (la fila de `sag` viene de Albon; el resto es el catálogo estándar de scikit-learn):

| Solver | Penalizaciones que soporta | Cuándo usarlo |
|---|---|---|
| `lbfgs` (defecto) | L2, ninguna | Uso general; maneja softmax multinomial |
| `liblinear` | L1, L2 | Datasets pequeños; multiclase solo vía OvR |
| `newton-cg` | L2, ninguna | Alternativa de segundo orden a `lbfgs` |
| `sag` | L2, ninguna | Datasets muy grandes; exige features estandarizadas |
| `saga` | L1, L2, elastic-net, ninguna | Grandes **y** con penalización L1/elastic-net |

```python
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
z = np.linspace(-7, 7, 300)
axes[0].plot(z, 1/(1+np.exp(-z)), color=AZUL, lw=2)
axes[0].axhline(.5, ls="--", color=GRIS, lw=1); axes[0].axvline(0, ls="--", color=GRIS, lw=1)
axes[0].set(title="σ(z): de un real a una probabilidad", xlabel="z = Xθ", ylabel="σ(z)")
from sklearn.datasets import make_blobs
Xl, yl = make_blobs(n_samples=240, centers=[[-1.6,-1.2],[1.6,1.2]],
                    cluster_std=1.15, random_state=SEMILLA)
logi = LogisticRegression().fit(Xl, yl)
frontera_decision(logi, Xl, yl, ax=axes[1], titulo="Frontera lineal en p = 0.5")
w = logi.coef_[0]; b = logi.intercept_[0]
xs = np.linspace(Xl[:,0].min(), Xl[:,0].max(), 10)
axes[1].plot(xs, -(w[0]*xs + b)/w[1], color="k", lw=2)
plt.tight_layout(); plt.show()
p = logi.predict_proba([[2.0, 1.0]])[0]
print(f"p(y=1 | x=[2,1]) = {p[1]:.3f}")
print("coeficientes:", logi.coef_[0].round(3),
      "→ exp(θj) =", np.exp(logi.coef_[0]).round(2), "(razón de odds por unidad de xj)")
```

**Salida**

```text
p(y=1 | x=[2,1]) = 0.996
coeficientes: [2.128 1.23 ] → exp(θj) = [8.4  3.42] (razón de odds por unidad de xj)
```

![Sigmoide y frontera de decisión lineal](../../../assets/figuras/fig_p051.png)

*Figura 9.1 — Izquierda: la curva sigmoide σ(z) que aplasta cualquier real al rango (0,1), con guías punteadas marcando que σ(0) = 0.5. Derecha: las dos nubes de puntos (azul y roja) generadas con `make_blobs`, separadas por la recta negra donde p = 0.5 — la frontera de decisión lineal de la logística, con cada región sombreada según la clase predicha.*

Nota cómo se dibuja la frontera en el código: de $w_0 x + w_1 y + b = 0$ se despeja $y = -(w_0 x + b)/w_1$ — la ecuación explícita de la recta donde $p = 0.5$. Y la salida ya viene con su interpretación: $e^{\theta_1} = 8.4$ significa que cada unidad adicional de $x_1$ **multiplica por 8.4 los odds** de la clase positiva (manteniendo $x_2$ fija). No dice que la probabilidad suba 8.4 puntos ni que se multiplique por 8.4: dice que la *apuesta* a favor de la clase 1 se vuelve 8.4 veces más fuerte.

:::note[CONCEPTO CLAVE]
Los coeficientes son interpretables: $\theta_j$ es el cambio en el log-odds por unidad de $x_j$; $e^{\theta_j}$ es el factor multiplicativo sobre los odds (la *razón de odds* u *odds ratio*, el lenguaje estándar en medicina y crédito). Para multiclase, la generalización es softmax (una $\sigma$ por clase, normalizadas para sumar 1) — en sklearn, `LogisticRegression` ya lo maneja. Y recuerda: sklearn regulariza por defecto con L2 y parametriza al revés — $C = 1/\alpha$, C pequeño = mucha regularización (ver §7). Dos consecuencias prácticas de esto último: (1) los coeficientes que imprime sklearn están *encogidos* por la regularización — no coinciden con los de un paquete estadístico sin penalización, como `statsmodels`; (2) para comparar magnitudes de coeficientes entre features, estandarízalas antes, o la feature con unidades más pequeñas parecerá artificialmente "más importante".
:::

**Profundización: la regularización como hiperparámetro a ajustar.** Albon (cap. 16) dedica una receta entera a esto: en vez de aceptar el defecto $C=1$ a ciegas, `LogisticRegressionCV` busca el mejor C por validación cruzada de forma eficiente — si a `Cs` le pasas un entero, genera esa cantidad de candidatos en escala logarítmica. McKinney (cap. 13) muestra el mismo flujo sobre el dataset del Titanic y lo complementa con `cross_val_score` para validar a mano cualquier C fijo. Una limitación que Albon señala honestamente: `LogisticRegressionCV` solo busca sobre C, no sobre el *tipo* de penalización (L1 vs L2); para buscar ambas cosas hay que recurrir a `GridSearchCV`.

```python
# Código adicional: ajustar C por validación cruzada (Albon, cap. 16; McKinney, cap. 13)
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

Xl_std = StandardScaler().fit_transform(Xl)          # estandarizar antes de regularizar
logit_cv = LogisticRegressionCV(Cs=10, penalty="l2", cv=5, n_jobs=-1)
logit_cv.fit(Xl_std, yl)
print("mejor C encontrado:", logit_cv.C_)

# validación manual de un C concreto, al estilo McKinney (cap. 13):
scores = cross_val_score(LogisticRegression(C=10), Xl_std, yl, cv=4)
print("accuracy por fold:", scores.round(3))
```

**Profundización: clases desbalanceadas, o cómo deformar la pérdida a propósito.** En fraude o enfermedad rara, la clase positiva puede ser el 1% de los datos y la BCE "democrática" deja que la clase mayoritaria domine el gradiente. `LogisticRegression` trae la solución integrada: `class_weight="balanced"` pondera cada clase de forma inversamente proporcional a su frecuencia:

$$w_j = \frac{n}{k \, n_j}$$

donde $n$ es el total de observaciones, $n_j$ las de la clase $j$ y $k$ el número de clases. Cada término de la entropía cruzada se multiplica por el peso de su clase: equivocarse con la clase rara duele más. Huyen (cap. 4) presenta la misma idea como *class-balanced loss* dentro de la familia del aprendizaje sensible al costo (*cost-sensitive learning*, Elkan 2001): en su forma vainilla el peso es $W_i = N / n_i$, sin el factor $k$. Ambas fórmulas son proporcionales — la de scikit-learn solo añade la normalización $1/k$ para que los pesos promedien 1 y no alteren la escala efectiva de la pérdida — así que no hay contradicción real entre los dos libros, solo una convención de escala. Huyen añade el caso general: si los errores tienen costos asimétricos conocidos (un falso negativo cuesta el doble que un falso positivo), puedes ir más allá de la frecuencia y definir una matriz de costos explícita, aunque eso exige conocer los costos del negocio.

```python
# Código adicional: clases desbalanceadas con class_weight (Albon, cap. 16)
logit_bal = LogisticRegression(class_weight="balanced")
logit_bal.fit(Xl_std, yl)
# 'balanced' aplica w_j = n/(k·n_j): la clase rara pesa más en la pérdida.
# También acepta un dict explícito: class_weight={0: 1, 1: 10}
# si conoces la asimetría de costos de tu negocio (Huyen, cap. 4).
```

:::tip[NIVEL EXPERTO]
Ponderar clases tiene un precio: deforma la pérdida y **descalibra** `predict_proba` — si vas a usar la probabilidad como número, recalibra después (ver 9.3).
:::

## 9.2 · La derivada que hace funcionar todo: σ' = σ(1−σ)

Esa identidad (primer paso de la derivación del gradiente en las diapositivas) es la que colapsa la regla de la cadena y deja el gradiente de la logística con la misma forma que el de la lineal. Antes de verificarla numéricamente, demuéstrala una vez en tu vida — son tres líneas:

$$\sigma'(z) = \frac{d}{dz}\left(1 + e^{-z}\right)^{-1} = \frac{e^{-z}}{(1 + e^{-z})^2} = \underbrace{\frac{1}{1 + e^{-z}}}_{\sigma(z)} \cdot \underbrace{\frac{e^{-z}}{1 + e^{-z}}}_{1 - \sigma(z)} = \sigma(z)\,(1 - \sigma(z))$$

La derivada de la sigmoide se escribe *en términos de la propia sigmoide*: si ya calculaste $a = \sigma(z)$ en el paso hacia adelante, la derivada es un producto gratis $a(1-a)$ — sin exponenciales nuevas. Por eso esta función fue durante décadas la activación favorita de las redes neuronales.

Y ahora la cancelación prometida en 9.1. Para una observación, con $a = \sigma(z)$ y $z = \theta^\top x$, la regla de la cadena sobre la BCE da:

$$\frac{\partial J_i}{\partial a} = -\frac{y}{a} + \frac{1-y}{1-a} = \frac{a - y}{a(1-a)}, \qquad \frac{\partial a}{\partial z} = a(1-a)$$

$$\Rightarrow\; \frac{\partial J_i}{\partial z} = \frac{a-y}{a(1-a)}\cdot a(1-a) = a - y \;\Rightarrow\; \nabla_\theta J_i = (a - y)\,x$$

El denominador que aporta la entropía cruzada y la derivada de la sigmoide son exactamente el mismo factor con signo contrario: se aniquilan, y el gradiente queda proporcional al **error puro** $a - y$, igual que en la regresión lineal. Esta cancelación no es suerte: es la firma de haber elegido la pérdida de máxima verosimilitud correcta para la distribución de salida (Bernoulli ↔ BCE, Gaussiana ↔ MSE). Verificación numérica honesta:

```python
sig = lambda z: 1/(1 + np.exp(-z))
z0, h = 0.7, 1e-6
numerica  = (sig(z0 + h) - sig(z0 - h)) / (2 * h)      # derivada por diferencias
analitica = sig(z0) * (1 - sig(z0))
print(f"numérica: {numerica:.8f} | σ(z)(1-σ(z)): {analitica:.8f}  ✓ coinciden")
print(f"valor máximo de σ': {0.25} (en z=0) — guarda este número para la sección 12")
```

**Salida**

```text
numérica: 0.22171287 | σ(z)(1-σ(z)): 0.22171287  ✓ coinciden
valor máximo de σ': 0.25 (en z=0) — guarda este número para la sección 12
```

:::note[CONCEPTO CLAVE]
El máximo de $\sigma'$ es $0.25$ y ocurre en $z=0$; lejos de ahí, la sigmoide se *satura* y su derivada tiende a cero. En la regresión logística esto no estorba (la BCE cancela el factor), pero cuando encadenes varias sigmoides en una red profunda, esos factores $\le 0.25$ se multiplican capa tras capa y el gradiente se desvanece — el *vanishing gradient* de la sección 12. El número 0.25 que imprime el código es la semilla de esa historia.
:::

## 9.3 · Multiclase con softmax (ejecutado)

```python
X2_ir = X_ir[:, 2:]                                 # pétalo: largo y ancho
soft = LogisticRegression(max_iter=1000).fit(X2_ir, y_ir)
p = soft.predict_proba([[4.8, 1.6]])[0]
print("probabilidades por clase:", p.round(3), "| suman:", p.sum().round(6))
fig, ax = plt.subplots(figsize=(6.0, 3.6))
frontera_decision(soft, X2_ir, y_ir, ax=ax, cmap="viridis",
                  titulo="Softmax sobre iris: 3 regiones, fronteras lineales")
ax.set(xlabel="largo del pétalo", ylabel="ancho del pétalo")
plt.tight_layout(); plt.show()
```

**Salida**

```text
probabilidades por clase: [0.001 0.601 0.397] | suman: 1.0
```

![Softmax sobre iris: tres regiones con fronteras lineales](../../../assets/figuras/fig_p052.png)

*Figura 9.2 — Las tres clases de iris (puntos morados, verde-azulados y amarillos) sobre el plano largo–ancho del pétalo, con el plano partido por el clasificador softmax en tres regiones de color. Obsérvese que las fronteras entre cada par de regiones son rectas: softmax sigue siendo un clasificador lineal.*

Pongamos fórmula a lo que acaba de ejecutarse. Para $K$ clases, el modelo aprende un vector de parámetros $\theta_k$ por clase, calcula $K$ puntajes lineales $z_k = \theta_k^\top x$ y los convierte en distribución con la **función softmax** (Albon, cap. 16):

$$P(y_i = k \mid x_i) = \frac{e^{\theta_k^\top x_i}}{\sum_{j=1}^{K} e^{\theta_j^\top x_i}}$$

La exponencial garantiza positividad, el denominador garantiza que sumen 1 — por eso la salida del código suma exactamente `1.0`. La pérdida se generaliza igual de limpio: la entropía cruzada categórica $J(\theta) = -\frac{1}{n}\sum_i \ln a_{i,y_i}$ (el log de la probabilidad asignada a la clase *correcta* de cada observación). Y con $K=2$ todo colapsa a lo que ya sabes: $\frac{e^{z_1}}{e^{z_1}+e^{z_0}} = \frac{1}{1+e^{-(z_1-z_0)}} = \sigma(z_1 - z_0)$ — la sigmoide es el caso particular binario de softmax.

**Las dos estrategias multiclase — y una discrepancia entre libro y notas que conviene aclarar.** Albon explica que la logística, binaria por naturaleza, se extiende a multiclase por dos caminos:

1. **One-vs-Rest (OvR):** entrenar $K$ clasificadores binarios independientes ("¿es clase $k$ o no?") y quedarse con el más confiado. Simple y paralelizable, pero los $K$ modelos no se coordinan: sus "probabilidades" no suman 1 sin un re-escalado a posteriori.
2. **Multinomial (MLR/softmax):** un único modelo entrenado conjuntamente con la entropía cruzada categórica. Albon destaca una ventaja práctica concreta: las probabilidades de `predict_proba` del multinomial son más fiables — mejor calibradas — que las del OvR.

Ojo con la versión: Albon (2018) afirma que el defecto de `LogisticRegression` era `multi_class="ovr"`, y en su época era cierto. Desde scikit-learn 0.22 el defecto `"auto"` elige **multinomial** siempre que el solver lo permita (y en versiones recientes el parámetro está directamente en vías de desaparición a favor del multinomial). Por eso el código de las notas obtiene softmax sin pedir nada especial. Si reproduces recetas de libros de esa generación, verifica qué estrategia se está usando de verdad: las probabilidades cambian, aunque el accuracy apenas se mueva.

:::tip[NIVEL EXPERTO]
Softmax = una sigmoide generalizada: $K$ puntajes lineales convertidos en una distribución que suma 1 (es la capa de salida multiclase de la Clase 7 y el corazón de la atención de la Clase 8). Las fronteras entre cada par de clases siguen siendo lineales. Detalle de practicante: las probabilidades de la logística están razonablemente calibradas (0.8 significa ≈80% de aciertos); las de bosques o SVM no necesariamente — si vas a usar el número como probabilidad real, mira `CalibratedClassifierCV`. La razón de fondo la da Huyen: la logística es el modelo mejor calibrado de la comparativa clásica de scikit-learn *porque optimiza directamente la pérdida logarítmica* — su objetivo de entrenamiento ya es "di la probabilidad correcta", mientras que un bosque o una SVM optimizan otra cosa y sus puntajes solo conservan el orden.
:::

**Profundización: calibración, la propiedad que casi todos olvidan (Huyen, cap. 6).** Que un modelo esté *calibrado* significa que sus probabilidades se corresponden con frecuencias reales: de todas las veces que predice "70%", el evento ocurre el 70% de las veces. Huyen lo ilustra con un pronóstico deportivo — si un modelo da al equipo A un 70% de ganar pero A gana solo el 60% de los enfrentamientos, el modelo está descalibrado y debería decir 60% — y cita a Nate Silver: la calibración es «una de las pruebas más importantes de un pronóstico — yo diría que la más importante». Sus dos ejemplos de por qué importa en producción:

- **Recomendadores:** si un usuario ve 80% romance y 20% comedia, el sistema que maximiza la probabilidad de clic recomienda *solo* romance; uno calibrado refleja la mezcla real de hábitos (80/20).
- **Predicción de clics en anuncios:** para *rankear* anuncios no necesitas calibración (10% > 8% ordena igual aunque ambos números estén inflados), pero para *estimar cuántos clics tendrás* — y por tanto ingresos — sí: si el modelo dice 10% y la realidad es 5%, tu estimación de clics queda el doble de alta.

Medirla es contar: agrupa las predicciones por probabilidad anunciada $X$, calcula la frecuencia real $Y$ de aciertos en cada grupo, y dibuja $X$ contra $Y$ — el modelo perfecto dibuja la diagonal. Eso hace `sklearn.calibration.calibration_curve`. Para corregirla, el método común es el *Platt scaling*, implementado en `CalibratedClassifierCV` — que, irónicamente, consiste en ajustar una pequeña regresión logística sobre las salidas del modelo descalibrado.

```python
# Código adicional: medir la calibración de un clasificador (Huyen, cap. 6)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

prob_pos = logi.predict_proba(Xl)[:, 1]
frac_real, prob_anunciada = calibration_curve(yl, prob_pos, n_bins=10)
# modelo calibrado ⇒ frac_real ≈ prob_anunciada en cada bin (la diagonal).
# Si no lo está: CalibratedClassifierCV(modelo, method="sigmoid") aplica
# Platt scaling — una mini-logística sobre las salidas del modelo.
```

:::note[PRACTÍCALO]
Ejercicio. Para una instancia, $z = X\theta = 2$. Calcula $\sigma(z)$, los odds y la clase con umbral 0.5.

<details>
<summary>Ver solución</summary>

Solución: $\sigma(2) = 1/(1+e^{-2}) \approx 0.881$ → clase 1. Odds $= p/(1-p) = e^2 \approx 7.39$: "apostar 7.4 a 1 por la clase positiva". Y con $z = 0$ los odds son 1 (50/50): la frontera.

</details>
:::

:::note[PRACTÍCALO]
Ejercicio adicional (softmax a mano). Tres clases con puntajes $z = (2, 1, 0)$. Calcula la distribución softmax.

<details>
<summary>Ver solución</summary>

Solución: $e^2 \approx 7.389$, $e^1 \approx 2.718$, $e^0 = 1$; la suma es $\approx 11.107$, así que $p \approx (0.665,\, 0.245,\, 0.090)$. Observa dos cosas: suman 1, y si sumas una constante a los tres puntajes ($z' = z + c$) la distribución no cambia — softmax solo mira *diferencias* entre puntajes, igual que la sigmoide solo miraba $z_1 - z_0$.

</details>
:::

## 9.4 · El gemelo generativo de la logística: LDA y QDA

La logística que acabamos de ver es **discriminativa**: modela directamente la frontera $P(y\mid x)$ sin preguntarse cómo se distribuyen los datos de cada clase. ESL e ISL la presentan junto a su contraparte **generativa**, el Análisis Discriminante Lineal (LDA), que da el rodeo opuesto: modela cómo es cada clase — $P(x\mid y)$ como una gaussiana — y luego aplica la regla de Bayes para llegar a la predicción, exactamente el mismo esquema que Naive Bayes (sección 10):

$$P(y = k \mid x) = \frac{P(x \mid y = k)\,\pi_k}{\sum_{j} P(x \mid y = j)\,\pi_j}$$

donde $\pi_k = P(y=k)$ es la probabilidad *a priori* de la clase (en la práctica, su frecuencia en el train). La diferencia con Naive Bayes es el supuesto: NB asume que las variables son independientes dentro de cada clase; LDA permite que estén correlacionadas, pero asume que todas las clases comparten la misma matriz de covarianza $\Sigma$. Con ese supuesto, los términos cuadráticos de las gaussianas se cancelan al comparar clases y la frontera de LDA sale **recta** — igual que la logística, pero por un camino totalmente distinto. Si relajamos la covarianza común y dejamos que cada clase tenga la suya propia ($\Sigma_k$), obtenemos QDA, cuya frontera es curva (cuadrática). El precio se paga en parámetros: con $d$ features, una matriz de covarianza tiene $d(d+1)/2$ entradas libres; LDA estima una sola, QDA estima una *por clase* — con pocas muestras, esa varianza extra puede costar más de lo que la frontera curva aporta. Comparemos los tres sobre los mismos datos:

```python
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(SEMILLA)

# dos clases gaussianas en 2D con covarianzas DISTINTAS
X0 = rng.multivariate_normal([0, 0],   [[1, 0.3], [0.3, 1]], 150)
X1 = rng.multivariate_normal([2.5,2.5],[[2,-0.8],[-0.8,1]], 150)
Xg = np.vstack([X0, X1]); yg = np.array([0]*150 + [1]*150)
modelos = [("Logistica (discriminativa)", LogisticRegression()),
           ("LDA (generativa, recta)",     LinearDiscriminantAnalysis()),
           ("QDA (generativa, curva)",      QuadraticDiscriminantAnalysis())]
xx, yy = np.meshgrid(np.linspace(-3,7,300), np.linspace(-3,7,300))
grid = np.c_[xx.ravel(), yy.ravel()]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
for ax, (nombre, modelo) in zip(axes, modelos):
    modelo.fit(Xg, yg)
    Z = modelo.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=.2, cmap="coolwarm")
    ax.scatter(X0[:,0], X0[:,1], s=6, color=AZUL)
    ax.scatter(X1[:,0], X1[:,1], s=6, color=NARANJA)
    ax.set_title(nombre, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()
```

![Comparación de fronteras: logística, LDA y QDA](../../../assets/figuras/fig_p053.png)

*Figura 9.3 — Los mismos datos gaussianos de dos clases (azul y naranja) clasificados por tres modelos: la logística y LDA producen fronteras rectas casi idénticas, mientras que QDA — que estima una matriz de covarianza por clase — dibuja una frontera curva que se adapta a las covarianzas distintas de cada nube.*

:::tip[NIVEL EXPERTO]
El que LDA y logística den fronteras casi iguales no es casualidad: ambas son clasificadores lineales, solo que LDA llega ahí modelando las clases y la logística modelando la frontera (de hecho, bajo los supuestos gaussianos de LDA, el log-odds resultante es exactamente lineal en $x$ — los dos modelos comparten *forma funcional* y difieren en *cómo estiman* los parámetros). ¿Cuál elegir? El resultado clásico de Ng y Jordan (2002) lo resuelve: los modelos generativos (LDA, Naive Bayes) alcanzan su error asintótico con menos datos, así que con muestras pequeñas suelen ganar; los discriminativos (logística) necesitan más datos pero llegan a un error asintótico más bajo cuando los supuestos generativos no se cumplen. Es el mismo dilema generativo–discriminativo de la sección 10, ahora concreto. Y QDA recuerda el trade-off sesgo–varianza: su frontera curva ajusta mejor cuando las covarianzas difieren de verdad, a costa de estimar muchos más parámetros.
:::

## Aplicaciones reales

*Síntesis de Huyen (caps. 4 y 6), Albon (cap. 16) y McKinney (cap. 13).*

- **Detección de fraude.** El ejemplo con el que abre la sección es también el caso canónico de clases desbalanceadas: la inmensa mayoría de transacciones son legítimas. La receta completa de esta sección aplica de principio a fin: `class_weight` o costos explícitos en la pérdida, métricas distintas del accuracy (sección 6) y, si el banco usa la probabilidad para decidir cuánto retener, recalibración posterior.
- **Predicción de clics (CTR) y pricing de publicidad.** El ejemplo de Huyen: para ordenar anuncios basta el ranking, pero para estimar ingresos esperados las probabilidades deben ser frecuencias reales — y la logística, que optimiza directamente la pérdida logarítmica, es de los pocos modelos que las da razonablemente calibradas de fábrica. No es casual que durante años fuera el caballo de batalla de los sistemas de anuncios a escala industrial, entrenada con solvers estocásticos tipo `sag`/`saga` sobre cientos de millones de filas.
- **Medicina y crédito: donde el odds ratio es el idioma oficial.** En epidemiología, "fumar multiplica por 3 los odds de la enfermedad" es exactamente $e^{\theta_j} = 3$; en riesgo crediticio, los reguladores exigen poder explicar cada rechazo, y un modelo cuyo coeficiente se lee directamente como factor de riesgo pasa auditorías que una red neuronal no pasa. La interpretabilidad no es un lujo académico: a menudo es un requisito legal.
- **Primer modelo de cualquier sistema de ML en producción.** El «empieza simple» de §8.2: si la red profunda no supera con claridad a tu logística, el problema no era el modelo.
- **Análisis tabular cotidiano.** McKinney cierra su libro con el flujo pandas → NumPy → `LogisticRegression` sobre el Titanic: imputar, codificar, `fit`, `predict`, `cross_val_score`. Es el patrón de trabajo diario del analista que da el salto a ML: la logística es casi siempre la primera puerta.

## Errores comunes y malinterpretaciones

*Síntesis de Albon (cap. 16) y Huyen (caps. 4 y 6).*

- **Leer $\theta_j$ como "cambio en la probabilidad".** $\theta_j$ cambia el *log-odds*; el efecto sobre $p$ depende de en qué punto de la curva estés (cerca de $p=0.5$ una unidad de $x_j$ mueve mucho la probabilidad; cerca de 0 o 1, casi nada). La lectura correcta y constante es multiplicativa sobre los odds: $e^{\theta_j}$.
- **Olvidar que sklearn regulariza por defecto.** `LogisticRegression()` lleva L2 con $C=1$ de serie. Sus coeficientes no son los de máxima verosimilitud pura: están encogidos. Si comparas con `statsmodels` (sin penalización) y los números no cuadran, no es un bug — es la regularización (ver §7).
- **Comparar coeficientes de features sin estandarizar.** El coeficiente absorbe la escala de la variable: "ingresos en euros" tendrá un $\theta$ minúsculo frente a "número de hijos" aunque importe más. Estandariza antes si vas a comparar magnitudes — y siempre que uses `sag`/`saga`, que lo exigen para converger bien.
- **Entrenar la sigmoide con MSE.** Pierdes la convexidad y el gradiente se apaga en los errores graves. Sigmoide ↔ entropía cruzada, siempre (ver 9.1).
- **Tratar cualquier `predict_proba` como probabilidad de verdad.** Solo está justificado si el modelo optimiza la pérdida logarítmica (logística) o fue recalibrado; bosques y SVM dan puntajes con buen ranking pero mala calibración. Y dentro de la propia logística multiclase, OvR calibra peor que multinomial.
- **Usar `class_weight` y seguir creyéndose las probabilidades.** Ponderar la pérdida sesga deliberadamente al modelo hacia la clase rara: mejora el recall, pero las probabilidades dejan de reflejar frecuencias reales. Clasificar sí; estimar riesgo numérico, solo tras recalibrar.
- **Creer que "clasificador lineal" = "solo sirve para datos linealmente separables".** La frontera es lineal *en el espacio de features*: añade términos polinómicos o interacciones y la frontera en el espacio original se curva, sin cambiar el algoritmo. (Y al revés: con datos perfectamente separables, los coeficientes de la logística sin regularización divergen a infinito — otro motivo por el que sklearn regulariza por defecto.)
- **Evaluar con accuracy un problema desbalanceado.** Con 99% de negativos, "predecir siempre no" da 99% de accuracy. Es el puente directo con la sección 6: matriz de confusión, precision/recall y curvas P-R antes de celebrar nada.

## Conexiones con otros temas

- **Sección 6 (métricas):** el umbral 0.5 es solo el defecto; mover el umbral sobre `predict_proba` es la palanca que conecta esta sección con las curvas ROC/P-R y la elección de umbral por costos. Y la calibración de Huyen aparece en ambas secciones: aquí como virtud nativa de la logística, allí como propiedad a medir en cualquier modelo.
- **Sección 7 (regularización):** de allí vienen la L2 por defecto y su `C = 1`; `LogisticRegressionCV` es la versión "con piloto automático" de esa búsqueda.
- **Sección 10 (Naive Bayes):** LDA y NB son los dos generativos de este curso — mismo esquema de Bayes, distinto supuesto sobre $P(x\mid y)$ — y el resultado de Ng y Jordan (2002) arbitra el duelo generativo–discriminativo.
- **Sección 12 (redes neuronales):** el techo $\sigma' \le 0.25$ de la sección 9.2 es la semilla del *vanishing gradient*; la receta de gradiente $(1/n)X^\top(a - y)$ reaparece idéntica en Adaline y en la última capa de cualquier red con salida sigmoide/softmax + entropía cruzada — la cancelación de 9.2 se repite allí.
- **Clase 7 (deep learning) y Clase 8 (transformers):** softmax es la capa de salida multiclase estándar y el corazón del mecanismo de atención. Entenderla aquí, en dos dimensiones y con fronteras dibujables, es la mejor inversión posible para esas clases.
- **MLOps:** la logística como baseline barato, interpretable y desplegable (§8.2).

## Ideas clave para recordar

*Síntesis de Huyen (caps. 4 y 6) y Albon (cap. 16).*

- La regresión logística clasifica: pasa el puntaje lineal $z = X\theta$ por $\sigma(z) = 1/(1+e^{-z})$ y lee la salida como $P(y=1\mid x)$. Frontera por defecto: $z=0 \Leftrightarrow p=0.5$, un hiperplano.
- Es una regresión lineal sobre el log-odds: $\ln\frac{p}{1-p} = \theta^\top x$. Por eso $\theta_j$ suma al log-odds y $e^{\theta_j}$ multiplica los odds (odds ratio).
- La pérdida no se inventa: sale de la máxima verosimilitud de Bernoullis. Verosimilitud → logaritmo → negativo promedio = entropía cruzada binaria.
- MSE + sigmoide = no convexidad + gradientes apagados en los errores graves. BCE + sigmoide = convexa y con gradiente proporcional al error.
- $\sigma' = \sigma(1-\sigma)$, con máximo 0.25 en $z=0$. Esa identidad cancela la regla de la cadena y deja $\nabla J = \frac{1}{n}X^\top(\sigma(X\theta) - y)$: la misma receta de la lineal, Adaline y las redes.
- Multiclase: OvR ($K$ binarios independientes) o multinomial/softmax (un modelo conjunto, mejor calibrado). El sklearn moderno usa multinomial por defecto, a diferencia de lo que documentan los libros de 2018.
- Softmax = sigmoide generalizada: $K$ puntajes → distribución que suma 1; con $K=2$ recuperas $\sigma$. Fronteras entre pares de clases: lineales.
- sklearn regulariza por defecto (L2, `C = 1`); ajusta C con `LogisticRegressionCV` y estandariza si usas `sag`/`saga` o comparas coeficientes.
- Desbalance: `class_weight="balanced"` aplica $w_j = n/(k\,n_j)$ — la versión sklearn de la *class-balanced loss*. Mejora el recall de la clase rara, pero descalibra las probabilidades.
- Calibración: que "70%" ocurra el 70% de las veces. La logística la trae casi gratis porque optimiza la pérdida logarítmica; el resto de modelos, no — mide con `calibration_curve`, corrige con `CalibratedClassifierCV` (Platt scaling).
- LDA/QDA: el camino generativo a la misma frontera. Covarianza compartida → recta; covarianza por clase → curva. Ng y Jordan (2002): generativos ganan con pocos datos, discriminativos con muchos.

## Preguntas de estudio

1. **¿Por qué la regresión logística es un clasificador lineal si la sigmoide es una curva?**
   *Porque la decisión con umbral 0.5 equivale a preguntar si $z = \theta^\top x > 0$, y $z=0$ define un hiperplano en el espacio de features. La sigmoide solo re-escala el puntaje a $(0,1)$ de forma monótona; no curva la frontera.*

2. **Deriva la entropía cruzada binaria desde la máxima verosimilitud en cuatro pasos.**
   *(1) Cada etiqueta es una Bernoulli: $P(y_i\mid x_i) = a_i^{y_i}(1-a_i)^{1-y_i}$. (2) Independencia → verosimilitud producto. (3) Logaritmo (monótono, evita underflow, deriva fácil) → suma $\sum [y_i\ln a_i + (1-y_i)\ln(1-a_i)]$. (4) Negar y promediar para minimizar: $J(\theta) = -\frac{1}{n}\sum[\cdot]$.*

3. **¿Por qué no se entrena la logística con MSE?**
   *Dos razones: con la sigmoide dentro del cuadrado, el MSE deja de ser convexo en $\theta$ (mesetas, posibles mínimos locales), y su gradiente arrastra el factor $\sigma'(z) \le 0.25$ que se anula en saturación — el modelo casi no aprende de los ejemplos donde está confiado y equivocado. La BCE es convexa y cancela ese factor.*

4. **Un modelo da $\theta_{\text{fuma}} = 1.1$. ¿Qué le dices a un médico?**
   *Que fumar multiplica los odds de la enfermedad por $e^{1.1} \approx 3$: si los odds de un no fumador eran 1 a 10, los del fumador comparable son 3 a 10. No significa "30% más de probabilidad": el efecto sobre $p$ depende del punto de la curva; el efecto sobre los odds es constante.*

5. **¿Qué hace exactamente `class_weight="balanced"` y qué precio se paga?**
   *Multiplica el término de cada observación en la pérdida por $w_j = n/(k\,n_j)$, inverso a la frecuencia de su clase, para que la clase rara pese tanto como la común — la 'class-balanced loss'. Precio: las probabilidades predichas dejan de corresponder a frecuencias reales; si las necesitas como número, hay que recalibrar.*

6. **¿Qué significa que un modelo esté calibrado y por qué la logística suele estarlo sin esfuerzo extra?**
   *Calibrado: de todas las predicciones de "X%", el evento ocurre el X% de las veces. La logística optimiza directamente la pérdida logarítmica — su entrenamiento ya premia decir la probabilidad correcta —, por eso es el modelo mejor calibrado de la comparativa clásica de scikit-learn. Bosques y SVM optimizan otros objetivos y necesitan Platt scaling / `CalibratedClassifierCV`.*

7. **Diferencia OvR vs multinomial en multiclase. ¿Cuál usa el código de la sección 9.3?**
   *OvR entrena $K$ binarios independientes ("clase k sí/no") y elige el más confiado; multinomial entrena un único modelo softmax con entropía cruzada conjunta, con probabilidades mejor calibradas. El código usa multinomial: desde scikit-learn 0.22 es el comportamiento por defecto (en tiempos de Albon, 2018, el defecto era OvR).*

8. **¿Por qué $\sigma' = \sigma(1-\sigma)$ es "la derivada que hace funcionar todo"?**
   *Porque cancela exactamente el denominador $a(1-a)$ que aparece al derivar la BCE, dejando $\partial J/\partial z = a - y$ y $\nabla J = \frac{1}{n}X^\top(\sigma(X\theta)-y)$: el mismo gradiente-receta de la regresión lineal, reutilizable en Adaline y en redes. Además se evalúa gratis ($a(1-a)$, sin exponenciales nuevas) y su máximo 0.25 anticipa el vanishing gradient de la sección 12.*

9. **¿Cuándo preferirías LDA o QDA sobre la logística?**
   *Con muestras pequeñas y clases razonablemente gaussianas: los generativos alcanzan su error asintótico con menos datos (Ng y Jordan, 2002). QDA solo si hay evidencia de covarianzas realmente distintas por clase y datos suficientes para pagar sus $K \cdot d(d+1)/2$ parámetros de covarianza; con datos abundantes y supuestos dudosos, la logística discriminativa suele llegar a menor error.*

10. **Tu logística con $C=1$ da coeficientes distintos a los de `statsmodels` sobre los mismos datos. ¿Quién tiene el bug?**
    *Nadie: sklearn aplica L2 por defecto y encoge los coeficientes; statsmodels ajusta máxima verosimilitud sin penalización — sube C a un valor enorme o usa `penalty=None` para reproducirlo (ver §7).*
