---
title: "4 · ¿Qué es Machine Learning? Mapa, notación y el trade-off central"
kicker: "Parte B · Conceptos transversales"
chapterMeta: "3 figuras · 1 ejercicio"
---


Esta sección construye el mapa conceptual sobre el que se apoya todo el curso: la notación que usaremos para datos y modelos, la taxonomía de tipos de aprendizaje, el ciclo completo de un modelo supervisado en scikit-learn, el kit mínimo de probabilidad, y los dos resultados teóricos —el teorema *No Free Lunch* y la descomposición sesgo–varianza— que justifican casi todas las decisiones metodológicas que tomaremos después. *(Se conserva el orden y la numeración del documento original del curso, donde la subsección 4.2 precede a la 4.1.)*

:::note[DE LAS DIAPOSITIVAS]
Terminología del curso (Introducción): una instancia $x^{[i]}$ es una fila de la matriz $X$ (también llamada observación o ejemplo); las columnas son features $x_j$; lo que queremos predecir es el target $y$. El superíndice entre corchetes $[i]$ indexa instancias y el subíndice $j$ indexa features — mantendremos esa notación en todo el documento. El pipeline supervisado completo: datos → pre-procesamiento (limpieza, transformación, partición) → modelado (selección de modelo, hiperparámetros, métricas) → evaluación final → predicción sobre datos nuevos.
:::

En notación matricial: el dataset es $X \in \mathbb{R}^{n \times m}$ ($n$ instancias, $m$ features), la instancia $i$ es el vector fila $x^{[i]} = (x^{[i]}_1, \dots, x^{[i]}_m)$ y el target es el vector $y \in \mathbb{R}^n$ (regresión) o $y \in \{1, \dots, K\}^n$ (clasificación con $K$ clases). Un modelo supervisado es una función $\hat{f}: \mathbb{R}^m \to \mathcal{Y}$ ajustada para que $\hat{f}(x^{[i]}) \approx y^{[i]}$, con la esperanza de que esa aproximación se sostenga en datos que el modelo nunca vio. Esa última frase —"datos que nunca vio"— es la diferencia entre *aprender* y *memorizar*, y es el tema central de esta sección.

| Tipo de aprendizaje | Tenemos | Objetivo | Algoritmos del curso |
|---|---|---|---|
| Supervisado | $X$ y etiquetas $y$ | Predecir $y$ para datos nuevos | Regresión lineal y logística, Naive Bayes, Perceptrón/Adaline, redes neuronales, árboles y ensambles |
| No supervisado | Solo $X$ | Descubrir estructura | k-medias, jerárquico, GMM, DBSCAN, PCA |

La taxonomía completa del campo añade una tercera rama que el curso no desarrolla pero conviene ubicar en el mapa: el **aprendizaje por refuerzo** (*reinforcement learning*), donde un agente no recibe etiquetas sino *recompensas* tras interactuar con un entorno, y aprende una política que maximiza la recompensa acumulada (es el paradigma detrás de AlphaGo o del control robótico). Entre supervisado y no supervisado existen además híbridos prácticos: el aprendizaje **semi-supervisado** (pocas etiquetas, muchos datos sin etiquetar) y el **auto-supervisado** (las etiquetas se fabrican desde los propios datos, como predecir la siguiente palabra de un texto). Todo lo que veremos en el curso vive en las dos primeras filas de la tabla.

:::note[DE LAS DIAPOSITIVAS]
Definición formal del curso (Tom Mitchell): un programa aprende de la experiencia E respecto a una tarea T y una medida de desempeño P, si su desempeño en T, medido por P, mejora con E. Ejemplo: T = clasificar correos, P = F1, E = correos etiquetados. Cada algoritmo del curso es una forma distinta de convertir E en mejoras de P.
:::

La definición de Mitchell es elegante porque mapea uno a uno con los objetos concretos que manejaremos: E es el **dataset de entrenamiento**, T es el **tipo de problema** (clasificación, regresión, clustering...) y P es la **métrica o función de pérdida**. Cuando en la sección 6 elijamos métricas y en cada algoritmo definamos su función de costo, estaremos simplemente concretando P; cuando hablemos de *data leakage*, estaremos hablando de contaminar E con información que no estará disponible al predecir (ver §5).

### ¿Cuándo usar ML… y cuándo no? La visión de sistemas

La definición de Mitchell dice qué *es* aprender; conviene complementarla con una definición operativa de cuándo *conviene* aprender. Chip Huyen propone esta formulación: el machine learning es un enfoque para **(1) aprender (2) patrones complejos a partir de (3) datos existentes, y usar esos patrones para hacer (4) predicciones sobre (5) datos no vistos** (Huyen, cap. 1). Cada palabra clave es un requisito que el problema debe cumplir:

1. **Aprender**: el sistema debe tener capacidad de aprender. Una base de datos relacional no es ML: tú declaras las relaciones, ella no las descubre.
2. **Patrones complejos**: debe *existir* un patrón y debe ser lo bastante complejo como para que no compense escribirlo a mano. Nadie entrena un modelo para predecir un dado justo (no hay patrón), ni para mapear códigos postales a provincias (el patrón es trivial: basta una tabla de búsqueda). Por contraste, la relación entre el precio de un alquiler y sus decenas de características sí justifica ML: en lugar de especificar la regla, das ejemplos de entrada y salida y dejas que el sistema la induzca — por eso a ML se le llama también *Software 2.0*.
3. **Datos existentes**: debe haber datos, o ser viable recolectarlos. Sin datos de renta e ingresos de una población, no hay modelo de impuestos posible. Algunas empresas lanzan el producto con predicciones *humanas* ("fake it till you make it") solo para generar los datos con que entrenar después.
4. **Predicciones**: el problema debe ser predictivo. Es notable cuántos problemas se pueden *re-formular* como predicción, incluidos problemas de cómputo intensivo ("¿qué aspecto tendría el resultado exacto de este proceso?") que se aproximan con un modelo barato.
5. **Datos no vistos comparten patrones con los de entrenamiento**: en términos técnicos, los datos futuros deben venir de una distribución *similar* a la de entrenamiento. Es una suposición, no una garantía — y cuando deja de cumplirse (los famosos *distribution shifts*), el modelo degrada en silencio.

Huyen añade cuatro características que hacen que ML *brille especialmente*: que la tarea sea **repetitiva** (los patrones se repiten y son más fáciles de aprender), que el **costo de una predicción errónea sea barato** (por eso los recomendadores son el caso de uso estrella: una mala recomendación solo cuesta un clic ignorado), que el problema sea **a escala** (millones de predicciones amortizan la inversión en datos e infraestructura) y que **los patrones cambien constantemente** (las reglas escritas a mano envejecen; un modelo se reentrena con datos nuevos sin que nadie tenga que redescubrir la regla). Y las tres señales de cuándo **no** usar ML: cuando es poco ético, cuando **una solución más simple funciona** (la primera fase de cualquier proyecto debería ser una solución sin ML), y cuando no es rentable.

:::note[CONCEPTO CLAVE]
Antes de entrenar nada, pasa el checklist: ¿hay patrón?, ¿es complejo?, ¿hay datos?, ¿es un problema predictivo?, ¿los datos futuros se parecerán a los presentes? Si alguna respuesta es "no", la mejor solución de ML es no usar ML. Y aunque todas sean "sí": empieza siempre por la solución más simple posible (una regla, una media, una tabla) — será tu *baseline* y, a veces, tu solución final (ver §8.2).
:::

### Del problema de negocio al problema de ML: el framing

Hay un paso previo al pipeline de las diapositivas que en los proyectos reales consume semanas: convertir un problema de negocio en un problema de ML. Huyen lo ilustra con un banco cuyo jefe pide "usar ML para acelerar la atención al cliente". Eso no es un problema de ML: un problema de ML queda definido por **entradas, salidas y una función objetivo** que guía el aprendizaje, y ninguna de las tres es obvia en la petición. Tras investigar, el equipo descubre que el cuello de botella es enrutar cada solicitud a uno de cuatro departamentos — y *eso* sí es un problema de clasificación: entrada = el texto de la solicitud, salida = el departamento, objetivo = minimizar la discrepancia entre departamento predicho y real (Huyen, cap. 2).

Dos lecciones de ese capítulo que usaremos todo el curso:

- **El framing importa tanto como el algoritmo.** Un mismo problema admite varios encuadres y unos son mucho mejores que otros. Predecir qué app abrirá un usuario puede plantearse como clasificación multiclase (salida = distribución sobre las $N$ apps instaladas) o como regresión (entrada = usuario + contexto + *features de la app*, salida = un score en $[0,1]$ por app). El primer encuadre obliga a reentrenar el modelo cada vez que aparece una app nueva; el segundo solo requiere pasarle las features de la app nueva. Además, clasificación y regresión son mutuamente convertibles: discretizar el precio de una casa en rangos la vuelve clasificación; hacer que el clasificador de spam emita un score continuo con umbral la vuelve regresión.
- **Métrica de ML ≠ métrica de negocio.** A los data scientists les entusiasma subir la accuracy de 94% a 94.2%; a la empresa solo le importa si eso mueve alguna métrica de negocio (ingresos, retención, costos). Un patrón repetido en proyectos de ML de vida corta es optimizar métricas de ML sin conectarlas con métricas de negocio — y que la dirección cancele el proyecto al no ver el impacto. Los casos de uso más exitosos de ML (CTR de anuncios, detección de fraude) lo son precisamente porque el mapeo es directo: cada clic extra es ingreso, cada fraude detenido es dinero ahorrado. Netflix inventó una métrica puente, el *take-rate* (reproducciones de calidad / recomendaciones mostradas), y verificó que correlaciona con horas de streaming y con menos cancelaciones. Cuando el mapeo no es obvio, se recurre a experimentos (A/B testing) y se elige el modelo que mejora el negocio, *aunque no sea el de mejor métrica de ML*.

:::tip[NIVEL EXPERTO]
El ML que veremos en el curso es el de "investigación": dataset estático y limpio, una sola métrica que optimizar, sin restricciones de latencia. El ML "en producción" difiere en cinco ejes (Huyen, cap. 1): los **requisitos** vienen de múltiples stakeholders con objetivos en conflicto (el equipo de producto quiere respuestas en <100 ms, ventas quiere recomendar lo caro, ingeniería quiere estabilidad); la **prioridad computacional** se invierte (investigación optimiza throughput de entrenamiento, producción optimiza latencia de inferencia — y la latencia se mide en percentiles p50/p90/p99, no en promedios, porque un solo request lento dispara la media); los **datos** dejan de ser estáticos y limpios para ser ruidosos, sesgados y en deriva constante; y la **equidad (fairness)** y la **interpretabilidad**, opcionales en un paper, se vuelven obligatorias cuando el modelo decide sobre créditos o currículos. Tenlo presente cada vez que este documento diga "maximiza la métrica": en un sistema real esa es solo una restricción entre varias.
:::

## 4.2 · Tu primer modelo en cinco líneas (el ciclo completo)

Antes de las matemáticas, el esqueleto que repetiremos siempre: **separar, entrenar, predecir, evaluar**. Si este patrón queda claro, el resto del curso es cambiar la pieza del medio:

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
X_ir, y_ir = load_iris(return_X_y=True)
Xtr0, Xte0, ytr0, yte0 = train_test_split(X_ir, y_ir, test_size=.3,
                                          stratify=y_ir, random_state=SEMILLA)
modelo0 = DecisionTreeClassifier(max_depth=3, random_state=SEMILLA)  # 1. elegir
modelo0.fit(Xtr0, ytr0)                                              # 2. entrenar
print("accuracy train:", round(modelo0.score(Xtr0, ytr0), 3),
      "| accuracy test:", round(modelo0.score(Xte0, yte0), 3))       # 3. evaluar
print("predicción para una flor nueva:",
      modelo0.predict([[5.1, 3.5, 1.4, 0.2]]))                       # 4. usar
```

**Salida**

```text
accuracy train: 0.981 | accuracy test: 0.978
predicción para una flor nueva: [0]
```

*(Nota editorial: como en todo el documento, `SEMILLA`, `train_test_split` y las constantes de color `AZUL`, `ROJO`, etc. provienen del preámbulo común del curso, importado al inicio de cada sesión.)*

Desglosemos las cuatro piezas, porque cada una esconde una decisión:

- **`train_test_split(..., test_size=.3, stratify=y_ir, random_state=SEMILLA)`**: reservamos el 30% de los datos *antes de tocar nada*. `stratify=y_ir` garantiza que las tres clases de iris aparezcan en la misma proporción en train y test (crucial cuando las clases están desbalanceadas), y `random_state` fija la partición para que el experimento sea reproducible.
- **`DecisionTreeClassifier(max_depth=3)`**: la elección del modelo *y* de sus hiperparámetros. `max_depth=3` limita la profundidad del árbol — es nuestra primera palanca de control de complejidad, exactamente la palanca del trade-off de la subsección siguiente.
- **`fit(Xtr0, ytr0)`**: el aprendizaje propiamente dicho — en términos de Mitchell, convertir E en mejoras de P.
- **`score` / `predict`**: evaluar sobre datos *no usados en el fit* y predecir casos nuevos. Fíjate en que `predict` recibe una lista de listas: la API de sklearn siempre espera una matriz 2D, aunque sea de una sola fila.

:::note[CONCEPTO CLAVE]
Fíjate en la pareja train/test desde el primer modelo: la diferencia entre ambos números ya es el diagnóstico sesgo–varianza de la siguiente subsección. Esta interfaz `fit` / `predict` / `score` es idéntica para los ~20 modelos que veremos: esa uniformidad es el gran regalo de sklearn (y de la POO de la sección 1.6).
:::

Cambiar de un árbol a una regresión logística o a un Random Forest es literalmente cambiar una línea — todo lo demás (partición, evaluación, pipeline) se queda igual.

### ¿0.978 es bueno? Compara siempre contra un baseline

Un accuracy de 0.978 *parece* excelente, pero un número de desempeño aislado no significa nada: hay que compararlo contra el desempeño de un modelo trivial. scikit-learn trae modelos "tontos" exactamente para esto: `DummyClassifier` predice sin mirar las features — con la estrategia `stratified` predice respetando las proporciones de clase del entrenamiento, y con `uniform` predice al azar uniforme entre clases; su equivalente de regresión, `DummyRegressor`, predice siempre la media (o mediana, o una constante que tú fijes, útil para codificar la regla de negocio vigente, como "todo cliente nuevo gastará $100") (Albon, cap. 11). El siguiente bloque es código adicional al de las notas:

```python
# ADICIONAL — baseline trivial para calibrar el 0.978 del árbol (Albon, cap. 11)
from sklearn.dummy import DummyClassifier
dummy = DummyClassifier(strategy="stratified", random_state=SEMILLA)
dummy.fit(Xtr0, ytr0)
print("accuracy del baseline trivial:", round(dummy.score(Xte0, yte0), 3))
```

Con tres clases balanceadas, el baseline ronda 0.33: nuestro árbol no es "97.8% bueno", es "64 puntos porcentuales mejor que no mirar los datos". En iris la diferencia es obvia, pero en problemas desbalanceados es donde el baseline te salva: si el 95% de los correos no son spam, un modelo que siempre dice "no spam" ya tiene accuracy 0.95 — y cualquier modelo real debe medirse contra *ese* listón, no contra cero. Este hábito, además, es la versión de juguete del principio de Huyen (cap. 1): la primera fase de un proyecto de ML debería ser siempre una solución sin ML.

:::note[PRACTÍCALO]
(1) Reentrena `modelo0` con `max_depth=None` (sin límite) y compara las parejas train/test: ¿qué pasa con la brecha? (2) Cambia `stratify=y_ir` por `stratify=None` y repite con varias semillas: ¿cuánto baila el accuracy de test? (3) Sustituye `DecisionTreeClassifier` por `LogisticRegression(max_iter=200)` sin tocar ninguna otra línea, para comprobar en carne propia la uniformidad de la API.
:::

## 4.1 · El trade-off sesgo–varianza

El error de generalización se descompone en **sesgo²** (suposiciones demasiado simples → subajuste), **varianza** (sensibilidad excesiva a la muestra de entrenamiento → sobreajuste) y **ruido irreducible**. Aumentar la complejidad del modelo baja el sesgo pero sube la varianza; el arte de todo el curso — regularización, validación cruzada, ensambles, dropout — es manejar este compromiso. La figura lo muestra con datos reales:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
f = lambda x: np.sin(1.5 * np.pi * x)
x = np.sort(np.random.rand(34)); y = f(x) + np.random.randn(34) * .25
xtr, xva, ytr, yva = train_test_split(x, y, test_size=.4, random_state=SEMILLA)
malla = np.linspace(0, 1, 300)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
for ax, g, nombre in zip(axes, [1, 4, 15], ["g=1 (subajuste)", "g=4 (adecuado)",
                                            "g=15 (sobreajuste)"]):
    m = make_pipeline(PolynomialFeatures(g), LinearRegression()).fit(xtr[:, None], ytr)
    ax.scatter(xtr, ytr, s=22, color=AZUL, label="train")
    ax.scatter(xva, yva, s=22, color=ROJO, marker="^", label="validación")
    ax.plot(malla, m.predict(malla[:, None]), color=MORADO, lw=2)
    ax.plot(malla, f(malla), color=GRIS, ls=":", lw=1.4)
    ax.set_title(nombre); ax.set_ylim(-1.9, 1.9)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
grados = range(1, 16); err_tr, err_va = [], []
for g in grados:
    m = make_pipeline(PolynomialFeatures(g), LinearRegression()).fit(xtr[:, None], ytr)
    err_tr.append(mean_squared_error(ytr, m.predict(xtr[:, None])))
    err_va.append(mean_squared_error(yva, m.predict(xva[:, None])))
fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.plot(grados, err_tr, "o-", color=AZUL, label="error de entrenamiento")
ax.plot(grados, err_va, "s-", color=ROJO, label="error de validación")
ax.axvline(int(np.argmin(err_va)) + 1, color=VERDE, ls="--", lw=1.4)
ax.set(xlabel="complejidad (grado del polinomio)", ylabel="MSE",
       title="La curva en U del error de validación", yscale="log")
ax.legend(); plt.tight_layout(); plt.show()
print(f"mejor grado según validación: {int(np.argmin(err_va)) + 1}")
```

**Salida**

```text
mejor grado según validación: 6
```

![Tres ajustes polinomiales sobre los mismos datos: subajuste, ajuste adecuado y sobreajuste](../../../assets/figuras/fig_p021.png)

*Figura 4.1 — Tres paneles con el mismo dataset sinusoidal ajustado con polinomios de grado 1, 4 y 15. Con g=1 la recta no puede representar la curva (subajuste); con g=4 la curva morada sigue de cerca la función verdadera punteada; con g=15 el polinomio serpentea entre los puntos de train y diverge en los bordes (sobreajuste).*

![Curva en U del error de validación frente a la complejidad del polinomio](../../../assets/figuras/fig_p022.png)

*Figura 4.2 — Error de entrenamiento (azul) y de validación (rojo) en escala logarítmica al variar el grado del polinomio: el de train decrece monótonamente, mientras el de validación forma una U cuyo mínimo (línea verde discontinua, grado 6) marca la complejidad correcta.*

Cómo leer los tres paneles: con $g{=}1$ el modelo es una recta que ni siquiera puede *representar* la sinusoide — error sistemático, da igual cuántos datos le des (subajuste, sesgo alto). Con $g{=}4$ la curva ajustada sigue la forma verdadera (línea punteada gris) sin perseguir cada punto. Con $g{=}15$ el polinomio pasa casi exactamente por los puntos azules de train serpenteando violentamente entre ellos — y los triángulos rojos de validación quedan lejos de la curva (sobreajuste, varianza alta): el modelo memorizó *el ruido* de esta muestra concreta. La segunda figura condensa el fenómeno: el error de train decrece monótonamente con la complejidad (un modelo más flexible siempre puede acomodarse mejor a los datos que ya vio), mientras el error de validación dibuja una U cuyo mínimo es la complejidad correcta *para estos datos*.

Este mismo gráfico tiene nombre propio en scikit-learn: es una **curva de validación** (`validation_curve`), que evalúa train y validación cruzada a lo largo del rango de un hiperparámetro (`param_name`, `param_range`, `scoring`); Albon la usa, por ejemplo, para ver cómo evoluciona un Random Forest al aumentar el número de árboles — pocos árboles dan scores bajos en train *y* validación (subajuste), y a partir de cierto punto ambos se estabilizan y añadir árboles solo quema cómputo (Albon, cap. 11). En la sección 5 la usaremos de forma sistemática con validación cruzada en lugar de una única partición.

:::note[CONCEPTO CLAVE]
El error de entrenamiento siempre baja al subir la complejidad; el de validación forma una U. **Sesgo alto** = ambos errores altos y parecidos (el modelo ni siquiera memoriza). **Varianza alta** = error de train pequeño con brecha grande hacia validación (memoriza, no generaliza). Diagnostica siempre con esta pareja de números antes de decidir si necesitas más datos, más features o más regularización.
:::

### El segundo eje del diagnóstico: la curva de aprendizaje

La curva de validación varía la *complejidad* con datos fijos; su complemento es la **curva de aprendizaje** (`learning_curve`), que fija el modelo y varía el *número de observaciones* de entrenamiento, y sirve para responder la pregunta más cara de un proyecto: ¿me conviene recolectar más datos? Código adicional:

```python
# ADICIONAL — ¿ayudaría conseguir más datos? (Albon, cap. 11)
from sklearn.model_selection import KFold, learning_curve
tamanos, sc_tr, sc_va = learning_curve(
    make_pipeline(PolynomialFeatures(4), LinearRegression()),
    x[:, None], y, cv=KFold(5, shuffle=True, random_state=SEMILLA),
    scoring="neg_mean_squared_error",
    train_sizes=np.linspace(0.5, 1.0, 6))
print("MSE train:", np.round(-sc_tr.mean(axis=1), 3))
print("MSE val.: ", np.round(-sc_va.mean(axis=1), 3))
```

Dos detalles del bloque que importan. Primero, barajamos los folds con `KFold(shuffle=True)` porque `x` está ordenado: sin barajar, cada fold de validación sería un tramo contiguo del rango y el polinomio tendría que *extrapolar* fuera de donde entrenó, arruinando la curva. Segundo, aun barajando, los primeros tamaños producen MSE de validación enormes (decenas de miles): un polinomio de grado 4 ajustado con solo 13–16 puntos extrapola catastróficamente cerca de los bordes. La curva se lee por su cola: el MSE de validación cae hasta ≈ 0.06, prácticamente el ruido irreducible de estos datos ($0.25^2 = 0.0625$) — señal de que con el dataset completo ya estamos cerca del techo y pagar por más datos aportaría poco.

La curva de aprendizaje también compara *familias* de modelos, no solo presupuestos. Huyen (cap. 6) la usa exactamente así: su Figura 6-1 enfrenta las curvas de un Naive Bayes y una SVM sobre la misma tarea, y muestra que el ranking entre modelos depende del tamaño del dataset — el modelo de supuestos fuertes arranca mejor con pocos datos, y el más flexible lo adelanta cuando los datos abundan (lo veremos en carne propia en la sección 10). De ahí su advertencia: **el mejor modelo hoy no es necesariamente el mejor modelo dentro de dos meses** — si tus datos van a crecer, la curva de aprendizaje te dice qué candidato ganará cuando lleguen.

La lectura combina ambos diagnósticos:

| Síntoma en las curvas | Diagnóstico | Remedios típicos |
|---|---|---|
| Train y validación altos y juntos; más datos no los acercan a cero | Sesgo alto (subajuste) | Modelo más expresivo, más/mejores features, menos regularización, boosting |
| Train bajo, validación alta, brecha grande; la curva de validación aún mejora al añadir datos | Varianza alta (sobreajuste) | Más datos, regularización, modelo más simple, bagging/ensambles, dropout |
| Ambas curvas ya convergieron y planas | Cerca del techo del modelo | Cambiar de familia de modelo o aceptar el ruido irreducible |

:::caution[ERROR TÍPICO]
"Con más datos se arregla" solo es cierto en el régimen de varianza alta. Si el problema es de sesgo (la recta del panel $g{=}1$), puedes traer un millón de puntos más y la recta seguirá sin poder dibujar una sinusoide: pagar por más datos sería tirar el dinero. La curva de aprendizaje te dice *antes de pagar* en cuál de los dos regímenes estás. Y el recíproco también engaña: más datos de *peor calidad* (etiquetas incorrectas, datos desactualizados) pueden incluso empeorar el modelo (Huyen, cap. 2).
:::

## 4.3 · El kit mínimo de probabilidad y estadística

Tres distribuciones cargan con casi todo el curso: la **Bernoulli** (un sí/no con probabilidad $p$ — cada etiqueta de la logística), la **binomial** (suma de $n$ Bernoullis — conteos) y la **normal** (la campana $\mu, \sigma$ — el ruido de la regresión y las clases del modelo gaussiano). Por escrito:

$$\text{Bernoulli}(p):\; P(X{=}1) = p,\;\; \mathbb{E}[X] = p,\;\; \mathrm{Var}(X) = p(1-p)$$

$$\text{Binomial}(n, p):\; P(X{=}k) = \binom{n}{k} p^k (1-p)^{n-k},\;\; \mathbb{E}[X] = np$$

$$\mathcal{N}(\mu, \sigma^2):\; f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

Y un teorema explica por qué la normal aparece hasta en la sopa: el **teorema central del límite** — promediar muchas variables independientes produce una campana, vengan de donde vengan. Formalmente: si $X_1, \dots, X_n$ son i.i.d. con media $\mu$ y varianza $\sigma^2$ finita, entonces $\sqrt{n}\,(\bar{X}_n - \mu) \xrightarrow{d} \mathcal{N}\!\left(0, \sigma^2\right)$; en la práctica, para $n$ grande, $\bar{X}_n$ se distribuye de forma aproximada como $\mathcal{N}\!\left(\mu, \sigma^2/n\right)$. La demostración empírica:

```python
rng3 = np.random.default_rng(SEMILLA)
uniformes = rng3.random((20000, 30))            # 30 uniformes nada normales
promedios = uniformes.mean(axis=1)              # ... pero su promedio sí
fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.8))
axes[0].hist(uniformes[:, 0], bins=30, color=GRIS, density=True)
axes[0].set_title("Una uniforme: plana, nada de campana")
axes[1].hist(promedios, bins=40, color=AZUL, density=True, alpha=.85)
zs = np.linspace(.3, .7, 200)
axes[1].plot(zs, norm.pdf(zs, promedios.mean(), promedios.std()),
             color=ROJO, lw=2, label="normal teórica")
axes[1].set_title("El promedio de 30 uniformes: campana (TCL)")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
print(f"media = {promedios.mean():.3f} (teórica 0.5) | "
      f"σ = {promedios.std():.3f} (teórica {np.sqrt(1/12/30):.3f})")
```

**Salida**

```text
media = 0.500 (teórica 0.5) | σ = 0.053 (teórica 0.053)
```

![Demostración empírica del teorema central del límite: histograma plano de una uniforme frente a la campana del promedio de 30 uniformes](../../../assets/figuras/fig_p023.png)

*Figura 4.3 — A la izquierda, el histograma de una variable uniforme es plano, sin rastro de campana; a la derecha, el histograma del promedio de 30 uniformes (20 000 repeticiones) forma una campana que la curva roja de la normal teórica calca casi a la perfección, tal como predice el TCL.*

De dónde sale la "teórica": una uniforme en $[0,1]$ tiene media $1/2$ y varianza $1/12$; por el TCL, el promedio de 30 de ellas tiene desviación $\sqrt{(1/12)/30} \approx 0.0527$. La simulación con 20 000 repeticiones clava ambas cifras — y de paso ilustra el método que usaremos una y otra vez en el curso: cuando dudes de un resultado teórico, *simúlalo*.

Una nota sobre el generador: `np.random.default_rng(SEMILLA)` crea un generador **pseudoaleatorio** — los números los produce un algoritmo determinista a partir de la semilla, por eso fijarla hace el experimento exactamente reproducible. McKinney explica los dos detalles que importan en la práctica: `numpy.random` es más de un orden de magnitud más rápido que el módulo `random` de Python para generar muestras masivas (genera arrays completos de golpe), y conviene usar generadores *aislados* (como los que crean `default_rng` o el antiguo `RandomState`) en lugar de la semilla global `np.random.seed`, para que dos fragmentos de código no compartan estado oculto y se "roben" números entre sí (McKinney, cap. 4). Fíjate en que el código de las notas sigue esa buena práctica: `rng3` es un generador local, independiente de cualquier otro uso de aleatoriedad en la sesión.

:::tip[NIVEL EXPERTO]
El TCL es también la razón de que la media de la validación cruzada sea confiable (promedia k estimaciones ruidosas) y de que el bagging funcione (promedia modelos ruidosos: la varianza del promedio cae como σ²/k si los errores no están correlacionados — por eso Random Forest se esfuerza tanto en descorrelacionar sus árboles, sección 14.2).
:::

| Concepto | Definición operativa | Dónde lo usa el curso |
|---|---|---|
| Esperanza $\mathbb{E}[X]$ | El promedio a largo plazo, ponderado por probabilidad | El costo $J(\theta)$ es una esperanza empírica del error |
| Varianza $\mathrm{Var}(X)$ | $\mathbb{E}[(X - \mathbb{E}[X])^2]$: cuánto se dispersa | Mitad del trade-off de la sección 4.1; la inercia de k-medias |
| Independencia | $P(A,B) = P(A)\cdot P(B)$ | El supuesto 'naive' (10.3); los folds de la CV |
| Probabilidad condicional | $P(A\mid B) = P(A,B)/P(B)$ | Toda la sección 10 (Bayes) y la posterior de la logística |
| Correlación | Relación LINEAL en $[-1, 1]$ | EDA del caso (18.1); colinealidad que rompe la ecuación normal |

La primera fila merece desarrollarse porque es el puente entre esta tabla y todos los algoritmos que vienen: entrenar un modelo es minimizar el **riesgo empírico**

$$J(\theta) = \frac{1}{n}\sum_{i=1}^{n} L\big(y^{[i]}, f_\theta(x^{[i]})\big),$$

que es exactamente una esperanza estimada con el promedio muestral — el TCL es lo que garantiza que ese promedio se acerque al riesgo verdadero $\mathbb{E}[L]$ cuando $n$ crece. Cada algoritmo del curso es esta misma plantilla con una $L$ distinta: error cuadrático (RMSE/MSE) o error absoluto (MAE) en regresión, pérdida logística en clasificación binaria, entropía cruzada en multiclase (Huyen, cap. 2). Elegir bien la función objetivo es parte del framing del problema: es la "P" de Mitchell hecha fórmula.

:::caution[ERROR TÍPICO]
Correlación no es causalidad, y correlación 0 no es independencia (una parábola perfecta tiene correlación ≈ 0). En ML el modelo explota correlaciones para predecir; concluir que una feature *causa* el target exige diseño experimental de otro nivel (intervenciones, no observación).
:::

El peligro práctico es doble: un modelo puede apoyarse en correlaciones espurias que desaparecen al cambiar la distribución de los datos, y puede apoyarse en correlaciones *socialmente tóxicas* — el código postal correlaciona con la solvencia porque codifica el estatus socioeconómico, y modelos de crédito que lo explotan han rechazado sistemáticamente a solicitantes solventes de minorías, documenta Huyen. Predecir bien no es entender, y mucho menos justificar.

## 4.4 · Dos resultados que enmarcan todo el curso

### El teorema 'No hay almuerzo gratis' (Wolpert)

Una pregunta natural al ver doce algoritmos es: ¿cuál es *el mejor*? El teorema de Wolpert da una respuesta incómoda y liberadora: **promediado sobre todos los problemas posibles, ningún algoritmo supera a otro** — ni siquiera al azar. Un modelo solo gana en un problema concreto porque sus suposiciones (su **sesgo inductivo**) casan con la estructura real de esos datos. La regresión lineal asume linealidad; un árbol asume fronteras perpendiculares a los ejes; un k-NN asume que lo cercano se parece. Cuando la suposición acierta, el modelo brilla; cuando no, falla.

:::tip[NIVEL EXPERTO]
La consecuencia práctica recorre todo el documento: no existe un 'mejor modelo' universal que memorizar, sino el hábito de **probar varios y dejar que la validación decida** (secciones 5 y 18). El No Free Lunch es la justificación teórica de por qué comparamos candidatos con la misma validación cruzada en vez de apostar de antemano. También explica por qué el conocimiento del dominio importa tanto: es lo que te dice qué suposición tiene sentido antes de gastar cómputo.
:::

El No Free Lunch tiene un eco curioso en el debate más sonoro del ML contemporáneo, el de "mente versus datos" (Huyen, cap. 2). El bando de la *mente* — con Judea Pearl ("los datos son profundamente tontos") y Christopher Manning, que defiende que la estructura permite aprender más con menos datos — sostiene que el progreso vendrá de mejores sesgos inductivos y arquitecturas inteligentes. El bando de los *datos* — Richard Sutton y su "lección amarga" (70 años de IA enseñan que los métodos generales que aprovechan cómputo masivo ganan siempre a largo plazo) y Peter Norvig ("no tenemos mejores algoritmos, solo tenemos más datos") — apuesta por escala. Huyen señala que el debate real no es si los datos finitos son *necesarios* (lo son), sino si son *suficientes*; y que, gane quien gane filosóficamente, hoy el éxito práctico de un sistema de ML depende más de la calidad y cantidad de sus datos que de la sofisticación de su algoritmo. En el lenguaje de esta sección: el sesgo inductivo es "mente"; los datasets gigantes son la fuerza bruta que permite usar modelos de sesgo casi nulo sin morir de varianza.

### La descomposición sesgo-varianza, formalizada

En la sección 4.1 vimos el trade-off como intuición; conviene ver de dónde sale. Para un punto $x$, si los datos son $y = f(x) + \varepsilon$ con ruido de varianza $\sigma^2$, el error cuadrático esperado de la predicción $\hat{f}(x)$ — promediado sobre todos los posibles conjuntos de entrenamiento $D$ — se parte en exactamente tres piezas que no se pueden cruzar:

$$\mathbb{E}_{D,\varepsilon}\Big[\big(y - \hat{f}_D(x)\big)^2\Big] \;=\; \underbrace{\Big(f(x) - \mathbb{E}_D[\hat{f}_D(x)]\Big)^2}_{\text{sesgo}^2} \;+\; \underbrace{\mathbb{E}_D\Big[\big(\hat{f}_D(x) - \mathbb{E}_D[\hat{f}_D(x)]\big)^2\Big]}_{\text{varianza}} \;+\; \underbrace{\sigma^2}_{\text{ruido}}$$

Los tres términos son, en orden: **sesgo²** (cuánto se aleja la predicción promedio de la verdad), **varianza** (cuánto fluctúa la predicción entre muestras) y **ruido irreducible** $\sigma^2$.

*Esbozo de la derivación* (examen clásico): se suma y resta la predicción media $\bar{f}(x) = \mathbb{E}_D[\hat{f}_D(x)]$ dentro del cuadrado y se expande el binomio; los términos cruzados se anulan al tomar esperanzas porque $\varepsilon$ es independiente de $D$ y tiene media cero, y porque $\hat{f}_D(x) - \bar{f}(x)$ tiene esperanza cero por construcción. Que los cruces se anulen es justo lo que la frase "piezas que no se pueden cruzar" significa: la descomposición es exacta, no una aproximación.

El sesgo mide cuánto se aleja la predicción promedio de la verdad (error sistemático del modelo, no de la muestra). La varianza mide cuánto bailan las predicciones al cambiar el conjunto de entrenamiento. El ruido $\sigma^2$ es irreducible: ningún modelo, por bueno que sea, lo puede bajar — es el techo de lo aprendible. Demostrémoslo con una simulación, entrenando el mismo modelo sobre 200 datasets distintos:

```python
def descomponer(grado, n_datasets=200, n=30):
    f = lambda x: np.sin(1.5 * np.pi * x)
    x_test = np.linspace(0.05, 0.95, 60)
    f_true = f(x_test)
    preds = np.zeros((n_datasets, len(x_test)))
    rng = np.random.default_rng(SEMILLA)
    for d in range(n_datasets):
        xd = rng.random(n); yd = f(xd) + rng.normal(0, 0.25, n)
        m = make_pipeline(PolynomialFeatures(grado),
                          LinearRegression()).fit(xd[:, None], yd)
        preds[d] = m.predict(x_test[:, None])
    pred_media = preds.mean(axis=0)
    sesgo2 = np.mean((f_true - pred_media)**2)
    varianza = np.mean(preds.var(axis=0))
    return sesgo2, varianza
print(f"{'grado':>6} | {'sesgo²':>8} | {'varianza':>9} | {'sesgo²+var':>10}")
for g in [1, 3, 5, 9, 15]:
    s, v = descomponer(g)
    print(f"{g:>6} | {s:>8.4f} | {v:>9.4f} | {s+v:>10.4f}")
```

**Salida**

```text
 grado |   sesgo² |  varianza | sesgo²+var
     1 |   0.1456 |    0.0234 |     0.1690
     3 |   0.0017 |    0.0111 |     0.0128
     5 |   0.0001 |    0.0189 |     0.0191
     9 |   0.0391 |    1.9605 |     1.9996
    15 | 42054.6055 | 9842653.4957 | 9884708.1012
```

Observa que la simulación implementa la definición *literalmente*: `pred_media` es $\mathbb{E}_D[\hat{f}_D(x)]$ estimada con 200 datasets, `sesgo2` compara esa media contra la verdad $f(x)$, y `varianza` mide la dispersión de las 200 predicciones alrededor de su media. Es la misma técnica de "cuando dudes, simula" de la sección 4.3 — solo que aquí lo que simulamos es el *muestreo de datasets completos*, que en la vida real nunca podemos repetir (solo tenemos una muestra; por eso existen la validación cruzada y el bootstrap, que la *imitan* remuestreando).

:::note[CONCEPTO CLAVE]
Mira la columna del grado al subir: el sesgo² cae (modelos más flexibles capturan mejor la forma) mientras la varianza sube (se vuelven sensibles a cada muestra). El error total es su suma y forma la U de la sección 4.1. Todo lo que hace el curso es mover datasets por esta curva: **regularizar y ensamblar (bagging) atacan la varianza; modelos más expresivos y boosting atacan el sesgo**. Esta ecuación es la brújula que dice cuál de los dos reducir.
:::

:::tip[NIVEL EXPERTO]
¿Por qué el grado 15 explota a cifras astronómicas (sesgo² de 42 054 cuando la función verdadera vive en $[-1,1]$) en vez de limitarse a sobreajustar "un poco más" que el grado 9? Porque además del problema estadístico hay uno *numérico*: las potencias $x, x^2, \dots, x^{15}$ son casi colineales en $[0,1]$ (la matriz de diseño está pésimamente condicionada), así que la regresión encuentra coeficientes gigantes con signos alternados que se cancelan delicadamente dentro del rango de los datos y divergen salvajemente en cuanto te acercas a los bordes. Es la versión extrema de la colinealidad que "rompe la ecuación normal" anunciada en la tabla de 4.3, y un anticipo de por qué la regularización (sección 7) no solo controla la varianza estadística sino que también estabiliza el problema numérico.
:::

## Aplicaciones reales

El mapa de esta sección no es académico: cada celda de la tabla de tipos de aprendizaje factura dinero hoy. Del catálogo de casos de uso empresariales de Huyen (cap. 1), todos reducibles a los conceptos de esta sección:

- **Detección de fraude** — la aplicación empresarial más antigua del ML: clasificación supervisada (o detección de anomalías) donde cada transacción es una instancia $x^{[i]}$ y el target es binario. Es el caso ideal de Huyen: repetitivo, a escala, con mapeo directo entre métrica de ML y dinero ahorrado.
- **Predicción de churn** — clasificación binaria sobre clientes: predecir quién está a punto de irse para intervenir a tiempo. Su justificación es puramente de negocio: adquirir un cliente cuesta entre 5 y 25 veces más que retenerlo.
- **Enrutado de tickets de soporte** — el ejemplo canónico de framing: clasificación multiclase del texto del ticket hacia el departamento correcto, que acorta tiempos de respuesta sin necesidad de "resolver la atención al cliente" entera (Huyen, cap. 2).
- **Sistemas de recomendación y optimización de precios** — predicción a escala donde el costo de equivocarse es bajo (una recomendación ignorada) y la demanda fluctúa (vuelos, hospedaje, anuncios), el terreno donde ML brilla.
- **Monitoreo de marca** — análisis de sentimiento (clasificación de texto) sobre menciones explícitas e implícitas de una marca.
- **Salud** — detección de cáncer de piel o diagnóstico de diabetes: clasificación con requisitos estrictos de exactitud, privacidad e interpretabilidad, típicamente desplegada a través de hospitales y no directo al consumidor. Aquí el costo de una predicción errónea *no* es barato, y el checklist de "¿cuándo usar ML?" se responde con muchos más matices.

Un patrón transversal: las aplicaciones de consumo toleran menos latencia pero algo menos de exactitud; las empresariales suelen exigir exactitud (un 0.1% de eficiencia extra en asignación de recursos ahorra millones a una corporación) tolerando latencias mayores.

## Errores comunes y malinterpretaciones

*(Síntesis de Huyen, caps. 1-2, y Albon, cap. 11.)*

1. **Reportar un accuracy sin baseline.** "97.8%" no significa nada hasta compararlo con la clase mayoritaria o un `DummyClassifier`. En datasets desbalanceados, el baseline trivial puede ser altísimo.
2. **Diagnosticar con un solo número.** El diagnóstico sesgo–varianza necesita la *pareja* train/validación. Un accuracy de test alto puede esconder sobreajuste si el accuracy de train es aún más alto (la brecha entre ambos es la señal); y un accuracy de test bajo, sin conocer el de train, no permite distinguir si al modelo le falta capacidad (sesgo alto: train también bajo) o le sobra (varianza alta: train alto con brecha grande).
3. **"Más datos lo arregla todo."** Solo arregla la varianza. Con sesgo alto, más datos de la misma distribución no mueven el error; y más datos de mala calidad pueden empeorarlo.
4. **Confundir correlación con causalidad e independencia con correlación cero.** El modelo predice explotando correlaciones; ninguna conclusión causal se sigue de ello sin diseño experimental.
5. **Optimizar la métrica de ML ignorando la de negocio.** Subir la accuracy de 94% a 94.2% quemando recursos es el patrón típico de los proyectos cancelados; la conexión con una métrica de negocio (o un A/B test) debe establecerse al principio, no al final.
6. **Usar ML donde una tabla de búsqueda o una regla bastan.** Si el patrón es simple y estable, la solución sin ML es más barata, más rápida y más interpretable.
7. **Suponer que la distribución de los datos es estática.** El supuesto (5) — datos futuros parecidos a los de entrenamiento — caduca: gustos, fraudes y tecnologías cambian, y los modelos en producción degradan en silencio si nadie los monitorea.
8. **Buscar "el mejor algoritmo" en abstracto.** El No Free Lunch lo prohíbe: solo hay algoritmos cuyas suposiciones casan o no con tus datos. La pregunta correcta es "¿qué sesgo inductivo tiene sentido aquí?" y la respuesta final la da la validación, no la fe.

Un matiz donde las fuentes difieren y conviene saberlo para el examen y para la vida profesional: estas notas presentan los **ensambles** como una de las grandes herramientas anti-varianza del curso (y lo son: la teoría de 4.3 sobre promediar errores no correlacionados lo respalda), pero Huyen advierte que en *producción* el ensamblaje es mucho menos popular de lo que sugieren las competiciones tipo Netflix Prize o Kaggle, porque añade latencia de inferencia, complejidad de despliegue y opacidad. Ambas posturas son correctas en su contexto: los ensambles ganan benchmarks (objetivo de investigación), pero un sistema real pondera ese 0.5% extra de exactitud contra sus costos operativos. No es una contradicción sino el mismo trade-off costo/beneficio aplicado a un nivel distinto.

## Conexiones con otros temas

- **Sección 1.6 (POO)**: la interfaz uniforme `fit`/`predict`/`score` de sklearn es herencia y polimorfismo aplicados; por eso cambiar de modelo es cambiar una línea.
- **Sección 5 (evaluación y validación cruzada)**: la pareja train/validación de aquí se generaliza a k-fold CV; el TCL de 4.3 explica por qué promediar k folds da una estimación más estable. Las curvas de validación y aprendizaje (Albon, cap. 11) se volverán herramientas de rutina.
- **Sección 7 (regularización)**: la palanca directa sobre la varianza — y, como vimos con el grado 15, también sobre la estabilidad numérica de la solución.
- **Sección 10 (Bayes y Naive Bayes)**: vive enteramente en la fila "probabilidad condicional" de la tabla de 4.3; el supuesto *naive* es la fila "independencia".
- **Sección 14 (árboles y ensambles)**: bagging ataca la varianza promediando árboles descorrelacionados (TCL); boosting ataca el sesgo sumando modelos débiles. Son las dos flechas de la brújula de 4.4.
- **Sección 18 (caso final)**: el framing del problema, el baseline trivial y la comparación de candidatos vía validación — todo el flujo profesional que esta sección justifica teóricamente — se ejecutan de principio a fin.
- **Más allá del curso (MLOps)**: los requisitos de sistemas reales — fiabilidad, escalabilidad, mantenibilidad, adaptabilidad (Huyen, cap. 2) — y el monitoreo de *distribution shifts* son la continuación natural de "¿los datos futuros se parecen a los de entrenamiento?".

## Ideas clave para recordar

*(Síntesis de Huyen, caps. 1-2; Albon, cap. 11; McKinney, cap. 4.)*

- Notación fija del curso: $x^{[i]}$ = instancia (fila), $x_j$ = feature (columna), $y$ = target; el pipeline es datos → preprocesamiento → modelado → evaluación → predicción.
- Mitchell define aprender como mejorar P en T gracias a E; ML conviene cuando hay patrones complejos, datos, naturaleza predictiva y distribución estable — y *no* conviene cuando una solución simple basta.
- Un problema de ML = entradas + salidas + función objetivo; el framing puede hacer el problema fácil o imposible, y la métrica de ML debe conectarse con una métrica de negocio.
- El ciclo eterno: separar (estratificando), entrenar, evaluar en datos no vistos, usar. Todo modelo se compara contra un baseline trivial.
- Error de generalización = sesgo² + varianza + ruido irreducible, exactamente y sin términos cruzados. Train baja monótonamente con la complejidad; validación dibuja una U.
- Sesgo alto: errores altos y parecidos → más expresividad/features/boosting. Varianza alta: brecha train–validación → más datos/regularización/bagging. La curva de aprendizaje dice si pagar por más datos servirá.
- El TCL explica la campana ubicua, la confiabilidad de la media de la CV y el funcionamiento del bagging (varianza del promedio ≈ σ²/k con errores no correlacionados).
- No Free Lunch: ningún algoritmo gana en promedio sobre todos los problemas; gana el que tiene el sesgo inductivo adecuado a *tus* datos — y eso se decide con validación, no por fama.
- Correlación ≠ causalidad; correlación 0 ≠ independencia; reproducibilidad = semillas en generadores aislados.

## Preguntas de estudio

1. **Enuncia la definición de Mitchell e identifica E, T y P en un detector de fraude con tarjetas.** *Un programa aprende de la experiencia E respecto a una tarea T y medida P si su desempeño en T, medido por P, mejora con E. Aquí E = historial de transacciones etiquetadas (fraude/legítima), T = clasificar transacciones nuevas, P = por ejemplo recall o F1 sobre la clase fraude.*

2. **Da dos razones para NO usar ML en un problema concreto, con un ejemplo cada una.** *Patrón simple y estable: mapear código postal → provincia se resuelve con una tabla de búsqueda; no rentable/sin datos: predecir impuestos sin acceso a datos fiscales de la población (Huyen, cap. 1).*

3. **Escribe la descomposición sesgo–varianza y explica por qué el término σ² se llama irreducible.** *$\mathbb{E}[(y-\hat{f}(x))^2] = (f(x)-\mathbb{E}[\hat{f}(x)])^2 + \mathbb{E}[(\hat{f}(x)-\mathbb{E}[\hat{f}(x)])^2] + \sigma^2$. El σ² proviene del ruido de los datos mismos ($y = f(x)+\varepsilon$), no del modelo: ningún modelo puede predecir el ruido, así que es el piso del error alcanzable.*

4. **Tu modelo tiene error de train 0.02 y de validación 0.35. Diagnóstico y cuatro remedios.** *Varianza alta (sobreajuste): memoriza el train pero no generaliza. Remedios: más datos de entrenamiento, regularización, reducir complejidad del modelo, o ensamblar con bagging.*

5. **Tu modelo tiene error de train 0.30 y de validación 0.32, y la curva de aprendizaje está plana. ¿Conviene recolectar más datos?** *No: errores altos y parecidos indican sesgo alto; más datos de la misma distribución no añaden capacidad expresiva. Conviene un modelo más flexible, mejores features o menos regularización (Albon, cap. 11).*

6. **¿Por qué el error de entrenamiento baja siempre al aumentar la complejidad, pero el de validación forma una U?** *Un modelo más flexible siempre puede acomodarse mejor a los datos que ya vio (en el extremo, memorizarlos), así que el error de train no puede subir. El de validación baja mientras la flexibilidad extra captura estructura real, y sube cuando empieza a capturar ruido específico de la muestra de entrenamiento.*

7. **Explica qué afirma el teorema No Free Lunch y su consecuencia metodológica práctica.** *Promediado sobre todos los problemas posibles, ningún algoritmo de aprendizaje supera a otro. Consecuencia: no se memoriza un "mejor modelo"; se proponen varios candidatos con sesgos inductivos plausibles para el dominio y se comparan con la misma validación (cruzada), que es quien decide.*

8. **¿Qué relación hay entre el teorema central del límite y el bagging?** *El bagging promedia las predicciones de k modelos ruidosos; si sus errores no están correlacionados, la varianza del promedio cae como σ²/k — el mismo mecanismo por el que el promedio de variables independientes se concentra (y se acampana) según el TCL. Por eso Random Forest invierte tanto en descorrelacionar sus árboles.*

9. **¿Por qué un accuracy de 0.95 puede ser un resultado pésimo, y cómo lo detectas en dos líneas de código?** *Si el 95% de las instancias son de la clase mayoritaria, predecir siempre esa clase ya da 0.95. Se detecta entrenando un `DummyClassifier` (estrategia stratified o most_frequent) y comparando: el modelo real debe superar claramente ese baseline.*

10. **Un equipo sube la accuracy de su recomendador de 94% a 94.2% y la dirección cancela el proyecto. ¿Qué falló, según la visión de sistemas?** *Optimizaron una métrica de ML sin conectarla a una métrica de negocio. Debieron establecer el mapeo (p. ej., cada punto de accuracy → X% de purchase-through rate, o una métrica puente tipo take-rate de Netflix) o validar el impacto con un A/B test; sin ese vínculo, el negocio no percibe valor y el proyecto muere.*
