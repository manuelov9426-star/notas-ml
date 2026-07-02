---
title: "13 · Redes neuronales modernas: CNN, optimizadores y Transformers (Clase 8)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 8 del curso · 1 figura · 3 ejercicios"
---


Esta clase cierra el bloque de deep learning con las tres piezas que convirtieron a las redes neuronales en la tecnología dominante de la última década: las **redes convolucionales (CNN)** que hicieron tratable la visión por computador, los **optimizadores adaptativos** que hicieron entrenable cualquier arquitectura profunda, y los **Transformers** que hoy sostienen el procesamiento de lenguaje (y cada vez más dominios). El hilo conductor es el mismo de todo el curso: cada arquitectura es una respuesta de ingeniería a un problema concreto de escala, y casi todas las ideas (normalizar, regularizar, reutilizar) ya las conoces de los modelos clásicos — aquí solo cambian de lugar.

## 13.1 · El problema de escala que motiva las CNN

:::note[DE LAS DIAPOSITIVAS]
La «aproximación inocente» de la diapositiva: conectar una imagen de 256×256×3 (65.536×3 entradas) a una capa densa de 1.024 neuronas cuesta 201.326.592 + 1.024 parámetros… en la primera capa. «Con imágenes de megapíxeles, miles de millones de parámetros en la primera capa». Conclusión: las capas densas no escalan a imágenes.
:::

Vale la pena hacer la cuenta explícita, porque es la que justifica toda la sección. Una imagen RGB de 256×256 tiene $256 \times 256 \times 3 = 196.608$ valores de entrada (cada píxel aporta tres canales: rojo, verde y azul). Si la representamos «a lo Data Analyst» — aplanándola en un vector de features, como hace la receta clásica de `flatten()` — y la conectamos a una capa densa de 1.024 neuronas, cada neurona necesita un peso por entrada:

$$196.608 \times 1.024 = 201.326.592 \text{ pesos} \;(+\,1.024 \text{ biases})$$

Albon hace exactamente este experimento en su capítulo de imágenes: una imagen en escala de grises de 256×256 aplanada produce 65.536 features, y la misma imagen en color produce 196.608 — y advierte que «el número de features puede exceder con mucho el número de observaciones», lo que de entrada es una receta para el overfitting (Albon, cap. 8). El problema no es solo de memoria: con más parámetros que ejemplos, una red densa puede memorizar el dataset sin aprender nada generalizable.

Pero hay un segundo problema, más sutil, que Albon explica muy bien al motivar las CNN (Albon, cap. 20): **aplanar la imagen destruye su estructura espacial**. En una imagen de 10×10 convertida en vector de 100 features, la red densa trata al píxel 10 (extremo derecho de la primera fila) y al píxel 11 (justo debajo del píxel 1) como si tuvieran la misma relación con el píxel 1 — cuando uno es un vecino inmediato y el otro está al otro lado de la imagen. Y como consecuencia, la red densa aprende relaciones **globales** entre features en vez de patrones **locales**: si entrenas un detector de caras con caras que aparecen arriba a la derecha, no sabrá reconocer la misma cara abajo a la izquierda. Le falta lo que se llama **invarianza a la traslación**.

La red convolucional responde con dos ideas:

1. **Conectividad local** — cada neurona mira solo un parche (un filtro pequeño, p. ej. 3×3), respetando que en una imagen la información relevante es local: un borde, una esquina, una textura viven en unos pocos píxeles contiguos.
2. **Pesos compartidos** — el mismo filtro se desliza por toda la imagen, porque un detector de bordes sirve igual en cualquier esquina. Esto es lo que da la invarianza a la traslación que a la capa densa le faltaba.

Un filtro 3×3×3 son 28 parámetros (27 pesos + 1 bias) en vez de 200 millones. La operación que realiza ese filtro al deslizarse es la **convolución** (en sentido estricto, una correlación cruzada, pero la literatura de deep learning usa ambos términos indistintamente): en cada posición $(i,j)$ se calcula el producto punto entre el filtro $K$ y el parche de imagen que tiene debajo,

$$S(i,j) = (I * K)(i,j) = \sum_{m}\sum_{n} I(i+m,\, j+n)\, K(m,n)$$

y el resultado completo es un **mapa de activación** (feature map): una «imagen» donde cada celda mide cuánto se parece ese parche al patrón del filtro. Una capa convolucional aprende muchos filtros en paralelo (64, 128…), y su salida es un tensor con un mapa por filtro: la tercera dimensión deja de ser «color» y pasa a ser «a qué patrones pertenece este píxel».

:::note[CONCEPTO CLAVE]
Los filtros convolucionales no son un invento del deep learning: el procesamiento clásico de imágenes lleva décadas aplicando *kernels* hechos a mano. Un kernel de promedio `np.ones((5,5))/25` difumina la imagen; el kernel $\begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$ la enfoca resaltando el píxel central frente a sus vecinos; y detectores como el de Canny encuentran bordes, «las zonas de alta información de la imagen», en palabras de Albon. La revolución de las CNN es conceptualmente simple: **en vez de diseñar los kernels a mano, la red los aprende por gradiente** — el filtro óptimo para la tarea emerge del entrenamiento. La primera capa de una CNN entrenada casi siempre redescubre detectores de bordes y de color muy parecidos a los clásicos.
:::

Las capas de **pooling** resumen regiones (máximo o promedio) dando robustez a pequeñas traslaciones: si el borde se desplaza un píxel, el máximo de la ventana 2×2 probablemente no cambia. Albon ofrece dos lecturas complementarias del max pooling: una práctica — la convolución multiplica los mapas y los parámetros, y el pooling los reduce antes de que el modelo «se vuelva inmanejable» — y una intuitiva — el pooling es «alejar el zoom» de la imagen, para que la siguiente capa convolucional vea patrones más grandes.

Al apilar convolución → activación → pooling, la red aprende una **jerarquía de características**: bordes → texturas → partes → objetos, hasta un softmax final (perro=1, gato=0, como en la diapositiva). El ejemplo canónico de Albon: la primera capa convolucional encuentra bordes; un max pooling «aleja el zoom»; la segunda capa encuentra orejas de perro; otro pooling; y la última capa convolucional encuentra caras de perro completas. Al final, unas capas densas pequeñas (ya con pocas entradas, gracias al pooling) hacen la clasificación propiamente dicha.

Dos hiperparámetros completan el vocabulario de la convolución:

- **Padding** ($p$): rellenar el borde de la imagen con ceros para que el filtro pueda centrarse también en los píxeles periféricos (y para controlar el tamaño de salida).
- **Stride** ($s$): el paso con que se desliza el filtro; stride 2 reduce el mapa a la mitad, un efecto parecido al pooling.

El tamaño del mapa de salida para una entrada de lado $n$, filtro de lado $f$, padding $p$ y stride $s$ es:

$$o = \left\lfloor \frac{n + 2p - f}{s} \right\rfloor + 1$$

Con la imagen 4×4 y el filtro 2×2 de la sección 13.6 ($p=0$, $s=1$): $o = (4 - 2)/1 + 1 = 3$. Cuadra con el mapa 3×3 que calcularemos a mano.

:::caution[ERROR TÍPICO]
Confundir «la CNN tiene pocos parámetros» con «la CNN hace pocas operaciones». Es al revés: el filtro de 28 parámetros se aplica en *miles* de posiciones, así que las CNN son baratas en memoria de parámetros pero intensivas en cómputo — por eso se entrenan en GPU, cuyo paralelismo masivo está hecho exactamente para este patrón de «misma operación pequeña repetida en todas partes».
:::

## 13.2 · Optimizadores: momentum, RMSProp y Adam

La tabla de la clase resume la genealogía de los optimizadores modernos:

| Optimizador | Idea central | Detalle |
|---|---|---|
| **SGD + momentum** | Memoria de gradiente: acumula una 'velocidad' $v \leftarrow \mu v + \nabla J$ y actualiza con $v$ | Amortigua el zigzag en barrancos y atraviesa mesetas (la visualización de distill.pub vista en clase) |
| **RMSProp** (Hinton) | Tasa adaptativa por parámetro: divide el gradiente por la raíz del promedio móvil de sus cuadrados | «Anula oscilaciones dentro de la trayectoria»: frena dimensiones ruidosas, acelera las estables |
| **Adam** (Kingma y Ba) | Momentum + RMSProp a la vez (momentos de orden 1 y 2, con corrección de sesgo inicial) | El default robusto actual; típicamente η ≈ 1e-3 y a correr |

Conviene escribir las ecuaciones completas, porque las tres construyen una sobre otra y en un examen se preguntan juntas.

**SGD con momentum.** El SGD puro actualiza $\theta \leftarrow \theta - \eta \nabla J(\theta)$ y sufre en los «barrancos»: superficies donde la pérdida cae rápido en una dirección y casi nada en otra, donde el gradiente rebota de pared a pared. Momentum añade una media móvil exponencial del gradiente — una *velocidad* con inercia física, gobernada por el coeficiente de momentum $\mu$:

$$v \leftarrow \mu v + \nabla J(\theta), \qquad \theta \leftarrow \theta - \eta\, v$$

Con $\mu \approx 0.9$ (el valor estándar), las componentes del gradiente que cambian de signo en cada paso (el zigzag transversal del barranco) se cancelan en la media, mientras que las componentes consistentes (el avance por el fondo del valle) se acumulan. Resultado: menos oscilación, más velocidad de crucero, y suficiente inercia para atravesar mesetas donde el gradiente instantáneo es casi cero.

**RMSProp.** Ataca otro problema: no todas las dimensiones de $\theta$ necesitan la misma tasa de aprendizaje. RMSProp mantiene un promedio móvil del *cuadrado* del gradiente por parámetro y normaliza cada actualización con su raíz:

$$s \leftarrow \rho\, s + (1-\rho)\,(\nabla J)^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{s} + \epsilon}\, \nabla J$$

Un parámetro con gradientes grandes y ruidosos acumula $s$ grande y recibe pasos pequeños («frena dimensiones ruidosas»); uno con gradientes pequeños y estables recibe pasos relativamente grandes («acelera las estables»). Curiosidad histórica: RMSProp nunca se publicó como paper — Hinton lo propuso en una diapositiva de su curso de Coursera, y la comunidad lo adoptó citando «Lecture 6e». Como dato práctico, sigue muy vivo: las recetas de Keras de Albon compilan sus redes con `optimizer="rmsprop"` como elección por defecto (Albon, cap. 20).

**Adam (Adaptive Moment Estimation).** Combina ambas ideas: un momento de orden 1 (la media del gradiente, como momentum) y un momento de orden 2 (la media del cuadrado, como RMSProp):

$$m \leftarrow \beta_1 m + (1-\beta_1)\nabla J, \qquad v \leftarrow \beta_2 v + (1-\beta_2)(\nabla J)^2$$

$$\hat{m} = \frac{m}{1-\beta_1^t}, \qquad \hat{v} = \frac{v}{1-\beta_2^t}, \qquad \theta \leftarrow \theta - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

La **corrección de sesgo** ($\hat{m}, \hat{v}$) merece explicación porque suele quedar como caja negra: $m$ y $v$ se inicializan en cero, así que durante las primeras iteraciones las medias móviles están sesgadas hacia cero (aún no han «visto» suficientes gradientes). Dividir por $1-\beta^t$ — que vale casi 0 al principio y tiende a 1 con el tiempo — infla las primeras estimaciones exactamente lo necesario para compensar. Sin esta corrección, Adam daría pasos minúsculos al arrancar. Los defaults del paper ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\eta = 10^{-3}$) funcionan sorprendentemente bien en una gama enorme de problemas, y por eso Adam es el punto de partida estándar.

:::note[CONCEPTO CLAVE]
Adam reduce la sensibilidad a la tasa de aprendizaje, pero no la elimina: el learning rate sigue siendo el hiperparámetro individual más importante del entrenamiento. La jerarquía práctica es: prueba Adam con η = 1e-3; si diverge, baja a 1e-4; si converge pero lento, sube a 1e-2. Solo después toca el resto.
:::

## 13.3 · Regularización moderna: dropout y batch normalization

**Dropout:** ya se explicó en §12.2 (mecanismo y valores 0.2/0.5). El único matiz nuevo aquí es el escalado en inferencia: si durante el entrenamiento cada neurona estuvo activa solo con probabilidad $1-p$, en inferencia (todas activas) las activaciones serían sistemáticamente mayores de lo que la capa siguiente espera. La solución clásica multiplica las activaciones por $1-p$ en inferencia; la implementación moderna (*inverted dropout*, la de los frameworks actuales) divide por $1-p$ durante el entrenamiento, de modo que en inferencia no hay que hacer nada — la red se usa tal cual.

**Batch normalization:** normaliza las activaciones de cada capa con la media y desviación del mini-batch (y dos parámetros aprendibles que reescalan). Es la idea de 'normalizar las entradas' de la Clase 2, aplicada *dentro de* la red: estabiliza y acelera el entrenamiento y permite tasas de aprendizaje mayores. En fórmulas, para cada activación $x$ dentro del mini-batch $B$:

$$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma\, \hat{x} + \beta$$

donde $\mu_B$ y $\sigma_B^2$ son la media y varianza del mini-batch, y $\gamma, \beta$ son parámetros **aprendibles** que devuelven a la red la libertad de deshacer la normalización si le conviene (sin ellos, toda capa estaría condenada a producir salidas con media 0 y varianza 1, lo que limitaría su expresividad). Una cortesía notacional: este $\gamma$ no es una tasa de aprendizaje — la tasa de aprendizaje en este manual es siempre $\eta$ —, sino un parámetro que la red aprende; y este $\beta$ nada tiene que ver con los $\beta_1, \beta_2$ de Adam. El motivo por el que permite learning rates mayores: al mantener las activaciones en un rango estable capa tras capa, evita que un paso grande de gradiente empuje las activaciones a las zonas saturadas (donde el gradiente muere, el problema de 12.4) o las haga explotar.

:::caution[ERROR TÍPICO]
Olvidar que dropout y batch norm se comportan **distinto en entrenamiento y en inferencia**. Dropout se desactiva al predecir; batch norm deja de usar las estadísticas del batch actual y usa medias móviles acumuladas durante el entrenamiento. Los frameworks lo gestionan con un flag de modo (`model.eval()` en PyTorch, `training=False` en Keras) — y olvidarlo es de los bugs más comunes en deep learning: predicciones erráticas que «a veces salen bien». Nota además la conexión con la Clase 4: usar estadísticas calculadas sobre datos de test sería una forma de data leakage (ver §5); batch norm lo evita congelando las estadísticas de entrenamiento.
:::

:::tip[NIVEL EXPERTO]
Dropout y batch norm no siempre conviven bien: BN ya tiene un efecto regularizador suave (el ruido de estimar $\mu_B, \sigma_B$ con un batch finito), y aplicar dropout antes de una capa BN distorsiona las estadísticas que BN aprende. La práctica moderna en CNN es usar batch norm de forma generalizada y reservar dropout para las capas densas finales — o prescindir de él. En los Transformers, en cambio, se usa *layer normalization*, que vemos enseguida junto con las conexiones residuales.
:::

### Inicializaciones, residuales y clipping: lo anunciado en la Clase 7

La Clase 7 dejó tres promesas pendientes al diagnosticar el gradiente desvaneciente y su gemelo explosivo (§12.4). Las tres comparten objetivo: que la señal — activaciones a la ida, gradientes a la vuelta — conserve una escala sana al atravesar muchas capas.

**Inicializaciones Xavier/He.** La receta de §12.1 («números aleatorios pequeños») rompe la simetría, pero no dice *cuán* pequeños, y ahí se juega la partida: si la varianza de los pesos es un poco alta, las activaciones crecen capa a capa y el gradiente explota; si es un poco baja, se encogen y el gradiente se desvanece — desde el paso 0, antes de haber aprendido nada. Las inicializaciones modernas eligen esa varianza exactamente para mantener estable la varianza de activaciones y gradientes capa a capa:

- **Xavier/Glorot** (para tanh y sigmoide): $\text{Var}(W) = \dfrac{2}{n_\text{in} + n_\text{out}}$, donde $n_\text{in}$ y $n_\text{out}$ son las unidades que entran y salen de la capa. Su versión uniforme: $W \sim U\!\left[-\sqrt{\tfrac{6}{n_\text{in}+n_\text{out}}},\; +\sqrt{\tfrac{6}{n_\text{in}+n_\text{out}}}\right]$.
- **He** (para ReLU, que silencia la mitad de las activaciones y necesita compensarlo): $\text{Var}(W) = \dfrac{2}{n_\text{in}}$.

En Keras: `kernel_initializer="glorot_uniform"` es el default de las capas `Dense`; con ReLU conviene pedir `"he_normal"`.

**Conexiones residuales y layer normalization.** La conexión residual (He et al., 2016) reformula cada bloque como $y = F(x) + x$: el bloque ya no aprende la transformación completa, solo la *corrección* sobre la identidad. La consecuencia para el gradiente es decisiva: en el backward, la derivada de $y$ respecto de $x$ incluye un término identidad, así que el gradiente siempre tiene una autopista por la que fluir intacto hacia las primeras capas — es lo que permite apilar decenas (o cientos) de capas sin que se congelen. Su compañera habitual es la **layer normalization**: normaliza cada instancia a través de sus features, no cada feature a través del batch como la batch norm que acabamos de ver. Al ser invariante al tamaño de batch (funciona igual con batch de 1 que de 1.024), es el estándar en los transformers, donde el bloque «atención + residual + LayerNorm» se repite como patrón arquitectónico.

**Gradient clipping.** El remedio directo a los gradientes explosivos, típicos de RNN y transformers: si la norma global del gradiente supera un umbral $\tau$, se reescala para que no lo supere,

$$\text{si } \lVert g \rVert > \tau: \quad g \leftarrow g \cdot \frac{\tau}{\lVert g \rVert}$$

con $\tau$ típico de 1.0. No cambia la dirección del paso, solo lo acorta: un cinturón de seguridad barato que evita que un batch desafortunado lance los pesos a la estratosfera. En Keras es un argumento del optimizador: `Adam(clipnorm=1.0)`.

## 13.4 · Transfer learning y Transformers

**Transfer learning:** una red entrenada en un dataset gigante ya aprendió bordes, texturas y formas genéricas; se reutiliza congelando sus capas como extractor de features y reentrenando solo la cabeza (o haciendo fine-tuning suave de todo). Es la opción correcta cuando tienes pocos datos.

Huyen lo formaliza así: transfer learning es la familia de métodos donde un modelo desarrollado para una tarea se reutiliza como **punto de partida** para otra. Primero se entrena un *base model* en una *base task* — que típicamente es una tarea con datos baratos y abundantes. El modelado de lenguaje es el candidato perfecto porque **no requiere etiquetas**: cualquier texto sirve (libros, Wikipedia, chats) y la tarea es predecir el siguiente token de una secuencia. El modelo entrenado se aplica después a la *downstream task* que de verdad interesa — análisis de sentimiento, detección de intención, question answering — de tres maneras posibles (Huyen, cap. 4):

1. **Zero-shot**: usar el modelo base directamente, sin reentrenar nada (a veces formateando la entrada con un *prompt* que induce la salida deseada).
2. **Feature extraction**: congelar el modelo y usar sus representaciones como entrada de otro modelo.
3. **Fine-tuning**: hacer pequeños cambios al modelo base — seguir entrenándolo (entero o en parte) con los datos de la tarea destino.

Tres argumentos de Huyen explican por qué esto es hoy la práctica estándar y no una técnica de nicho: (a) incluso con muchos datos etiquetados, partir de un modelo preentrenado suele mejorar el resultado frente a entrenar desde cero; (b) una parte no trivial de los modelos en producción son resultado de transfer learning — detectores de objetos que parten de modelos preentrenados en ImageNet, clasificadores de texto que parten de BERT o GPT — y además abarata la entrada al ML porque reduce el coste de etiquetado; y (c) la tendencia empírica es que cuanto más grande el modelo base, mejor su rendimiento downstream — y entrenar esos modelos cuesta decenas de millones de dólares (la estimación para GPT-3), así que el futuro previsible es que unas pocas organizaciones entrenen los modelos base y el resto de la industria los use directamente o los afine. Para un ML Engineer, saber hacer fine-tuning bien vale más que saber entrenar desde cero.

Antes del Transformer, las secuencias se procesaban con redes recurrentes (RNN/LSTM): un estado oculto que se actualiza token a token. Funcionan, pero leen en serie (lento de entrenar) y la información de tokens lejanos se diluye al pasar por tantos pasos — el gradiente desvaneciente de 12.4, ahora en el tiempo. La **atención** nació como parche (el decoder 'mira' todos los estados del encoder con pesos softmax, como en la diapositiva de Manning) y el Transformer dio el paso final: quitar la recurrencia y quedarse solo con la atención.

El Transformer (2017) reemplaza la recurrencia por atención: cada token construye una consulta $Q$, una clave $K$ y un valor $V$, y decide a qué otros tokens mirar. La fórmula de auto-atención de la diapositiva:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V$$

:::note[DE LAS DIAPOSITIVAS]
Lectura de la fórmula según la clase: $QK^{\top}$ «indica la relación entre 2 palabras», se escala por $\sqrt{d_k}$ y se normaliza con softmax para crear una distribución de pesos; multiplicar por $V$ aplica esa transformación sobre los tokens de la secuencia. El Transformer original usa self-attention para crear embeddings con dependencias de largo alcance y se entrena con self-supervised learning (aprovechar la estructura implícita: completar frases o imágenes); luego fine-tuning o feature extraction para tareas con corpus pequeños. Los modelos actuales toman estas ideas usando solo el encoder, solo el decoder, o ambos (sequence-to-sequence).
:::

Para desempaquetar la fórmula paso a paso: cada token se proyecta (con tres matrices aprendidas) en tres vectores con roles distintos — la *query* «qué estoy buscando», la *key* «qué ofrezco para que me encuentren» y el *value* «qué información aporto si me eligen». El producto $QK^{\top}$ calcula todas las similitudes query-key entre pares de tokens de la secuencia a la vez; la división por $\sqrt{d_k}$ evita que, con vectores de dimensión alta, esos productos punto crezcan tanto que el softmax se sature en regiones de gradiente casi nulo (otra vez la lección de 12.4: mantener las activaciones donde hay gradiente); el softmax convierte cada fila en una distribución de pesos que suma 1; y la multiplicación final por $V$ produce, para cada token, una **media ponderada de los valores de todos los demás** — su nueva representación, contextualizada. «Banco» junto a «pez» y «banco» junto a «hipoteca» salen con vectores distintos: eso es la dependencia de largo alcance que la RNN diluía.

Y para quitarle a la fórmula el último misterio, calculémosla completa con una secuencia de juguete: 3 tokens con $d_k = 2$. Elegimos $Q = K$ (cada token busca a quien se le parezca, incluido él mismo) y valores $V$ bien separados para ver el mezclado:

```python
Q = K = np.array([[1., 0.], [0., 1.], [1., 1.]])   # 3 tokens, d_k = 2
V = np.array([[1., 2.], [3., 4.], [5., 6.]])
puntajes = Q @ K.T / np.sqrt(2)                     # QK^T / raiz(d_k)
pesos = np.exp(puntajes) / np.exp(puntajes).sum(axis=1, keepdims=True)
print("QK^T (similitudes):\n", (Q @ K.T))
print("escaladas por raiz(2):\n", puntajes.round(2))
print("pesos de atencion (softmax por filas):\n", pesos.round(2))
print("salida = pesos @ V:\n", (pesos @ V).round(2))
```

**Salida**

```text
QK^T (similitudes):
 [[1. 0. 1.]
 [0. 1. 1.]
 [1. 1. 2.]]
escaladas por raiz(2):
 [[0.71 0.   0.71]
 [0.   0.71 0.71]
 [0.71 0.71 1.41]]
pesos de atencion (softmax por filas):
 [[0.4  0.2  0.4 ]
 [0.2  0.4  0.4 ]
 [0.25 0.25 0.5 ]]
salida = pesos @ V:
 [[3.   4.  ]
 [3.41 4.41]
 [3.51 4.51]]
```

Sigue el rastro de los números: $QK^{\top}$ mide todas las similitudes por pares (el token 3, $[1,1]$, se parece a todos; el 1 y el 2 son ortogonales entre sí); la división por $\sqrt{2}$ modera los puntajes antes del softmax; y cada fila de pesos suma 1. La salida es exactamente lo que promete la teoría: **cada token sale como media ponderada de los valores de todos** — la fila 1, $[3.00, 4.00]$, es $0.40\cdot[1,2] + 0.20\cdot[3,4] + 0.40\cdot[5,6]$ —, y el token 3, que atiende sobre todo a sí mismo (peso 0.50), produce la salida más cercana a su propio valor $[5,6]$.

:::note[PRACTÍCALO]
Recalcula la salida cambiando $V$ (por ejemplo, `V = np.array([[10., 0.], [0., 10.], [1., 1.]])`) **sin tocar $Q$ ni $K$**: los pesos de atención no cambian — quién mira a quién se decide entre queries y keys —, pero la salida sí. Es la división del trabajo de la fórmula: $QK^{\top}$ decide las mezclas, $V$ pone el contenido.
:::

Dos consecuencias de quitar la recurrencia, ambas señaladas por Huyen (cap. 5):

- **Paralelismo**: una RNN procesa los tokens en orden secuencial (el token $t$ espera al $t-1$); un Transformer los procesa **en paralelo**, lo que aprovecha la GPU al máximo y es la razón material de que se puedan entrenar con corpus de toda la web.
- **Positional embeddings**: el precio del paralelismo es que el orden de las palabras deja de venir implícito — «un perro muerde a un niño» y «un niño muerde a un perro» tendrían la misma representación. Hay que inyectar la posición explícitamente: cada posición recibe su propio vector (aprendido, como una palabra más del vocabulario — así lo hace BERT — o fijo, construido con senos y cosenos como en el Transformer original) que se **suma** al embedding del token. No se usan las posiciones crudas 0, 1, 2… porque las redes funcionan mal con entradas sin varianza unitaria — exactamente el motivo por el que escalamos features desde la Clase 2.

Sobre el **self-supervised learning**: la genialidad es convertir datos sin etiquetar en un problema supervisado gratis. BERT entrena tapando tokens al azar y pidiendo a la red que los reconstruya (encoder bidireccional: ve el contexto a ambos lados); GPT entrena prediciendo el siguiente token (decoder autoregresivo: solo ve el pasado). Un detalle curioso del entrenamiento de BERT que cuenta Huyen al hablar de perturbación como aumento de datos: el modelo elige el 15% de los tokens de cada secuencia y reemplaza el 10% de esos elegidos por palabras *aleatorias* («My dog is hairy» → «My dog is apple»); esa pequeña fracción de ruido sin sentido mejora ligeramente el rendimiento final (Huyen, cap. 4). De ahí salen las tres familias actuales: solo-encoder (BERT y variantes: clasificación, embeddings), solo-decoder (GPT y descendientes: generación), y encoder–decoder o sequence-to-sequence (T5, traducción y tareas texto-a-texto).

:::tip[NIVEL EXPERTO]
Mapa mental para elegir arquitectura: tabular → ensambles de árboles primero; imágenes → CNN (o ViT con muchos datos); texto y secuencias → Transformers; series de tiempo cortas → hasta una red pequeña o un modelo clásico. Y siempre: si hay un modelo preentrenado del dominio, transfer learning antes que entrenar desde cero. Recuerda además que el deep learning no reemplaza a los algoritmos clásicos: en producción conviven y se combinan (ver §12.5). Al elegir modelo, compara no solo la métrica de accuracy sino datos necesarios, coste de cómputo, latencia de inferencia e interpretabilidad (Huyen, cap. 6).
:::

## 13.5 · Los optimizadores, compitiendo en vivo

El experimento de la clase enfrenta tres configuraciones del mismo `MLPClassifier` sobre el dataset de lunas, para ver en las curvas de pérdida lo que la teoría de 13.2 promete:

```python
fig, ax = plt.subplots(figsize=(7.0, 3.0))
configs = [("SGD puro", dict(solver="sgd", momentum=0.0,
                             learning_rate_init=0.05), GRIS),
           ("SGD + momentum 0.9", dict(solver="sgd", momentum=0.9,
                             learning_rate_init=0.05), AZUL),
           ("Adam", dict(solver="adam", learning_rate_init=0.01), VERDE)]
for nombre, kw, color in configs:
    r = MLPClassifier(hidden_layer_sizes=(16,), max_iter=220,
                      random_state=SEMILLA, **kw).fit(Xm, ym)
    ax.plot(r.loss_curve_, color=color, lw=1.7,
            label=f"{nombre} (final {r.loss_curve_[-1]:.3f})")
ax.set(title="Misma red, tres optimizadores (lunas)", xlabel="época",
       ylabel="pérdida"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
```

![Curvas de pérdida de tres optimizadores sobre el dataset de lunas](../../../assets/figuras/fig_p068_1.png)
*Figura 13.1 — Curvas de pérdida por época de la misma red entrenada con tres optimizadores sobre el dataset de lunas: SGD puro (gris) desciende lento y se estanca cerca de 0.294, mientras que SGD con momentum 0.9 (azul, final 0.149) y Adam (verde, final 0.146) caen en picado en las primeras épocas y terminan prácticamente empatados muy por debajo.*

Cómo leer el resultado: las tres curvas parten de la misma pérdida inicial (misma red, misma semilla), pero el SGD puro desciende a trompicones y se queda atrás; añadir momentum 0.9 suaviza la curva y la hunde más rápido — la inercia cancelando el zigzag —; y Adam suele dominar desde las primeras épocas gracias a su tasa adaptativa por parámetro. La etiqueta de cada curva imprime la pérdida final: el ranking típico es Adam < momentum < SGD puro, aunque en un problema tan pequeño las diferencias son modestas — la brecha se vuelve dramática en redes profundas y datasets grandes.

Dos avisos de implementación: `MLPClassifier` de scikit-learn solo ofrece `sgd`, `adam` y `lbfgs` como solvers — no hay RMSProp, por eso la comparación de la clase salta de momentum a Adam. Y `loss_curve_` registra la pérdida **de entrenamiento**: sirve para comparar velocidad de optimización, no para diagnosticar overfitting (para eso necesitarías una curva de validación, como en la sección 4).

:::note[PRACTÍCALO]
Repite el experimento variando `learning_rate_init`: con 0.5 verás a SGD+momentum oscilar o divergir mientras Adam aguanta; con 0.001 verás a todos converger pero a cámara lenta. Es la forma más rápida de interiorizar que el learning rate manda incluso con optimizadores adaptativos. Después prueba `solver="lbfgs"`: en datasets pequeños como lunas, este método de segundo orden suele ganar a todos — un recordatorio de que los defaults de deep learning están pensados para datos grandes.
:::

## 13.6 · La convolución, calculada a mano

Para quitarle el misterio: un filtro 2×2 deslizándose sobre una 'imagen' 4×4 (sin padding, paso 1) produce un mapa 3×3. Cada celda es un producto punto local:

```python
img = np.array([[1, 2, 0, 1],
                [0, 1, 2, 3],
                [1, 0, 1, 2],
                [2, 1, 0, 1]], dtype=float)
filtro = np.array([[1, 0],
                   [0, -1.]])              # detector de 'diagonal'
mapa = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        mapa[i, j] = (img[i:i+2, j:j+2] * filtro).sum()
print("mapa de activación:\n", mapa)
print("parámetros del filtro: 4 (+1 bias) — y se REUSA en toda la imagen.")
print("una capa densa equivalente 16->9 necesitaría 16*9 =", 16*9, "pesos.")
```

**Salida**

```text
mapa de activación:
 [[ 0.  0. -3.]
 [ 0.  0.  0.]
 [ 0.  0.  0.]]
parámetros del filtro: 4 (+1 bias) — y se REUSA en toda la imagen.
una capa densa equivalente 16->9 necesitaría 16*9 = 144 pesos.
```

Merece la pena leer el mapa celda a celda. El filtro $\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$ calcula, para cada parche 2×2, «esquina superior izquierda menos esquina inferior derecha»: responde con 0 cuando la diagonal es constante y con valores grandes cuando hay un salto a lo largo de ella. En esta imagen casi todos los parches tienen diagonales iguales (por eso tantos ceros — el filtro «no ve» su patrón), y solo el parche superior derecho $\begin{bmatrix} 0 & 1 \\ 2 & 3 \end{bmatrix}$ dispara la activación: $0 \cdot 1 + 1 \cdot 0 + 2 \cdot 0 + 3 \cdot (-1) = -3$. Eso es exactamente lo que hace un mapa de activación: señalar **dónde** aparece el patrón del filtro. El signo también informa: un valor negativo grande indica el patrón invertido (la diagonal crece en vez de decrecer); tras la convolución, una ReLU se quedaría solo con las coincidencias de un signo, y por eso las CNN aprenden a menudo pares de filtros simétricos.

Este bucle es idéntico, en espíritu, al `cv2.filter2D(image, -1, kernel)` con el que Albon aplica kernels de blur y sharpening a fotografías reales (Albon, cap. 8): la única diferencia es que aquí el kernel lo elegimos nosotros con fines didácticos y en una CNN lo elige el gradiente.

:::tip[NIVEL EXPERTO]
El doble bucle `for` es pedagógico, no profesional: en Python puro sería inviable para imágenes reales. La regla de McKinney aplica con toda su fuerza: las operaciones vectorizadas de NumPy son «uno o dos órdenes de magnitud (o más) más rápidas que sus equivalentes en Python puro» (McKinney, cap. 4). Los frameworks de deep learning van más allá: reorganizan todos los parches en columnas de una matriz gigante (truco *im2col*) y convierten la convolución entera en **una sola multiplicación de matrices**, que es la operación para la que GPUs y TPUs están optimizadas. La convolución moderna es, por dentro, álgebra lineal densa.
:::

:::note[PRACTÍCALO]
Cambia el filtro a `[[1, -1], [1, -1]]` (detector de bordes verticales) y a `np.ones((2,2))/4` (promedio, el mini-blur de Albon) y predice el mapa antes de ejecutar. Después añade padding de ceros alrededor de `img` (con `np.pad(img, 1)`) y verifica con la fórmula de 13.1 que el mapa pasa de 3×3 a 5×5.
:::

## 13.7 · La receta completa de entrenamiento (síntesis de la Clase 8)

| Paso | Decisión por defecto | Por qué |
|---|---|---|
| 1. Preparar datos | Estandarizar entradas; partir train/val/test | Clases 2 y 4: el gradiente y la honestidad lo exigen |
| 2. Arquitectura | La más simple que pueda funcionar; salida según el problema | Capa de salida: lineal / sigmoide / softmax (Clase 7) |
| 3. Activaciones | ReLU en ocultas | Evita el gradiente desvaneciente (12.4) |
| 4. Optimizador | Adam, η ≈ 1e-3, mini-batches 32–128 | Robusto sin afinar (13.5) |
| 5. Regularizar | Early stopping + dropout y/o L2 + batchnorm | Controlar varianza (secciones 7 y 13.3) |
| 6. Monitorear | Curvas de pérdida train/val cada época | Diagnóstico sesgo–varianza en vivo (sección 4) |
| 7. Iterar | Sobreajusta primero un lote pequeño; luego regulariza | Si no puede memorizar 100 ejemplos, hay un bug |

El truco del paso 7 — una red sana debe poder llevar la pérdida a ~0 en un lote pequeño; si no puede, el problema es de código o de datos, no de hiperparámetros — se desarrolló en §12.5.

Dos ampliaciones de la receta que los libros aportan y que en la práctica profesional son parte del estándar:

**Data augmentation (un paso 1.5 implícito cuando hay imágenes).** Aumentar datos es ya «un paso estándar en muchas tareas de visión por computador», y útil incluso cuando hay datos de sobra, porque hace al modelo más robusto al ruido (Huyen, cap. 4). Huyen distingue tres familias: (1) **transformaciones simples que preservan la etiqueta** — recortar, voltear, rotar, borrar trozos: un perro rotado sigue siendo un perro — que pueden duplicar o triplicar el training set casi gratis (la cita del paper de AlexNet: las imágenes transformadas se generan en CPU mientras la GPU entrena el batch anterior, así que «estos esquemas son, en efecto, computacionalmente gratuitos»); (2) **perturbación** — añadir ruido, aleatorio o adversarial: entrenar con muestras ruidosas ayuda al modelo a reconocer los puntos débiles de su frontera de decisión; y (3) **síntesis de datos**. En Keras esto se hace declarativamente con `ImageDataGenerator` (Albon, cap. 20):

```python
# Aumento de datos en Keras (receta 20.16 de Albon)
from keras.preprocessing.image import ImageDataGenerator

augmentation = ImageDataGenerator(featurewise_center=True,  # estandarizar píxeles
                                  zoom_range=0.3,            # zoom aleatorio
                                  width_shift_range=0.2,     # desplazamiento aleatorio
                                  horizontal_flip=True,      # volteo aleatorio
                                  rotation_range=90)         # rotación aleatoria

augment_images = augmentation.flow_from_directory("raw/images",
                                                  batch_size=32,
                                                  class_mode="binary",
                                                  save_to_dir="processed/images")
```

El generador produce las variantes sobre la marcha, batch a batch, durante el entrenamiento — no hace falta materializar el dataset aumentado en disco.

**Cuando una GPU no basta: entrenamiento distribuido.** Hoy es la norma entrenar modelos grandes en varias máquinas, y Huyen resume las dos estrategias que un ML Engineer debe distinguir (Huyen, cap. 6):

- **Data parallelism** — la más común y la que soportan todos los frameworks: cada máquina tiene una copia completa del modelo, se reparte el dato, y se acumulan los gradientes. El dilema técnico: con **SGD síncrono**, todas las máquinas esperan a la más lenta (*stragglers*, problema que crece con el número de workers); con **SGD asíncrono**, los pesos se actualizan con gradientes «rancios» (*gradient staleness*) — aunque en la práctica, cuando el modelo tiene muchos pesos, las actualizaciones son dispersas y ambos convergen de forma parecida. Otro efecto colateral: el batch efectivo se multiplica por el número de máquinas (GPT-3 entrenó con batch de 3,2 millones), lo que obliga a subir el learning rate, pero con rendimientos decrecientes a partir de cierto punto.
- **Model parallelism** — partes distintas del modelo viven en máquinas distintas (las primeras capas en una, las siguientes en otra). Ojo con el nombre: si la capa 2 necesita la salida de la capa 1, no hay paralelismo real, solo partición; el **pipeline parallelism** lo recupera troceando cada mini-batch en micro-batches que avanzan en cadena por las máquinas, como una línea de montaje. Ambos paradigmas se combinan en la práctica.

Y un truco intermedio antes de distribuir: el **gradient checkpointing** intercambia cómputo por memoria (recalcula activaciones en el backward en vez de almacenarlas), permitiendo entrenar modelos hasta 10 veces más grandes en la misma GPU a cambio de ~20% más tiempo.

## 13.8 · Embeddings: lo que las redes dejan como herencia

Las capas intermedias de una red entrenada convierten cada entrada — palabra, imagen, cliente — en un vector denso donde la cercanía geométrica significa similitud semántica: eso es un **embedding**. Es el producto más reutilizable del deep learning: el feature extraction de la diapositiva de Transformers consiste exactamente en tomar esos vectores y dárselos a un modelo clásico de este curso (una logística, un k-medias, un k-NN). Búsqueda semántica, sistemas de recomendación y la detección de duplicados modernos son, por dentro, k-NN sobre embeddings — el círculo completo entre la Clase 8 y los algoritmos de las Clases 2-12.

La definición compacta de Huyen: «un embedding es un vector que representa una pieza de datos», y el conjunto de todos los embeddings generados por el mismo algoritmo para un tipo de datos forma un **espacio de embeddings**, donde todos los vectores tienen la misma dimensión y son comparables entre sí (Huyen, cap. 5). El matiz importante de esa definición es que la similitud geométrica solo tiene sentido *dentro* del mismo espacio: comparar un embedding de BERT con uno de word2vec es comparar coordenadas de mapas distintos.

Que esto no es solo cosa de palabras lo demuestran los casos industriales que recopila Huyen: plataformas de ecommerce como Criteo y Coveo mantienen embeddings de **productos**; Pinterest tiene embeddings de imágenes, de grafos e incluso de consultas de búsqueda; y hay una línea activa de investigación en embeddings universales multimodales. El patrón «red preentrenada que genera embeddings + modelo clásico encima» es arquitectura de producción corriente: BERT o GPT generando los vectores que consume una regresión logística.

Hay además una lección de sistemas escondida aquí, muy propia del salto de Data Analyst a ML Engineer: los embeddings se pueden **precomputar**. En los sistemas de recomendación basados en sesiones, los embeddings de los ítems se calculan por lotes (batch features) y se sirven desde un almacén, mientras que solo la parte ligera del modelo se ejecuta en tiempo real (Huyen, cap. 7). El trabajo caro del deep learning se hace una vez, offline; el k-NN sobre los vectores se hace barato, online.

:::note[CONCEPTO CLAVE]
La jerarquía de la sección 13.1 (bordes → texturas → partes → objetos) y los embeddings son la misma idea vista desde dos lados: las capas profundas de la red construyen representaciones cada vez más abstractas, y el embedding es simplemente *cortar la red* justo antes de la capa de salida y quedarse con esa representación. Por eso el transfer learning funciona: lo que se transfiere es, literalmente, el espacio de embeddings aprendido.
:::

## Aplicaciones reales

Los casos de esta lista provienen de Huyen (caps. 1 y 4-7); el apunte de MNIST, de Albon (cap. 20).

- **Búsqueda web**: BERT — 340 millones de parámetros, 1,35 GB — pasó en dos años de ser considerado «demasiado grande, complejo y lento para producción» a usarse en prácticamente todas las búsquedas en inglés de Google. Es el caso ejemplar de cómo el coste de los Transformers se amortiza a escala.
- **Visión por computador en producción**: los detectores de objetos comerciales rara vez se entrenan desde cero; parten de redes preentrenadas en ImageNet y se afinan al dominio. MNIST (70.000 dígitos manuscritos de 28×28) sigue siendo el banco de pruebas de facto para validar arquitecturas convolucionales.
- **Imagen médica**: el dominio clásico del data augmentation — pocos ejemplos etiquetados, coste de etiquetado altísimo (radiólogos), y transformaciones que preservan la etiqueta multiplican el dataset.
- **Ecommerce y recomendación**: embeddings de productos en Criteo y Coveo; embeddings de imágenes, grafos y búsquedas en Pinterest; ítems con embeddings precomputados como batch features servidos en tiempo real.
- **NLP empresarial**: clasificación de texto (toxicidad, sentimiento, intención) con fine-tuning de modelos tipo BERT/GPT en corpus pequeños — el flujo exacto de la diapositiva: self-supervised masivo primero, fine-tuning barato después.
- **Seguridad de modelos**: la fragilidad de las CNN a perturbaciones es real — cambiar **un solo píxel** basta para hacer fallar la clasificación del 67,97% de las imágenes de CIFAR-10 y el 16,04% de las de ImageNet en los modelos estudiados. El entrenamiento adversarial (augmentation con ruido) es la contramedida estándar.

## Errores comunes y malinterpretaciones

- **«El deep learning reemplaza al ML clásico.»** Falso: en producción conviven y se combinan (ver §12.5).
- **Entrenar desde cero con pocos datos.** Si hay un modelo preentrenado del dominio, no usarlo es regalar rendimiento y quemar presupuesto: incluso con datos abundantes, partir de un preentrenado suele mejorar el resultado (Huyen, cap. 4).
- **Aplanar imágenes para una red densa** y esperar que detecte objetos en cualquier posición: sin conectividad local ni pesos compartidos no hay invarianza a la traslación (Albon, cap. 20).
- **Olvidar el modo inferencia**: dropout activo al predecir, o batch norm usando estadísticas del batch de test. Los frameworks lo resuelven con un flag — si las predicciones «bailan» entre llamadas idénticas, este es el primer sospechoso.
- **Creer que Adam exime de ajustar el learning rate.** Reduce la sensibilidad, no la elimina; η sigue siendo el hiperparámetro rey.
- **Confundir la pérdida de entrenamiento con la de validación** al comparar optimizadores (como en 13.5): un optimizador que baja la training loss más rápido no garantiza mejor generalización — el diagnóstico sesgo–varianza de la sección 4 sigue mandando.
- **Escalar el batch sin límite en entrenamiento distribuido**: a partir de cierto punto los rendimientos son decrecientes, y subir el learning rate para compensar desestabiliza la convergencia.
- **Leer $QK^{\top}$ como magia**: es un producto punto — la misma medida de similitud que usa k-NN desde el principio del curso, solo que entre proyecciones aprendidas de los tokens.

## Conexiones con otros temas

- **Clase 2 (escalado de features)**: batch norm es esa misma idea dentro de la red; y los positional embeddings existen, en parte, porque las redes funcionan mal con entradas sin varianza unitaria (Huyen, cap. 5).
- **Clase 4 (validación honesta y data leakage)**: la receta de 13.7 parte de train/val/test; batch norm congela estadísticas de entrenamiento para no contaminar la inferencia.
- **Sección 7 (regularización)**: dropout y L2 son las dos caras — ruido estructural vs. penalización de magnitud — del mismo control de varianza.
- **Sección 12.4 (gradiente desvaneciente)**: explica la ReLU en la receta, la motivación de la atención frente a las RNN, y el escalado por $\sqrt{d_k}$ en la fórmula del Transformer.
- **Clase 7 (softmax y capas de salida)**: el softmax reaparece dos veces en esta clase — como capa final de la CNN y como normalizador de los pesos de atención.
- **Clases 2-12 (k-NN, k-means, regresión logística)**: los embeddings de 13.8 son el puente — los algoritmos clásicos operando sobre representaciones aprendidas son la arquitectura de medio mundo industrial.
- **Hacia MLOps**: entrenamiento distribuido, gradient checkpointing y embeddings precomputados como batch features son la antesala de los temas de despliegue del final del curso.

## Ideas clave para recordar

1. Las capas densas no escalan a imágenes (200M de parámetros en la primera capa para 256×256×3) y además destruyen la estructura espacial; las CNN responden con **conectividad local + pesos compartidos**, que dan eficiencia e invarianza a la traslación.
2. Una CNN **aprende los kernels** que el procesamiento clásico de imágenes diseñaba a mano; apilando convolución → activación → pooling emerge la jerarquía bordes → texturas → partes → objetos.
3. Momentum suaviza el zigzag acumulando velocidad; RMSProp adapta la tasa por parámetro; **Adam combina ambos** con corrección de sesgo y es el default robusto (η ≈ 1e-3).
4. **Dropout** entrena un ensamble implícito de sub-redes (p ≈ 0.2 entrada / 0.5 ocultas); **batch norm** normaliza dentro de la red y permite learning rates mayores. Ambos cambian de comportamiento entre entrenamiento e inferencia.
5. **Transfer learning es la práctica estándar**, no la excepción: base task barata y masiva (self-supervised), downstream task con zero-shot, feature extraction o fine-tuning. Cuanto más grande el modelo base, mejor el downstream (Huyen, cap. 4).
6. El Transformer sustituye la recurrencia por **auto-atención** — $\text{softmax}(QK^{\top}/\sqrt{d_k})\,V$ —, gana paralelismo (y velocidad de entrenamiento) y paga el precio de necesitar positional embeddings.
7. La receta de 13.7 es el protocolo: estandarizar, arquitectura mínima, ReLU, Adam, regularizar, monitorear curvas, y **sobreajustar primero un lote pequeño** como test de sanidad.
8. Los **embeddings** son la herencia reutilizable del deep learning: representaciones densas donde cercanía = similitud, que alimentan a los modelos clásicos del curso y se pueden precomputar para servir barato en producción.

## Preguntas de estudio

1. **¿Por qué una capa densa de 1.024 neuronas sobre una imagen de 256×256×3 necesita ~201 millones de parámetros, y qué dos ideas de las CNN reducen ese coste?**
   *La imagen aplanada tiene 196.608 entradas y cada neurona necesita un peso por entrada (196.608 × 1.024 ≈ 201M). Las CNN usan conectividad local (cada neurona ve solo un parche pequeño) y pesos compartidos (el mismo filtro se desliza por toda la imagen), reduciendo un filtro 3×3×3 a 28 parámetros.*

2. **Además del número de parámetros, ¿qué otro defecto tienen las redes densas sobre imágenes según Albon?**
   *Al aplanar la imagen ignoran la estructura espacial (píxeles vecinos verticales quedan tan «lejos» como píxeles opuestos) y aprenden relaciones globales en vez de patrones locales, por lo que no detectan un objeto si aparece en una posición distinta a la del entrenamiento: carecen de invarianza a la traslación.*

3. **¿Qué problema resuelve la corrección de sesgo de Adam?**
   *Los momentos m y v se inicializan en cero, así que en las primeras iteraciones las medias móviles están sesgadas hacia cero y los pasos serían minúsculos. Dividir por $1-\beta^t$ infla las estimaciones iniciales exactamente lo necesario; el factor tiende a 1 y la corrección desaparece con el tiempo.*

4. **¿En qué se diferencian dropout y batch normalization en inferencia respecto al entrenamiento?**
   *Dropout se desactiva (todas las neuronas activas, con activaciones escaladas — o sin escalar si se usó inverted dropout). Batch norm deja de usar la media y varianza del batch actual y usa las estadísticas móviles acumuladas durante el entrenamiento.*

5. **Define las tres formas de reutilizar un modelo preentrenado según Huyen.**
   *Zero-shot: usarlo directamente sin reentrenar (a veces con prompts). Feature extraction: congelarlo y usar sus representaciones como entrada de otro modelo. Fine-tuning: hacerle pequeños cambios continuando el entrenamiento (total o parcial) con datos de la tarea destino.*

6. **¿Por qué los Transformers necesitan positional embeddings y las RNN no?**
   *Las RNN procesan los tokens en orden, así que la posición viene implícita. El Transformer procesa todos los tokens en paralelo (de ahí su velocidad), por lo que el orden debe inyectarse explícitamente como un vector por posición — aprendido (BERT) o fijo con senos y cosenos (Transformer original) — que se suma al embedding del token.*

7. **En la fórmula de atención, ¿qué papel cumple cada factor: $QK^{\top}$, $\sqrt{d_k}$, softmax y $V$?**
   *$QK^{\top}$ mide la similitud (producto punto) entre cada par de tokens; $\sqrt{d_k}$ escala para evitar que el softmax se sature en zonas de gradiente nulo; el softmax convierte las similitudes en pesos que suman 1; y multiplicar por $V$ produce para cada token una media ponderada de los valores de los demás: su representación contextualizada.*

8. **¿Qué diferencia al SGD síncrono del asíncrono en data parallelism, y cuál es el problema de cada uno?**
   *Síncrono: todas las máquinas esperan los gradientes de todas antes de actualizar — sufre stragglers (la más lenta frena al resto). Asíncrono: cada máquina actualiza al llegar — sufre gradient staleness (gradientes calculados con pesos ya desactualizados). En la práctica, con modelos grandes las actualizaciones son dispersas y ambos convergen de forma similar (Huyen, cap. 6).*

9. **¿Para qué sirve sobreajustar deliberadamente un lote pequeño antes de entrenar en serio (paso 7 de la receta)?**
   *Es el test de sanidad de §12.5: una red sin bugs debe poder llevar la pérdida a ~0 en un lote pequeño; si no puede, el fallo está en el código o en los datos, no en los hiperparámetros.*

10. **¿Por qué se dice que los embeddings cierran el círculo entre la Clase 8 y los algoritmos clásicos del curso?**
    *Porque las representaciones densas que aprende una red (donde cercanía geométrica = similitud semántica) se extraen y se entregan a los modelos clásicos: una logística para clasificar, k-means para agrupar, k-NN para buscar. Búsqueda semántica, recomendación y deduplicación modernas son k-NN sobre embeddings — incluso precomputados como batch features en producción.*
