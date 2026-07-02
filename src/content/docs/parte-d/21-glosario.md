---
title: "21 · Apéndice: glosario español-inglés y referencias"
kicker: "Parte D · Complementos y cierre"
chapterMeta: "1 ejercicio"
---


La literatura, la documentación de sklearn y las entrevistas mezclan ambos idiomas; este mapa evita perderse. La razón práctica es contundente: la documentación oficial de scikit-learn, los papers, Stack Overflow, Kaggle y la inmensa mayoría de los libros de referencia (incluidos los tres que acompañan a estas notas: Huyen, Albon y McKinney) están escritos en inglés, mientras que las clases, los compañeros de equipo y muchos stakeholders hablan en español. Un ML engineer eficaz necesita las dos monedas: pensar y buscar en inglés, explicar y traducir en español.

:::note[CONCEPTO CLAVE]
El vocabulario técnico no es decorativo: es la **interfaz de búsqueda**. Si no sabes que "fuga de datos" se dice *data leakage*, no encontrarás el capítulo de Huyen que la disecciona ni las respuestas de Stack Overflow que la resuelven. La regla práctica del curso: aprende cada concepto con sus dos nombres a la vez, y en código y documentación usa siempre el término inglés (es el que entienden sklearn, Git y tus futuros revisores de código).
:::

A cada entrada del glosario original le añadimos ahora una definición de una o dos frases, de modo que esta tabla sirva también como repaso relámpago de todo el documento antes de un examen o una entrevista. La columna "Dónde vive" apunta a la sección de estas notas donde el concepto se desarrolla con código.

| Español (curso) | Inglés | Definición breve | Dónde vive en este documento |
|---|---|---|---|
| Instancia / ejemplo | Instance / sample | Una fila de la matriz de datos: un objeto individual descrito por sus features (un cliente, una imagen, una flor) (en inglés también *example*). | Sección 4, notación x[i] |
| Característica / variable | Feature | Cada propiedad medible de una instancia: una columna de X (en inglés también *attribute*). Crearlas, transformarlas y seleccionarlas es el *feature engineering* (Huyen, cap. 5). | Secciones 2-3 (columnas de X) |
| Objetivo / etiqueta | Target / label | La variable y que el modelo aprende a predecir: continua en regresión, categórica en clasificación. | y, en todo el documento |
| Conjunto de entrenamiento / validación / prueba | Train / validation / test set | Las tres particiones del dataset: con train se ajustan los parámetros θ, con validation se eligen hiperparámetros y con test se estima **una sola vez** el rendimiento real. | Sección 5 |
| Sobreajuste / subajuste | Overfitting / underfitting | Memorizar el ruido del train (gap grande entre train y test) frente a no capturar ni la señal (error alto en ambos conjuntos). | Sección 4.1 |
| Sesgo y varianza | Bias & variance | Las dos fuentes de error: suposiciones demasiado rígidas del modelo (sesgo) y sensibilidad excesiva a la muestra concreta de entrenamiento (varianza); reducir una suele aumentar la otra. | Sección 4.1 |
| Fuga de datos | Data leakage | Una forma de la etiqueta (o información del futuro o del test) se "filtra" a las features o al preprocesamiento, y esa información no estará disponible en inferencia: el modelo brilla en la evaluación y fracasa en producción (Huyen, cap. 5). | Secciones 5 y 20 (ejercicio 2) |
| Validación cruzada (k particiones) | k-fold cross-validation | Partir el train en k bloques y entrenar k veces dejando cada vez un bloque distinto como validación; promedia el rendimiento usando todos los datos. La versión *stratified* conserva la proporción de clases en cada fold. | Sección 5.1 |
| Descenso de gradiente (por lotes / estocástico) | (Batch / stochastic) gradient descent | Minimización iterativa de J(θ) moviéndose en contra del gradiente; *batch* usa todos los datos en cada paso, *stochastic* una instancia (o mini-lote): más ruidoso pero mucho más barato. | Secciones 8.2 y 8.4 |
| Tasa de aprendizaje | Learning rate (η, lr) | El tamaño del paso del descenso de gradiente: demasiado pequeña, el entrenamiento se eterniza; demasiado grande, la pérdida oscila o diverge. | Secciones 8, 12.2 |
| Función de costo / pérdida | Cost / loss function | La función J(θ) que cuantifica cuán mal predice el modelo; entrenar es minimizarla. Convención frecuente: *loss* para una instancia, *cost* para el promedio sobre el dataset. | Todas las de la Parte C |
| Entropía cruzada | Cross-entropy / log-loss | La pérdida de la clasificación probabilística: castiga logarítmicamente las probabilidades confiadas y equivocadas; minimizarla equivale a maximizar la verosimilitud. | Secciones 9.1 y 6.5 |
| Verosimilitud / posterior / previa | Likelihood / posterior / prior | Vocabulario bayesiano: qué tan probables son los datos dado el modelo (likelihood), qué creo antes de ver datos (prior) y qué creo después (posterior ∝ likelihood × prior). | Secciones 9-10 |
| Matriz de confusión | Confusion matrix | Tabla que cruza clase real contra clase predicha (TP, FP, FN, TN); de ella derivan accuracy, precision, recall y F1 (Albon, cap. 11). | Secciones 6.2 y 6.5 |
| Exhaustividad / sensibilidad | Recall / sensitivity | TP/(TP+FN): de los positivos reales, ¿cuántos detecté? La métrica del costo de "dejar escapar" (fraudes, enfermedades). | Sección 6.2 |
| Frontera de decisión | Decision boundary | La superficie del espacio de features donde el modelo cambia de clase predicha: lineal en logística y SVM lineal, curva con kernels, árboles y redes. | helper de la sección 0 |
| Regla de actualización de pesos | Weight update rule | La receta que dicta cómo cambian los pesos ante cada error u observación; p. ej. la del perceptrón: θ ← θ + η·(y − ŷ)·x. | Sección 11 |
| Retropropagación | Backpropagation | La regla de la cadena aplicada sistemáticamente: propaga el error desde la salida hacia atrás para obtener el gradiente de cada peso de la red. | Secciones 12.1 y 12.3 |
| Gradiente desvaneciente | Vanishing gradient | En redes profundas con activaciones saturantes (sigmoide, tanh) los gradientes se encogen capa a capa y las primeras capas dejan de aprender; motivó ReLU y batch normalization. | Sección 12.4 |
| Abandono / normalización por lotes | Dropout / batch normalization | Dos reguladores de redes: dropout apaga neuronas al azar en cada paso para impedir la coadaptación; batch norm estandariza las activaciones por mini-lote y estabiliza el entrenamiento. | Sección 13.3 |
| Aprendizaje por transferencia / ajuste fino | Transfer learning / fine-tuning | Reaprovechar una red preentrenada en un dataset gigante y reajustar (todas o solo las últimas) capas a tu tarea con pocos datos. | Sección 13.4 |
| Bolsa de modelos / impulso | Bagging / boosting | Dos filosofías de ensamble: bagging entrena modelos en paralelo sobre muestras bootstrap y promedia (reduce varianza); boosting entrena en secuencia y cada modelo corrige los errores del anterior (reduce sesgo). | Sección 14 |
| Muestreo con reemplazo | Bootstrap(ping) | Extraer n instancias **con reemplazo** del dataset original; es la base del bagging y cada muestra deja fuera ≈ 37 % de los datos. | Sección 14.2 |
| Fuera de bolsa | Out-of-bag (OOB) | Las instancias que no entraron en la muestra bootstrap de un árbol; usarlas como validación da una estimación honesta del random forest sin sacrificar una partición extra (Albon, cap. 14). | Sección 14.2 |
| Apilamiento | Stacking | Ensamble que usa las predicciones de varios modelos base como features de entrada de un meta-modelo que aprende a combinarlas. | Sección 14 |
| Agrupamiento / centroide / inercia | Clustering / centroid / inertia | Agrupar instancias sin etiquetas; el centroide es el punto medio de un grupo y la inercia es la suma de distancias cuadradas de cada punto a su centroide (lo que k-means minimiza). | Sección 15 |
| Método del codo / silueta | Elbow method / silhouette | Dos criterios para elegir k: el codo busca dónde la inercia deja de caer rápido; el coeficiente de silueta mide a la vez cohesión interna y separación entre clústeres, en [−1, 1] (Albon, cap. 19). | Secciones 15.1 y 15.4 |
| Mezcla de gaussianas / responsabilidades | Gaussian mixture / responsibilities | Modelo que asume que los datos provienen de k gaussianas; la responsabilidad es la probabilidad de que cada punto pertenezca a cada componente: un clustering *suave*. | Sección 16.1 |
| Esperanza–Maximización | Expectation–Maximization (EM) | Algoritmo iterativo de dos pasos: E estima las responsabilidades con los parámetros actuales, M reestima los parámetros con esas responsabilidades; converge a un máximo local de la verosimilitud. | Sección 16.1 |
| Punto de núcleo / borde / ruido | Core / border / noise point | La taxonomía de DBSCAN: núcleo (≥ MinPts vecinos en radio Eps), borde (vecino de un núcleo sin serlo) y ruido (ninguna de las dos) — detección de outliers gratis. | Sección 16.2 |
| Componentes principales / varianza explicada | Principal components / explained variance | Direcciones ortogonales de máxima varianza de los datos; la varianza explicada indica qué fracción de la información retiene cada componente (Albon, cap. 9). | Sección 17.1 |
| Margen máximo / vectores de soporte | Maximum margin / support vectors | La SVM elige la frontera que maximiza la distancia a los puntos más cercanos de cada clase; esos puntos —los únicos que definen la frontera— son los vectores de soporte. | Sección 17.2 |

### Términos del curso que el glosario original no recogía

El índice del documento usa bastantes más términos de los que cabían en la tabla original. Esta ampliación los recoge con el mismo formato; todos aparecen en las notas, en la sección indicada.

| Español (curso) | Inglés | Definición breve | Dónde vive en este documento |
|---|---|---|---|
| Aprendizaje supervisado / no supervisado | Supervised / unsupervised learning | Aprender con etiquetas y (regresión, clasificación) frente a aprender estructura sin etiquetas (clustering, reducción de dimensionalidad). | Sección 4 |
| Regularización (L1 / L2) | Regularization (Lasso / Ridge) | Penalizar la magnitud de los pesos dentro de J(θ) para limitar la complejidad: L1 lleva pesos exactamente a cero (selección de features implícita); L2 los encoge suavemente (Albon, cap. 13). | Sección 7 |
| Hiperparámetro | Hyperparameter | Perilla que se fija **antes** de entrenar (α, C, k, profundidad, lr) y que el gradiente no aprende; se elige con validación, nunca con el test (Albon, cap. 12). | Secciones 5.3 y 7 |
| Búsqueda en malla / aleatoria | Grid search / randomized search | Probar exhaustivamente (o muestrear al azar) combinaciones de hiperparámetros con validación cruzada: `GridSearchCV` / `RandomizedSearchCV` (Albon, cap. 12). | Sección 5.3 |
| Exactitud | Accuracy | Fracción total de aciertos, (TP+TN)/total; engañosa con clases desbalanceadas. | Sección 6.2 |
| Precisión | Precision | TP/(TP+FP): de lo que marqué positivo, ¿cuánto lo era? El costo de las falsas alarmas. **Falso amigo**: en español coloquial "precisión" suele querer decir accuracy. | Sección 6.2 |
| Puntuación F1 | F1 score | Media armónica de precision y recall: solo es alta si ambas lo son; la métrica por defecto con desbalance. | Sección 6.2 |
| Curva ROC / área bajo la curva | ROC curve / AUC | Tasa de verdaderos positivos contra tasa de falsos positivos al variar el umbral de decisión; el AUC resume la capacidad del modelo de ordenar positivos por encima de negativos (Albon, cap. 11). | Sección 6 |
| Desbalance de clases | Class imbalance | Una clase domina el dataset; obliga a métricas distintas de accuracy, a particiones estratificadas y, a veces, a remuestrear o ponderar clases (Huyen, cap. 4). | Secciones 5.1, 6.2 y 18 |
| Estandarización / escalado | Standardization / feature scaling | Restar la media y dividir por la desviación (z-score) o reescalar a [0, 1] (min-max) para que features de escalas distintas pesen igual; estadísticas solo del train (ver §5). | Secciones 2 y 5 |
| Codificación one-hot / variables ficticias | One-hot encoding / dummy variables | Convertir una variable categórica en columnas binarias (`pd.get_dummies`, `OneHotEncoder`), porque los modelos no operan sobre strings (McKinney, cap. 7; Albon, cap. 5). | Secciones 3 y 18.2 |
| Imputación | Imputation (missing data) | Rellenar valores faltantes (media, mediana, vecinos) como un paso **aprendido**, dentro del pipeline, para no contaminar el test (McKinney, cap. 7). | Sección 3 |
| Tubería | Pipeline | Encadenar preprocesamiento y modelo en un solo objeto, de forma que la validación cruzada reajuste todo con el train de cada fold: el antídoto estructural contra el leakage. | Secciones 5 y 18 |
| Ingeniería de características | Feature engineering | Crear, transformar y seleccionar features; en la práctica suele mover más la aguja que cambiar de algoritmo (Huyen, cap. 5). | Secciones 3 y 18 |
| Árbol de decisión | Decision tree | Particiones sucesivas del espacio mediante preguntas sobre una feature; muy interpretable y muy propenso a sobreajustar — de ahí los ensambles (Albon, cap. 14). | Sección 14 |
| Bosque aleatorio | Random forest | Bagging de árboles más un subconjunto aleatorio de features en cada split, para descorrelacionar los árboles y bajar aún más la varianza (Albon, cap. 14). | Sección 14.2 |
| Vecinos más cercanos | k-nearest neighbors (k-NN) | Predecir por mayoría (o promedio) de los k puntos más cercanos; no hay entrenamiento real, pero es sensible a la escala y a la dimensionalidad (Albon, cap. 15). | Sección 17.3 |
| Maldición de la dimensionalidad | Curse of dimensionality | En alta dimensión todos los puntos quedan lejos de todos y las distancias pierden poder discriminativo; castiga especialmente a k-NN y al clustering basado en distancias. | Sección 17.3 |
| Reducción de dimensionalidad | Dimensionality reduction | Comprimir las m features a unas pocas dimensiones informativas (PCA y afines), para visualizar, acelerar o eliminar ruido (Albon, cap. 9). | Sección 17.1 |
| Truco del kernel | Kernel trick | Calcular productos punto en un espacio de dimensión superior **sin construirlo**, mediante una función kernel (RBF, polinómico); es lo que da fronteras no lineales a la SVM (Albon, cap. 17). | Sección 17.2 |
| Función de activación | Activation function | La no linealidad de cada neurona (sigmoide, tanh, ReLU); sin ella, apilar capas colapsa en un único modelo lineal. | Sección 12 |
| Época / mini-lote | Epoch / mini-batch | Una pasada completa por el conjunto de entrenamiento / el bloque de instancias con el que se calcula cada paso del gradiente. | Secciones 8.4, 11 y 12 |
| Momento | Momentum | Acumular una media móvil de gradientes para amortiguar oscilaciones y acelerar por los valles; combinado con RMSProp da Adam. | Sección 13.2 |
| Parada temprana | Early stopping | Detener el entrenamiento cuando la pérdida de validación deja de bajar: una regularización que no toca la función de costo. | Secciones 7 y 13 |
| Softmax | Softmax | Generalización multiclase de la sigmoide: convierte k puntajes en una distribución de probabilidad que suma 1. | Sección 9.3 |
| Dendrograma / enlace | Dendrogram / linkage | El árbol que registra el orden de fusiones del clustering jerárquico; el criterio de enlace (Ward, completo, promedio) define la distancia entre clústeres. | Sección 15.2 |
| Embedding | Embedding | Vector denso aprendido en el que la cercanía geométrica significa similitud semántica; la herencia más reutilizable de las redes profundas. | Sección 13.8 |
| Vectorización | Vectorization | Sustituir bucles de Python por operaciones sobre arrays completos de NumPy que corren en C: la diferencia entre segundos y minutos (McKinney, cap. 4). | Sección 2 |

:::tip[NIVEL EXPERTO]
El curso asoma a producción en la sección 19.4, pero el vocabulario que domina las entrevistas de *ML engineer* (a diferencia de las de *data scientist*) viene del ciclo de vida completo que describe Huyen (caps. 6-9). Conviene tener estos términos en la recámara: **baseline** — el modelo trivial contra el que toda métrica debe compararse (el caso F1=0.90, en §19.2); **data distribution shift / drift** — la distribución de producción se aleja de la de entrenamiento y el rendimiento se degrada en silencio; **model deployment / serving** y la disyuntiva **online vs. batch prediction** — cómo y cuándo se sirven las predicciones; **monitoring** — vigilar en producción tanto métricas de ML como de negocio; **continual learning** — reentrenar de forma programada o disparada por drift; y **degenerate feedback loop** — cuando las propias predicciones del sistema contaminan el feedback con el que se reentrena, como en los recomendadores que solo muestran lo que ya era popular.
:::

:::note[PRACTÍCALO]
Dos ejercicios de diez minutos que rinden mucho: (1) abre la página de `sklearn.linear_model.LogisticRegression` en la documentación oficial y traduce mentalmente cada parámetro (`penalty`, `C`, `solver`, `max_iter`) al vocabulario del curso usando estas tablas; (2) elige diez términos al azar del glosario y defínelos en voz alta en el **otro** idioma del que estén escritos — es exactamente el formato de pregunta rápida de una entrevista técnica bilingüe.
:::

## 21.1 · La notación del curso, de un vistazo

| Símbolo | Se lee | Definido / usado en |
|---|---|---|
| x[i] | la i-ésima instancia (fila de X) | Sección 4; toda la Parte C |
| n, m | nº de instancias, nº de features | X tiene shape (n, m), sección 2 |
| θ (theta) | los parámetros/pesos que se aprenden (toda β de otros libros es θ aquí) | Secciones 8-12 |
| b | el sesgo/intercepto (θ₀ en las fórmulas de regresión) | Secciones 8, 11-13 y 17.2 |
| η (eta) | tasa de aprendizaje del gradiente — y el shrinkage del boosting (el `eta` de XGBoost) | Secciones 8.2, 11, 12.2 y 14.3 (en sklearn: lr / learning_rate) |
| μ (mu) | coeficiente de momentum | Sección 13.2 |
| γ (gamma) | solo la escala aprendida de batch norm; el `gamma` del kernel RBF es nombre de API, en código | Secciones 13.3 y 17.2 |
| J(θ) | función de costo a minimizar | Tabla maestra de la sección 19 |
| σ(z) | función logística 1/(1+e⁻ᶻ) | Secciones 9, 12 (¡distinta de σ = desviación estándar!) |
| ŷ | la predicción del modelo | En todas partes; ŷ vs y = el error |
| W[l], b[l], A[l] | pesos, sesgos y activaciones de la capa l | Notación de redes, sección 12 |
| μk, Σk, pk | media, covarianza y peso del componente k | GMM y modelo gaussiano, secciones 10 y 16 |
| α (alpha) | exclusivamente fuerza de regularización (y el suavizado de Laplace en 10.4) | Secciones 7 y 10.4; en sklearn, C = 1/α (ver §7) |
| λ_i (lambda) | coeficientes duales de la SVM (en la literatura SVM, α_i) | Sección 17.2 |
| C, gamma (SVM) | dureza del margen y alcance del kernel RBF | Secciones 17.2 y 5.3 |
| k | vecinos (k-NN), folds (CV), clústeres (k-medias) o parámetros libres (AIC/BIC) | El contexto decide: 17.3, 5.1, 15, 16 |
| Eps, MinPts | radio y mínimo de puntos de una región densa | DBSCAN, sección 16.2 |

La tabla ya avisa de las tres colisiones de símbolos más traicioneras; merecen un par de líneas extra porque aparecen una y otra vez en exámenes y en código ajeno:

- **σ con doble vida.** En las secciones 9 y 12, $\sigma(z) = \frac{1}{1+e^{-z}}$ es la función logística; en las secciones 2, 10 y 16, σ es la desviación estándar de una gaussiana. Son objetos sin ninguna relación: una aplasta puntajes a (0, 1), la otra mide dispersión. El contexto (¿hay un argumento z? ¿estamos hablando de distribuciones?) desambigua siempre.
- **η contra γ y `gamma`.** La tasa de aprendizaje del manual es η en todas partes — descenso de gradiente, perceptrón, optimizadores y también el shrinkage del boosting, donde coincide con el `eta` de XGBoost. La γ queda reservada a la escala aprendida de la batch norm (sección 13.3), y el `gamma` de `SVC(kernel="rbf")` es el inverso del alcance del kernel RBF, escrito siempre como nombre de API. Tres objetos sin ninguna relación entre sí.
- **k sobrecargada.** El mismo símbolo cuenta vecinos en k-NN, particiones en k-fold CV y centroides en k-medias — y en AIC/BIC (sección 16) es el número de parámetros libres del modelo. En los tres primeros casos k es un **hiperparámetro** que se elige con validación (o con codo/silueta en clustering, donde no hay etiquetas que validar).

:::note[CONCEPTO CLAVE]
La notación es una **convención local**: Ng escribe los pesos como W y b por capas, Raschka los agrupa en w, las notas usan θ, y sklearn los esconde en `coef_` e `intercept_`. Lo que se conserva entre autores no son las letras sino la estructura: parámetros que se aprenden minimizando un costo, hiperparámetros que se fijan por validación, y una predicción ŷ que se compara con y. Si dominas ese esqueleto, cambiar de libro es solo cambiar de alfabeto.
:::

## 21.2 · Referencias (las fuentes citadas en las diapositivas del curso)

:::note[DE LAS DIAPOSITIVAS]
Esta lista reúne las fuentes que las diapositivas del curso citan clase a clase: los apuntes de Raschka (STAT 479/453) y de Ng (CS229) como columna vertebral, los textos clásicos de la estadística del aprendizaje (Hastie et al.; James et al.), los materiales de clustering (Leskovec et al.; Tsaparas) y los papers fundacionales de los optimizadores y ensambles. Aquí las reescribimos en formato APA —el que te pedirán en cualquier trabajo académico— y les sumamos, como añadidos de esta edición, los tres manuales de O'Reilly que han enriquecido este documento y el clásico de Mitchell (1997).
:::

### Manuales de referencia usados en este documento

- Albon, C. (2018). *Machine learning with Python cookbook: Practical solutions from preprocessing to deep learning*. O'Reilly Media. — *Recetario de sklearn problema → solución → discusión; la fuente de las recetas de preprocesamiento, métricas, selección de modelos y ensambles citadas en estas notas.*
- Huyen, C. (2022). *Designing machine learning systems: An iterative process for production-ready applications*. O'Reilly Media. — *El puente entre este curso y el puesto de ML engineer: datos de entrenamiento, feature engineering y leakage, evaluación con baselines, despliegue, drift y monitoreo.*
- McKinney, W. (2017). *Python for data analysis: Data wrangling with Pandas, NumPy, and IPython* (2.ª ed.). O'Reilly Media. — *El manual canónico de NumPy y pandas, escrito por el creador de pandas; respaldo de la Parte A (secciones 1-3) de estas notas.*

### Libros y textos clásicos

- Hastie, T., Tibshirani, R., & Friedman, J. (2001). *The elements of statistical learning: Data mining, inference, and prediction*. Springer.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An introduction to statistical learning: With applications in R*. Springer.
- Leskovec, J., Rajaraman, A., & Ullman, J. D. (2014). *Mining of massive datasets* (2.ª ed.). Cambridge University Press. http://www.mmds.org (capítulo de k-medias)
- Mitchell, T. M. (1997). *Machine learning*. McGraw-Hill. — *Añadido en esta edición (no figura en las diapositivas): de aquí sale la definición formal de aprendizaje (experiencia E, tarea T, medida P) con la que abre la sección 4.*

### Artículos fundacionales

- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. En *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). ACM.
- Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences, 55*(1), 119-139. (AdaBoost)
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232. (Gradient Boosting)
- Goh, G. (2017). Why momentum really works. *Distill*. https://distill.pub/2017/momentum/
- Kingma, D. P., & Ba, J. (2014). *Adam: A method for stochastic optimization* (arXiv:1412.6980). arXiv.

### Cursos y materiales docentes

- Manning, C. (s. f.). *Lecture 7: Machine translation, seq2seq and attention* [apuntes de curso]. Stanford University.
- Moreno Barbosa, A. (s. f.). *Aprendizaje de máquina* [curso]. — *La fuente primaria de estas notas: las clases 1-12 cuyo mapa abre el documento.*
- Ng, A. (s. f.). *CS229: Machine learning lecture notes* [apuntes de curso]. Stanford University. — *También su curso Deep Learning, del que el documento toma la notación de capas W[l], b[l], A[l].*
- Raschka, S. (s. f.). *STAT 479: Machine learning* y *STAT 453: Introduction to deep learning* [apuntes de curso]. University of Wisconsin-Madison. — *La columna vertebral de varias clases del curso.*
- Srikumar, V. (s. f.). *The perceptron algorithm* [apuntes de curso]. University of Utah.
- Tsaparas, P. (s. f.). *Data mining* [material docente: clustering jerárquico y DBSCAN].

Dos observaciones prácticas sobre el formato APA que conviene interiorizar: (1) los apellidos van primero y solo se usan iniciales de los nombres; las obras se ordenan alfabéticamente por primer autor; los títulos de libros y revistas van en cursiva, y en los artículos el volumen también. (2) Para materiales de curso sin fecha de publicación, APA admite "(s. f.)" — *sin fecha* — y una descripción entre corchetes del tipo de material; es exactamente el caso de la mayoría de apuntes universitarios que cita el curso.

:::tip[NIVEL EXPERTO]
¿Cómo se complementan las tres fuentes de O'Reilly? Forman un camino con muy poco solape: **McKinney** cubre el "antes del modelo" (cargar, limpiar, transformar y agregar datos con pandas y NumPy: justo las secciones 1-3 de estas notas); **Albon** cubre el "durante" (recetas de sklearn para cada paso del pipeline supervisado y no supervisado, secciones 4-17); y **Huyen** cubre el "después" (qué pasa cuando el modelo sale del notebook: datos reales que cambian, métricas que hay que vigilar, sistemas que hay que mantener — la sección 19.4 y el horizonte profesional del título del curso). Si solo puedes leer un capítulo de cada uno tras este curso: McKinney cap. 7 (limpieza y datos faltantes), Albon cap. 12 (selección de modelos) y Huyen cap. 5 (feature engineering y data leakage).
:::

## Aplicaciones reales

- **Entrevistas técnicas bilingües.** El formato más común en Latinoamérica y España: la conversación fluye en español pero los términos técnicos se esperan en inglés ("¿cómo evitarías *data leakage* en ese *pipeline*?"). Este glosario es, literalmente, la tabla de equivalencias de ese examen oral.
- **Leer documentación y código ajeno.** Los nombres de parámetros de sklearn (`C`, `gamma`, `alpha`, `n_estimators`, `oob_score`) son abreviaturas del vocabulario inglés de este glosario; sin el mapa, la documentación parece arbitraria; con él, cada parámetro cuenta su historia.
- **Comunicación con stakeholders.** El movimiento inverso también es trabajo del ML engineer: traducir "el modelo tiene recall de 0.85 con drift moderado" a "detectamos 85 de cada 100 fraudes, pero el patrón de fraude está cambiando y hay que reentrenar". Huyen dedica su último capítulo al lado humano de los sistemas de ML, y la traducción entre métricas técnicas y métricas de negocio es el primer paso (Huyen, cap. 11).
- **Escribir informes y tesis.** La bibliografía en APA de 21.2 sirve de plantilla directa: cualquier trabajo del máster que cite AdaBoost, Adam o los textos de Stanford puede copiar el formato de estas entradas.
- **Estudiar de varias fuentes a la vez.** La sección de notación es un decodificador entre libros: si lees a Raschka, Ng y estas notas en paralelo, la tabla de 21.1 evita que la misma idea parezca tres ideas distintas por culpa de las letras.

## Errores comunes y malinterpretaciones

- **"Precisión" como falso amigo.** En español coloquial, "precisión" significa "qué tan bien acierta" (accuracy); en ML, *precision* es específicamente TP/(TP+FP). Decir "el modelo tiene 95 % de precisión" es ambiguo y, con clases desbalanceadas, peligroso: especifica siempre la métrica en inglés.
- **"Sesgo" con tres significados.** (1) El sesgo del compromiso sesgo-varianza (error por rigidez del modelo, sección 4.1); (2) el término independiente θ₀ o b (el *bias* de una neurona); (3) el sesgo social o muestral de los datos (*bias* en el sentido de *fairness*). Los tres se dicen *bias* en inglés; el contexto es lo único que los separa.
- **"Regresión logística" clasifica.** El nombre histórico confunde: la regresión logística es un clasificador (predice probabilidades de clase), no una regresión en el sentido de la sección 8. Viene de que ajusta una regresión lineal sobre los *log-odds*.
- **"Inferencia" con dos vidas.** En estadística, inferencia es sacar conclusiones sobre una población (intervalos, contrastes). En ingeniería de ML, *inference* es simplemente ejecutar el modelo entrenado sobre datos nuevos para predecir — el contexto de producción de Huyen usa siempre el segundo sentido (Huyen, cap. 7).
- **"Sample" no siempre es "muestra".** En estadística, una muestra es un conjunto de observaciones; en sklearn, un *sample* es **una sola** instancia (una fila de X: `n_samples`). Confundirlos hace ilegibles los mensajes de error de sklearn.
- **Memorizar el glosario sin las direcciones de las perillas.** El glosario da los nombres; los sentidos de giro (p. ej. C = 1/α) viven en los docstrings y en §7.
- **Citar mal por copiar el estilo de las diapositivas.** Las diapositivas citan de manera informal ("Friedman 2001"); un informe serio exige la referencia completa y verificable. La versión APA de 21.2 existe exactamente para eso: no inventes páginas ni años — si no tienes el dato, búscalo o usa (s. f.).

## Conexiones con otros temas

- **Con todo el documento, por construcción.** La columna "Dónde vive" convierte el glosario en un índice analítico invertido: cualquier término que aparezca en un examen tiene aquí su puntero a la sección con el código que lo demuestra.
- **Con la sección 5 (diseño experimental).** Las entradas de leakage, validación cruzada, hiperparámetros y pipeline forman el núcleo conceptual del diseño experimental; Huyen las eleva de "buenas prácticas de notebook" a requisitos de sistemas en producción (Huyen, caps. 5 y 6).
- **Con la sección 19 (cheat sheet).** La tabla maestra de la sección 19 y este glosario son las dos caras del repaso final: aquélla organiza por algoritmo, éste por término. Estudiar con ambas a la vez cubre las dos formas en que preguntan los exámenes.
- **Con la sección 19.4 (producción) y el siguiente paso profesional.** El vocabulario de la caja NIVEL EXPERTO (drift, serving, monitoring, continual learning) es el temario natural después de este curso, y Huyen (2022) es el libro puente recomendado para recorrerlo.
- **Con las secciones 1-3 (fundamentos).** Vectorización, imputación y one-hot conectan el glosario de ML con la caja de herramientas de pandas/NumPy; McKinney (caps. 4 y 7) es la referencia de profundización de esa frontera entre análisis de datos y ML.

## Ideas clave para recordar

- El vocabulario bilingüe es una herramienta de trabajo, no un adorno: se busca y se programa en inglés, se explica y se comunica en español.
- Cada término del glosario lleva ahora su definición de bolsillo y su puntero de sección: úsalo como índice de repaso de todo el documento.
- *Data leakage* es el término más caro del glosario: una forma de la etiqueta que se filtra a las features y que no existirá en inferencia; sus causas típicas son escalar antes de partir, partir al azar datos temporales e imputar con estadísticas globales (Huyen, cap. 5).
- Tres colisiones de símbolos vigiladas: σ (logística vs. desviación), γ/`gamma` (learning rate vs. kernel RBF) y k (vecinos, folds, clústers).
- La inversión C = 1/α: en Ridge/Lasso, α grande regulariza más; en logística/SVM, C grande regulariza menos.
- Toda métrica necesita un *baseline*: un F1 de 0.90 puede ser idéntico al de un modelo aleatorio si la clase positiva es el 90 % de los datos (Huyen, cap. 6).
- Los tres manuales de O'Reilly se reparten el ciclo sin solaparse: McKinney (datos), Albon (modelos), Huyen (sistemas).
- En APA: apellido e iniciales, orden alfabético, cursivas en títulos de libro y revista, "(s. f.)" cuando no hay fecha — y nunca inventar lo que no se puede verificar.

## Preguntas de estudio

1. **¿Qué diferencia hay entre *precision* y *recall*, y en qué caso priorizarías cada una?** — *Precision = TP/(TP+FP), el costo de las falsas alarmas; recall = TP/(TP+FN), el costo de dejar escapar positivos. Prioriza precision cuando una falsa alarma es cara (marcar spam un correo importante) y recall cuando un positivo perdido es caro (fraude, diagnóstico).*
2. **¿Por qué "precisión" es un falso amigo al hablar de modelos en español?** — *Porque coloquialmente significa "tasa de acierto" (accuracy), pero en ML 'precision' es una métrica específica de la matriz de confusión; con clases desbalanceadas ambas pueden diferir muchísimo.*
3. **Define *data leakage* y da dos causas comunes.** — *Es la filtración a las features (o al preprocesamiento) de información derivada de la etiqueta o no disponible en inferencia. Causas típicas: calcular estadísticas de escalado o imputación con todos los datos antes de partir, y partir aleatoriamente datos correlacionados en el tiempo en lugar de partir por fecha (Huyen, cap. 5).*
4. **En sklearn, ¿qué relación hay entre la C de `LogisticRegression` y la α del curso, y qué implica al hacer grid search?** — *C = 1/α: C grande significa poca regularización y C pequeña mucha. En el grid search, los valores pequeños de C son los que combaten el overfitting, al revés que con α en Ridge/Lasso.*
5. **¿Qué dos objetos distintos nombra σ en estas notas?** — *La función logística σ(z) = 1/(1+e⁻ᶻ) en regresión logística y redes, y la desviación estándar de una distribución en estadística, Naive Bayes gaussiano y GMM.*
6. **Resume bagging y boosting en una frase cada uno.** — *Bagging: modelos entrenados en paralelo sobre muestras bootstrap cuyas predicciones se promedian para reducir varianza. Boosting: modelos entrenados en secuencia donde cada uno corrige los errores del anterior, reduciendo sesgo.*
7. **¿Qué son las instancias *out-of-bag* y por qué dan "validación gratis" en un random forest?** — *Las ~37 % de instancias que cada muestra bootstrap deja fuera; como cada árbol no las vio, evaluarlo sobre ellas estima el error de generalización sin reservar una partición aparte (Albon, cap. 14).*
8. **¿Por qué un F1 de 0.90 puede no significar nada, según Huyen?** — *Porque sin un baseline no hay escala: si la clase positiva es el 90 % de los datos, un modelo que predice al azar siguiendo esa proporción ronda también F1 ≈ 0.90; toda métrica debe compararse contra baselines aleatorio, de regla cero o humano (Huyen, cap. 6).*
9. **Escribe la referencia APA del paper de Adam y la del libro de Mitchell.** — *Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization (arXiv:1412.6980). arXiv. — Mitchell, T. M. (1997). Machine learning. McGraw-Hill.*
10. **Nombra tres términos del vocabulario de producción que el curso solo asoma en 19.4 y di qué significan.** — *Por ejemplo: data distribution shift (los datos de producción se alejan de los de entrenamiento), online prediction (servir predicciones bajo demanda en tiempo real frente a por lotes) y continual learning (reentrenar el modelo de forma periódica o disparada por drift) (Huyen, caps. 7-9).*
