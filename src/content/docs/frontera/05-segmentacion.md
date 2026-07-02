---
title: "Segmentación causal y efectos heterogéneos"
kicker: "Frontera del conocimiento"
chapterMeta: "23 fuentes verificadas"
---

El clustering de este manual —k-medias y compañía— responde a una pregunta que casi nadie hizo: ¿quiénes se parecen? El negocio preguntó otra: ¿a quiénes les cambia el comportamiento si intervengo? Si mando el cupón, si subo el precio, si llamo para retener. La segmentación causal reemplaza el objetivo entero: en lugar de agrupar por X, ordena o agrupa por el **efecto condicional del tratamiento** (CATE), τ(x) = E[Y(1) − Y(0) | X = x] — cuánto cambia el resultado esperado de un cliente con características x si recibe el tratamiento frente a si no.

La trampa es estructural: **τ(x) no se observa para ningún individuo** — cada cliente recibe el tratamiento o no; nunca vemos los dos mundos. Eso rompe el aprendizaje supervisado por dos sitios: sin ground truth, la validación cruzada clásica no aplica y la selección de modelos CATE sigue abierta [15][1]; y la señal de heterogeneidad es un orden de magnitud más débil que la varianza del resultado — puntos porcentuales sobre tasas base ruidosas — así que los modelos de uplift son fáciles de "validar" espuriamente [10]. El tercer jinete, el *winner's curse* de reportar el subgrupo estrella con los mismos datos que lo seleccionaron, tiene sección propia más abajo [19].

El estado de cosas, en una frase: estimar τ(x) de forma flexible ya es tecnología madura y empaquetada; **saber cuándo creerse el mapa, cómo elegir estimador y cómo reportar subgrupos seleccionados sin engañarse, sigue siendo frontera**.

:::note[Antes de seguir]
Fecha de corte: **12 de junio de 2026**; los detalles de verificación de fuentes, en la nota al final del capítulo.
:::

## Dónde está la frontera

### Árboles honestos y bosques causales

Athey e Imbens (2016) adaptaron los árboles para particionar **por efecto del tratamiento, no por nivel del resultado**: validación cruzada adaptada a que el efecto no se observa, y estimación **"honesta"** — media muestra construye la partición, la otra estima el efecto por hoja — que da intervalos válidos por subgrupo sin que el testeo múltiple invalide nada [1]. Wager y Athey (2018) extendieron a **causal forests**: bajo unconfoundedness y árboles honestos, consistencia para τ(x), normalidad asintótica e intervalos prácticos — la primera inferencia válida para random forests de uso general [2]. Los **Generalized Random Forests** (2019) generalizan el mecanismo: el bosque actúa como kernel adaptativo para ecuaciones de momentos locales, y el mismo armazón cubre cuantiles y CATE con instrumentos [3]. Todo vive en el paquete R `grf` (v2 a fecha de corte), con RATE, curvas Qini coste-beneficio, `best_linear_projection` y policy learning incluidos [4].

:::note[Establecido]
Honest splitting e inferencia válida por subgrupo [1][2]; GRF con garantías asintóticas [3]. **En debate**: la cobertura de esos intervalos en muestras finitas y alta dimensión — las garantías son asintóticas y locales.
:::

### Meta-learners: descomponer el problema en regresiones

La segunda vía no inventa algoritmos: da **recetas para combinar regresores arbitrarios**. Künzel, Sekhon, Bickel y Yu (2019) formalizaron el **S-learner** (un modelo, tratamiento como feature), el **T-learner** (dos modelos separados) y el **X-learner**, que imputa efectos cruzando los modelos de cada grupo y pondera por propensity — eficiente justo con grupos desbalanceados, el holdout de control raquítico típico de marketing [5]. Nie y Wager (2021) aportaron el **R-learner**: la descomposición de Robinson más una pérdida que aísla la componente causal, con propiedad **quasi-oracle** — el error final es del orden del que tendrías conociendo las funciones de molestia de antemano [6]. Kennedy (2023) cerró con el **DR-learner**: pseudo-outcomes doblemente robustos, cota de error libre de modelo y las condiciones más débiles conocidas para eficiencia tipo oracle [7].

:::caution[En debate]
Las garantías de X-, R- y DR-learner: establecidas [5][6][7]. **Cuál usar en qué régimen de datos**, no — depende del proceso generador, y los benchmarks de comparación tienen sus propios sesgos [14][15].
:::

### Inferencia sobre heterogeneidad sin estimar bien el CATE

Chernozhukov, Demirer, Duflo y Fernández-Val ofrecen la salida pragmática cuando, en alta dimensión, el CATE no es estimable de forma consistente: inferencia válida sobre **rasgos resumidos** de la heterogeneidad, con el ML solo como proxy. El **BLP** testea si hay heterogeneidad detectable; los **GATES** son la "segmentación por quintiles de uplift" con intervalos válidos; el **CLAN** describe a los más y menos impactados. La validez no exige acertar el CATE, y la incertidumbre del splitting se agrega sobre muchas particiones con medianas de p-values [8]. Publicado en Econometrica (2025); contenido verificado en la versión de arXiv [8]. Imai y Li (2025) aceptan el esquema de splitting repetido (SSRI) pero su coste computacional es prohibitivo con modelos grandes; proponen randomization inference con cross-fitting [9]. *Veredicto: BLP/GATES/CLAN, establecido [8]; SSRI vs. randomization inference, en debate activo [9].*

### Evaluación y selección de modelos: el talón de Aquiles

Sin τ(x) observable, evaluar exige métricas indirectas. La tradición de marketing usa la **curva y el coeficiente Qini** — el Gini generalizado al uplift, de Radcliffe, documentado por Radcliffe y Surry (2011), que ya avisaban: señal débil, modelos clásicos de respuesta que pueden ser peor que inútiles para targeting incremental, y validación que exige holdouts con tratados y controles [10]. La formalización moderna es el **RATE** de Yadlowsky et al.: una familia de métricas que subsume Qini y AUTOC, agnóstica a cómo se construyó la regla de priorización, con teorema central del límite para inferencia en diseños aleatorizados y observacionales [13]. Las malas noticias: Curth et al. (NeurIPS 2021) mostraron que los benchmarks semi-sintéticos dominantes (IHDP en particular) **no reflejan datos reales y favorecen sistemáticamente a unas familias de algoritmos** [14]; y Mahajan et al. (ICLR 2024, spotlight), con el barrido más grande de métricas surrogate — 34 métricas, 78 datasets, 415 estimadores, según el paper —, concluyen que **ninguna domina**: lo que mejor rinde es tuning cuidadoso más ensembling causal [15].

:::tip[Problema abierto]
La receta para **seleccionar el estimador CATE de tu dataset** no existe: lo defendible hoy es tuning cuidadoso más ensembling causal [15].
:::

### Uplift modeling: la misma idea, nacida en marketing

El uplift modeling es la tradición industrial de segmentar por efecto incremental, anterior en nomenclatura a la ola económico-estadística. Radcliffe y Surry documentan los **significance-based uplift trees**, núcleo del primer software comercial de uplift, con su flujo completo de validación post-campaña [10]. Gutierrez y Gérardy (2017) unificaron esa literatura con el marco de Rubin y fijaron la taxonomía estándar — **two-model approach** (el T-learner con otro nombre), **class transformation** y **modelado directo** —, probando la equivalencia entre minimizar el MSE contra el efecto causal y optimizar una variable objetivo modificada [11]. El benchmark público de referencia es el **Criteo Uplift Prediction Dataset**: 13,9 millones de filas (versión sin sesgo), 12 features, 85% tratados, tasas base minúsculas (visita 4,7%, conversión 0,29%) — útil porque exhibe la escasez de señal del mundo real [12]. Nota de honestidad: la taxonomía de cuatro cuadrantes ("persuadables, sure things, lost causes, do-not-disturbs") circula por toda la literatura aplicada, pero **no hay fuente primaria verificable de su origen** entre las fuentes de este capítulo; el fenómeno que la justifica — clientes con efecto negativo, p. ej. en retención — sí está documentado [10][11].

### Del CATE a la política: ¿a quién trato?

La frontera más relevante para negocio cambia la pregunta de "¿cuál es τ(x)?" a "¿a quién trato?". Athey y Wager (2021) fundaron el **policy learning** moderno: reglas de asignación en clases restringidas (árboles poco profundos, auditables) con scores doblemente robustos y garantías de regret; admite restricciones de presupuesto y equidad, y funciona con datos observacionales bajo identificación estándar [16]. Hitsch, Misra y Zhang (2024) montaron el banco de pruebas más citable: con un experimento aleatorizado de catálogos evalúan **muchas políticas con un solo dataset** vía off-policy evaluation, y separan **métodos indirectos** (predecir niveles y restar — el propensity-to-buy de toda la vida) de **directos** (predecir el efecto del targeting). Hallazgo: los directos generan beneficios sustancialmente mayores, y toda política optimizada supera a "tratar a todos" y a "no tratar a nadie" [17]. Más incómodo: Shchetkina (con Berman, según el registro bibliográfico) pregunta **cuándo la heterogeneidad es siquiera accionable** — que τ(x) varíe no implica que personalizar gane al mejor tratamiento uniforme; con dos experimentos masivos de vacunación hallan ganancias de personalización del 18% en uno y de solo 4% en otro [18]. *Advertencia: la última versión arXiv figura como retirada por un tema de licencia; trátese como working paper.*

:::caution[En debate]
Policy learning con scores DR: establecido [16]. La superioridad de los métodos directos: establecida **en su contexto empírico** [17], en debate como regla general. Cuándo personalizar gana al mejor uniforme: literatura emergente [18].
:::

### El winner's curse y la estabilidad

La segmentación causal es, por construcción, **selección basada en estimaciones**. Andrews, Kitagawa y McCloskey (2024) formalizan el winner's curse y construyen la corrección: intervalos óptimos válidos **condicionales a la selección**, estimadores median-unbiased, híbridos [19]. Las defensas estructurales: estimación honesta [1][2] y GATES con splits repetidos [8], con su debate computacional [9]. Lo no resuelto: un protocolo estándar y barato, adoptado en la industria, para reportar "el uplift del decil top" con cobertura honesta. Hoy se sigue re-estimando en el mismo dataset, y la estabilidad de los segmentos entre campañas apenas se mide — la validación de Hitsch et al. entre dos campañas separadas un año es de lo poco publicado con datos reales [17].

:::tip[Problema abierto]
Winner's curse y su corrección formal: establecidos [19]. Honest estimation como mitigación: establecida [1][2]. El protocolo práctico de reporte post-selección y las métricas de estabilidad temporal: abiertos. Ahí hay tesis (abajo).
:::

### Las herramientas

| Librería | Versión | Qué trae |
|---|---|---|
| **grf** (R/C++) [4] | v2, a fecha de corte | `causal_forest` con intervalos, múltiples brazos, IV, supervivencia; RATE, Qini coste-beneficio, best linear projections, policy learning |
| **EconML** (PyWhy) [20] | v0.x | DML y variantes, DR-learners, meta-learners S/T/X, Orthogonal Random Forests; inferencia por bootstrap, debiased lasso, bosques honestos |
| **CausalML** (Uber) [21][22][23] | v0.x, a fecha de corte (jun-2026) | Uplift trees/forests, meta-learners S/T/X/R, métodos doblemente robustos, modelos neuronales |

Las versiones cambian rápido; lo establecido es la existencia, alcance y mantenimiento activo de las tres [4][20][21].

## Por qué te importa si trabajas en esto

**El modelo de propensión clásico optimiza lo que no es.** Rankear por probabilidad de compra o churn y tratar al top-N es un método *indirecto*, y en el experimento de Hitsch–Misra–Zhang los *directos* generaron beneficios sustancialmente mayores [17]. La intuición ya estaba en Radcliffe–Surry: los que más compran tratados a menudo habrían comprado igual, y a algunos clientes el contacto les sienta mal [10].

**El software ya no es la barrera.** El menú completo está empaquetado y mantenido [4][20][21]. La barrera real es el diseño — variación exógena, holdout aleatorizado o supuestos de identificación defendibles — y la evaluación.

**La evaluación es donde se hunden los proyectos.** Un AUC alto no significa nada para uplift: Qini/RATE sobre holdouts con tratados y controles, benchmarks semi-sintéticos con pinzas y ninguna receta única para elegir estimador (arriba, en la sección de evaluación) [10][13][14][15].

**El quintil estrella de tu última campaña probablemente está inflado.** Elegido por su efecto estimado, sufre winner's curse: honest splitting o GATES con splits repetidos antes de prometer un ROI por segmento [19][1][8].

**A veces la respuesta correcta es no personalizar.** Con heterogeneidad mal alineada entre tratamientos, el mejor tratamiento uniforme empata o gana; hay marcos para estimar la ganancia de personalización *antes* de industrializar el pipeline [18], y la off-policy evaluation compara decenas de políticas con un único experimento [17].

## Preguntas dignas de tesis

### T1. Selección de modelos CATE orientada a beneficio, no a error de estimación

**Qué se sabe:** ninguna métrica surrogate domina [15]; RATE/Qini evalúan reglas de priorización con inferencia válida [13]; y la métrica que importa — el beneficio de la política — es evaluable off-policy con un solo dataset aleatorizado [17]. **El hueco:** las métricas de selección se validan contra el MSE de τ(x), pero el mejor pseudo-MSE no es necesariamente la política más rentable bajo costes y presupuesto reales. **El aporte:** un protocolo que optimice directamente una estimación insesgada del beneficio de la política inducida (RATE/Qini ponderado por coste, con su CLT [13]), evaluado en benchmarks reales (Criteo [12]) contra las estrategias ganadoras de [15] — publicable tanto si coinciden como si divergen.

### T2. Reporte post-selección honesto para pipelines de uplift industriales

**Qué se sabe:** el winner's curse tiene corrección formal [19]; honest estimation da validez por diseño pero gasta media muestra [1][2]; GATES con splits repetidos es válido pero caro, con alternativa por randomization inference [8][9]. **El hueco:** nadie ha integrado las piezas en un protocolo único y barato para la pregunta del practicante — "¿cuál es el intervalo honesto para el uplift del segmento que acabo de descubrir y decidí targetear?" — ni medido cuánta cobertura pierde la práctica de re-estimar en el mismo dataset. **El aporte:** comparación sistemática de cobertura y ancho (naïve vs. honest vs. condicional-a-la-selección vs. GATES-SSRI vs. RI de Imai–Li) en simulaciones calibradas con datos reales de uplift (Criteo [12]), con recomendación operativa por régimen de tamaño muestral y tasa base.

### T3. Estabilidad temporal y transferibilidad de la segmentación causal

**Qué se sabe:** los segmentos se estiman sobre una campaña concreta y la evidencia fuera de la ventana de entrenamiento es escasa — Hitsch et al. validan entre dos campañas separadas un año y las políticas optimizadas siguen ganando [17]; la ganancia de personalización varía fuertemente entre contextos por parámetros poblacionales medibles [18]. **El hueco:** no hay métricas estándar de *estabilidad* de una segmentación causal (¿persiste el ranking de τ̂(x)? ¿la composición del decil top? ¿cae el RATE fuera de muestra temporal?) ni reglas de reentrenamiento basadas en drift del efecto — distinto del drift de covariables, que sí está instrumentado en MLOps. **El aporte:** definir y validar métricas de estabilidad del CATE entre olas de campaña (inferencia vía el CLT de RATE [13]) y caracterizar cuándo una segmentación causal caduca — accionable para cualquier equipo de CRM/pricing que reutiliza modelos de uplift entre trimestres.

## Fuentes

1. Athey, S. & Imbens, G. (2016). *Recursive Partitioning for Heterogeneous Causal Effects*. PNAS 113(27) (verificado vía arXiv). https://arxiv.org/abs/1504.01132
2. Wager, S. & Athey, S. (2018). *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests*. JASA 113(523) (verificado vía arXiv). https://arxiv.org/abs/1510.04342
3. Athey, S., Tibshirani, J. & Wager, S. (2019). *Generalized Random Forests*. Annals of Statistics 47(2) (verificado vía arXiv). https://arxiv.org/abs/1610.01271
4. Tibshirani, J., Athey, S., Sverdrup, E. & Wager, S. *grf: Generalized Random Forests* (documentación oficial). https://grf-labs.github.io/grf/
5. Künzel, S., Sekhon, J., Bickel, P. & Yu, B. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. PNAS 116(10) (verificado vía arXiv). https://arxiv.org/abs/1706.03461
6. Nie, X. & Wager, S. (2021). *Quasi-Oracle Estimation of Heterogeneous Treatment Effects*. Biometrika 108(2) (verificado vía arXiv; volumen/páginas según registros bibliográficos). https://arxiv.org/abs/1712.04912
7. Kennedy, E. H. (2023). *Towards optimal doubly robust estimation of heterogeneous causal effects*. Electronic Journal of Statistics 17(2) (verificado vía arXiv v5 2023; venue confirmado en Project Euclid según búsqueda). https://arxiv.org/abs/2004.14497
8. Chernozhukov, V., Demirer, M., Duflo, E. & Fernández-Val, I. (2017/2023). *Fisher-Schultz Lecture: Generic Machine Learning Inference on Heterogeneous Treatment Effects in Randomized Experiments, with an Application to Immunization in India*. Econometrica 93(4), pp. 1121–1164 (verificado vía arXiv). https://arxiv.org/abs/1712.04802
9. Imai, K. & Li, M. L. (2025). *Comment on "Generic machine learning inference on heterogeneous treatment effects in randomized experiments."* Econometrica 93(4), pp. 1165–1170; versión arXiv. https://arxiv.org/abs/2502.06758
10. Radcliffe, N. J. & Surry, P. D. (2011). *Real-World Uplift Modelling with Significance-Based Uplift Trees*. Portrait Technical Report TR-2011-1, Stochastic Solutions. https://stochasticsolutions.com/pdf/sig-based-up-trees.pdf
11. Gutierrez, P. & Gérardy, J.-Y. (2017). *Causal Inference and Uplift Modelling: A Review of the Literature*. PMLR vol. 67 (PAPIs 2017). https://proceedings.mlr.press/v67/gutierrez17a.html
12. Diemert, E., Betlei, A., Renaudin, C. & Amini, M.-R. (2018). *Criteo Uplift Prediction Dataset* (página oficial, Criteo AI Lab; paper en AdKDD 2018). https://ailab.criteo.com/criteo-uplift-prediction-dataset/
13. Yadlowsky, S., Fleming, S., Shah, N., Brunskill, E. & Wager, S. (2021, v2 2023). *Evaluating Treatment Prioritization Rules via Rank-Weighted Average Treatment Effects*. arXiv (no se verificó publicación final en revista). https://arxiv.org/abs/2111.07966
14. Curth, A., Svensson, D., Weatherall, J. & van der Schaar, M. (2021). *Really Doing Great at Estimating CATE? A Critical Look at ML Benchmarking Practices in Treatment Effect Estimation*. NeurIPS 2021 Datasets & Benchmarks (verificado en OpenReview). https://openreview.net/pdf?id=FQLzQqGEAH
15. Mahajan, D., Mitliagkas, I., Neal, B. & Syrgkanis, V. (2024). *Empirical Analysis of Model Selection for Heterogeneous Causal Effect Estimation*. ICLR 2024 (spotlight; verificado vía arXiv). https://arxiv.org/abs/2211.01939
16. Athey, S. & Wager, S. (2021). *Policy Learning with Observational Data*. Econometrica 89(1) (verificado vía arXiv; título original "Efficient Policy Learning"). https://arxiv.org/abs/1702.02896
17. Hitsch, G. J., Misra, S. & Zhang, W. W. (2024). *Heterogeneous treatment effects and optimal targeting policy evaluation*. Quantitative Marketing and Economics 22(2), 115–168 (verificado vía la ficha de IDEAS/RePEc). https://ideas.repec.org/a/kap/qmktec/v22y2024i2d10.1007_s11129-023-09278-5.html
18. Shchetkina, A. (con Berman, R., según el registro bibliográfico) (2024). *When Is Heterogeneity Actionable for Personalization?* arXiv working paper. **Advertencia:** la última versión figura como retirada por un tema de licencia; verificar si existe versión de revista antes de citar. https://arxiv.org/abs/2411.16552
19. Andrews, I., Kitagawa, T. & McCloskey, A. (2024). *Inference on Winners*. Quarterly Journal of Economics 139(1), 305–358 (verificado vía la página del working paper en NBER, que confirma la publicación). https://www.nber.org/papers/w25456
20. PyWhy. *EconML — documentación oficial*. https://www.pywhy.org/EconML/
21. Uber. *causalml — repositorio oficial en GitHub*. https://github.com/uber/causalml
22. Uber. *About CausalML — documentación oficial (readthedocs)*. https://causalml.readthedocs.io/en/latest/about.html
23. Chen, H., Harinen, T., Lee, J.-Y., Yung, M. & Zhao, Z. (2020). *CausalML: Python Package for Causal Machine Learning*. arXiv whitepaper. https://arxiv.org/abs/2002.11631

:::note[Nota de verificación]
Todas las fuentes se abrieron y leyeron en la fecha de corte. Cuando la editorial no era accesible a la verificación automatizada (PNAS, Wiley, Springer, NeurIPS), se verificó la versión de arXiv correspondiente o, en su defecto, una ficha bibliográfica oficial (OpenReview, IDEAS/RePEc, NBER).
:::
