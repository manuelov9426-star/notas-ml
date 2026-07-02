---
title: "Econometría × ML: double machine learning"
kicker: "Frontera del conocimiento"
chapterMeta: "21 fuentes verificadas"
---

La escena es conocida: el modelo predice ventas con un error envidiable, alguien pregunta "¿y cuánto de eso lo causó el descuento?", y el data scientist señala el feature importance como si eso fuera una respuesta. No lo es. El machine learning moderno —lasso, random forests, boosting, redes— es una máquina de predecir, pero los parámetros que pagan las nóminas en pricing y marketing no son predicciones: son efectos causales. Una elasticidad-precio. Un lift incremental. Un coeficiente estructural [1][2].

Y aquí lo incómodo: si metes ML "tal cual" en un procedimiento causal —un random forest para ajustar por confounders, y a leer el efecto del tratamiento—, el resultado sale contaminado por dos sesgos que ningún dashboard enseña. El **sesgo de regularización**: todo método de ML acepta sesgo a cambio de varianza, y ese sesgo no desaparece a la velocidad necesaria, así que se transmite al parámetro causal. Y el **sesgo por sobreajuste**: los errores del ML quedan correlacionados con los términos estructurales del modelo [1][2][4]. Consecuencia: estimador puntual sesgado e intervalos de confianza inválidos, con una predicción excelente como coartada.

La solución que define el área tiene nombre: **double/debiased machine learning (DML)**, de Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey y Robins (2018, *The Econometrics Journal*) [1]. La parte estadística está resuelta y el software es maduro; eso ya no es frontera, es fontanería. Lo abierto es lo que la estadística no puede arreglar sola: saber que el modelo causal de fondo es correcto, y elegir entre estimadores cuando el contrafactual, por definición, nunca se observa. Fecha de corte de la búsqueda detrás de este capítulo: **2026-06-12**; los detalles de verificación de fuentes, en la nota al final del capítulo.

## Dónde está la frontera

### El resultado que ya nadie discute

La receta de DML tiene dos ingredientes; cada uno mata a uno de los dos sesgos [1][2][3]:

1. **Scores Neyman-ortogonales.** Un score es Neyman-ortogonal si su derivada respecto a los parámetros nuisance, evaluada en los valores verdaderos, es cero (Definition 2.1 en [1]). Traducción: el estimador queda **insensible a primer orden** a los errores del ML, que puede equivocarse "un poco" estimando E[Y|X] y E[D|X] sin propagar ese error linealmente a tu elasticidad [1][2][4]. La forma práctica más conocida es el *partialling-out*: residualizar Y y D contra las covariables con ML y regresar residuo contra residuo; la documentación de DoubleML deriva por qué el enfoque ingenuo converge más lento que 1/√n y recoge dos variantes de score para el modelo parcialmente lineal ("IV-type" y "partialling out") [4].
2. **Cross-fitting.** Las nuisances se estiman en una submuestra y el parámetro en la otra, intercambiando roles y promediando: desaparece la correlación entre los errores de estimación del ML y los términos estructurales —el sesgo de sobreajuste— sin perder eficiencia [1][2][4].

Con ambos, el estimador converge a tasa √N y es asintóticamente normal: intervalos de confianza válidos con el learner que prefieras —lasso, ridge, random forests, boosted trees, redes profundas [1]. El requisito formal —nuisances que converjan "suficientemente rápido", a tasas no paramétricas alcanzables por ML— queda aquí en cualitativo: la condición exacta de tasas está en [1] pero no quedó verificada en el texto recuperado. El antecedente directo es el *post-double-selection* de Belloni, Chernozhukov y Hansen (2014): lasso dos veces, una para el outcome y otra para el tratamiento, porque la selección "simple" rompe la inferencia uniforme incluso en casos sencillos [10].

:::note[Establecido]
DML —ortogonalización más cross-fitting, √N-normalidad, agnóstico al learner— es resultado publicado, replicado y base de software revisado por pares: DoubleML en R y Python (modelos PLR, IRM e IV, learners mlr3) [4][5], EconML de Microsoft Research / PyWhy [6] y `grf` en R [8]. En debate: el comportamiento en muestra finita y la sensibilidad a hiperparámetros del learner [4].
:::

### Del efecto promedio al "a quién"

La segunda capa es la heterogeneidad (CATE): no "cuánto mueve el descuento en promedio" sino "a quién le cambia la decisión". La heterogeneidad tiene capítulo propio: los causal forests, el R-learner y el zoológico de meta-learners, con sus garantías y su evaluación, se desarrollan en el capítulo de segmentación causal (ver Frontera 05); las implementaciones de referencia son `grf` y EconML [6][7][8][9].

### Lo que de verdad sigue abierto

**Validación sin ground truth.** El efecto causal individual nunca se observa, así que no existe "test set" causal (ver Frontera 05); los benchmarks semi-sintéticos están sesgados y ninguna métrica surrogate de selección domina [11][12][13]. El tratamiento completo —Qini/RATE, la crítica de los benchmarks, tuning más ensembling causal— está en la sección de evaluación (ver Frontera 05).

**Supuestos no testeables.** La inferencia de DML descansa en identificación (no confusión condicional a los controles), que no se verifica con datos: solo se somete a análisis de sensibilidad. La línea más desarrollada es la teoría general de sesgo por variable omitida para causal ML de Chernozhukov, Cinelli, Newey, Sharma y Syrgkanis ("Long Story Short"): cotas sobre el sesgo a partir de juicios simples sobre la capacidad explicativa máxima del confounder omitido, con inferencia para esas cotas integrable con DML [14] (preprint). La motivación empírica es demoledora: Gordon et al. compararon métodos observacionales contra una batería de RCTs de Facebook y los observacionales frecuentemente no reproducen el efecto experimental, ni condicionando en demografía y comportamiento extensos [16] (las cifras y la secuela, en Frontera 01).

**Bad controls.** Hünermund, Louw y Caspi muestran con simulaciones que DML es "muy sensible a la inclusión de unos pocos bad controls" (colliders, mediadores): la dirección y magnitud del sesgo depende del modelo causal estructural verdadero, lo que cuestiona la selección puramente automatizada de confounders sin un DAG detrás [15]. DML asume que el conjunto de controles es válido; no descubre la estructura causal por ti.

:::caution[En debate]
Que la identificación es intesteable y que los bad controls sesgan a DML: establecido [14][15][16]. Qué marco de sensibilidad adoptar como estándar, y cuánta selección de controles puede automatizarse: en debate. Hacer la sensibilidad rutinaria para practicantes: abierto [14][15].
:::

**Extensiones recientes y canon.** Hay DML *anytime-valid* —inferencia válida bajo monitoreo continuo y paradas opcionales, para experimentación secuencial— en preprint de Dalal, Blöbaum, Kasiviswanathan y Ramdas [21]. El puente formal entre "estimar el efecto" y "decidir a quién tratar" —el *policy learning* de Athey y Wager [19]— se desarrolla en el capítulo de segmentación causal (ver Frontera 05). Y el canon pedagógico ya existe: el libro de acceso abierto de Chernozhukov, Hansen, Kallus, Spindler y Syrgkanis, que integra SEMs clásicos, DAGs y DML [20], y el survey de Athey e Imbens sobre qué ML debe conocer un economista [18].

## Por qué te importa si trabajas en esto

**El caso de uso arquetípico es tu día a día.** El parámetro objetivo de DML incluye explícitamente elasticidades y efectos de tratamiento [2], y el modelo parcialmente lineal (Y = θD + g(X) + ε) es la versión honesta de "efecto del precio controlando por todo lo demás" cuando "todo lo demás" es alto-dimensional y de forma funcional desconocida [1][4]. La regresión clásica obliga a elegir controles e interacciones a mano; DML delega esa parte al ML sin pagar el costo en sesgo e inferencia.

El criterio práctico, destilado de la literatura citada:

| Úsalo cuando | No te salva cuando |
|---|---|
| Hay muchos controles candidatos frente al tamaño muestral [10] | Falta el confounder en los datos: DML estima con precisión el número equivocado [14][16] |
| Sospechas no-linealidades/interacciones en cómo los confounders afectan outcome y tratamiento [1][4] | Tiras "todas las columnas" como controles y cuelas colliders o mediadores [15] |
| El tratamiento fue *targeted*: precios o promos asignados por reglas que dependen de X [17] | Hay pocos controles bien elegidos y relaciones casi lineales: la regresión simple sigue siendo razonable |
| Necesitas efectos heterogéneos para targeting/uplift [6][7][9] | Puedes correr un experimento: domina a ambos [16] |

**La jerarquía sigue intacta: RCT > observacional bien identificado > observacional ingenuo.** DML mejora la *mecánica* del ajuste observacional, no esa jerarquía (la evidencia de Facebook, en Frontera 01); y todo número observacional de incrementalidad debería viajar con su análisis de sensibilidad tipo [14] adjunto.

**Ya hay precedente publicado en marketing real.** Ellickson, Kar y Reeder (2023, *Marketing Science*) usan DML para estimar efectos causales de componentes de promociones por email dirigidas —líneas de asunto, descuentos, encuadres— sobre apertura y compra: los descuentos enmarcados como evento de liquidación superan a los atados a productos específicos, y lo que funciona arriba del funnel no siempre convierte [17]. Es la plantilla para "medir componentes de campañas cuando el targeting fue endógeno".

**El stack de uplift es CATE.** Causal forests, R-learner y EconML te llevan del efecto promedio a "a quién le cambia la decisión el descuento" [6][7][8][9], con dos letras pequeñas: la selección del estimador no tiene solución limpia y pasar de CATE a regla de acción es un problema propio (ver Frontera 05).

## Preguntas dignas de tesis

**T1. Validar las métricas surrogate de selección de modelos CATE usando experimentos de marketing como ground truth.**
*Qué se sabe:* ninguna métrica surrogate para elegir estimadores CATE domina, y los benchmarks semi-sintéticos están sesgados [11][12][13]. *Aporte:* replicar el diseño de Gordon et al. [16] para CATE en lugar de ATE — usar un portafolio de RCTs de promociones/pricing (holdouts reales de una empresa) como ground truth experimental y evaluar qué métricas surrogate y qué esquemas de ensembling [13] seleccionan los modelos que mejor generalizan en datos de marketing: alta cardinalidad de features de comportamiento, efectos pequeños, outcomes con colas. Hasta donde llegó esta búsqueda, nadie ha publicado ese ejercicio sistemático en el dominio.

**T2. Traducir las cotas de sesgo por variable omitida al lenguaje de decisión de pricing.**
*Qué se sabe:* existe teoría general de OVB para causal ML con cotas calculables a partir de juicios sobre la fuerza máxima del confounder omitido [14], y evidencia de que el confounding residual es la falla dominante en medición publicitaria [16]. *Aporte:* un marco (y software) que convierta las cotas en cantidades de negocio —"¿qué tan fuerte tendría que ser el confounder omitido para que la elasticidad cruce el umbral que revierte la decisión de precio?"—, análogo a robustness values pero parametrizado en márgenes y volúmenes, validado con datos transaccionales donde exista un experimento de precios como contraste.

**T3. Protocolos híbridos DAG + selección automática de controles para medición de promociones.**
*Qué se sabe:* DML es sensible a bad controls y la selección puramente automática de confounders es arriesgada [15]; los libros de la frontera ya integran DAGs con DML [20]. *Aporte:* un protocolo evaluable (simulaciones más un caso real al estilo de [17]) que combine restricciones estructurales mínimas declaradas por el analista —qué variables son post-tratamiento, cuáles son proxies del targeting— con selección automática dentro del conjunto admisible, midiendo cuánto sesgo evita frente a "usar todas las columnas" en pipelines típicos de CRM y promociones.

## Fuentes

1. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., Robins, J. (2018). *Double/debiased machine learning for treatment and structural parameters*. The Econometrics Journal, 21(1), C1–C68. DOI 10.1111/ectj.12097. https://academic.oup.com/ectj/article/21/1/C1/5056401
2. Chernozhukov et al. (2016–2024). *Double/Debiased Machine Learning for Treatment and Causal Parameters* (versión arXiv del anterior; v1 jul-2016, v7 nov-2024, con título ligeramente distinto). https://arxiv.org/abs/1608.00060
3. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. (2017). *Double/Debiased/Neyman Machine Learning of Treatment Effects*. American Economic Review, 107(5), 261–265. https://www.aeaweb.org/articles?id=10.1257%2Faer.p20171038
4. DoubleML (s.f.). *The basics of double/debiased machine learning*. Documentación oficial de DoubleML. https://docs.doubleml.org/stable/guide/basics.html
5. Bach, P., Kurz, M. S., Chernozhukov, V., Spindler, M., Klaassen, S. (2024). *DoubleML: An Object-Oriented Implementation of Double Machine Learning in R*. Journal of Statistical Software, 108(3). https://www.jstatsoft.org/article/view/v108i03
6. EconML / PyWhy (s.f.). *EconML: A Python Package for ML-Based Heterogeneous Treatment Effects Estimation*. Documentación oficial (Microsoft Research / PyWhy). https://www.pywhy.org/EconML/
7. Wager, S., Athey, S. (2018). *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests*. JASA 113(523), 1228–1242 (vol./páginas según el registro del journal; abstract verificado en arXiv). https://arxiv.org/abs/1510.04342
8. Athey, S., Tibshirani, J., Wager, S. (2019). *Generalized Random Forests*. Annals of Statistics 47(2) (verificado vía arXiv). https://arxiv.org/abs/1610.01271
9. Nie, X., Wager, S. (2021). *Quasi-Oracle Estimation of Heterogeneous Treatment Effects*. Biometrika 108(2) (verificado vía arXiv). https://arxiv.org/abs/1712.04912
10. Belloni, A., Chernozhukov, V., Hansen, C. (2014). *Inference on Treatment Effects after Selection among High-Dimensional Controls*. The Review of Economic Studies, 81(2), 608–650. arXiv: https://arxiv.org/abs/1201.0224 ; datos bibliográficos confirmados en https://ideas.repec.org/a/oup/restud/v81y2014i2p608-650.html
11. Curth, A., van der Schaar, M. (2021). *Doing Great at Estimating CATE? On the Neglected Assumptions in Benchmark Comparisons of Treatment Effect Estimators*. arXiv (la búsqueda lo asocia a ICML 2021; venue no confirmado en la página verificada). https://arxiv.org/abs/2107.13346
12. Curth, A., Svensson, D., Weatherall, J., van der Schaar, M. (2021). *Really Doing Great at Estimating CATE? A Critical Look at ML Benchmarking Practices in Treatment Effect Estimation*. NeurIPS 2021 Datasets and Benchmarks Track. https://openreview.net/pdf?id=FQLzQqGEAH
13. Mahajan, D., Mitliagkas, I., Neal, B., Syrgkanis, V. (2024). *Empirical Analysis of Model Selection for Heterogeneous Causal Effect Estimation*. ICLR 2024 (spotlight). https://arxiv.org/abs/2211.01939
14. Chernozhukov, V., Cinelli, C., Newey, W., Sharma, A., Syrgkanis, V. (2021–2024, preprint; extensión de un workshop de NeurIPS 2021; sin constancia de publicación en revista en la página verificada). *Long Story Short: Omitted Variable Bias in Causal Machine Learning*. https://arxiv.org/abs/2112.13398
15. Hünermund, P., Louw, B., Caspi, I. (2023). *Double Machine Learning and Automated Confounder Selection — A Cautionary Tale*. Journal of Causal Inference (DOI 10.1515/jci-2022-0078, según metadatos de arXiv). https://arxiv.org/abs/2108.11294
16. Gordon, B. R., Zettelmeyer, F., Bhargava, N., Chapsky, D. (2019). *A Comparison of Approaches to Advertising Measurement: Evidence from Big Field Experiments at Facebook*. Marketing Science, 38(2), 193–225. https://www.kellogg.northwestern.edu/faculty/research/detail/2019/a-comparison-of-approaches-to-advertising-measurement-evidence-from/
17. Ellickson, P. B., Kar, W., Reeder, J. C. III (2023). *Estimating Marketing Component Effects: Double Machine Learning from Targeted Digital Promotions*. Marketing Science, 42(4), 704–728. https://ideas.repec.org/a/inm/ormksc/v42y2023i4p704-728.html
18. Athey, S., Imbens, G. W. (2019). *Machine Learning Methods That Economists Should Know About*. Annual Review of Economics, 11, 685–725. Datos bibliográficos verificados en https://ideas.repec.org/a/anr/reveco/v11y2019p685-725.html ; contenido verificado en https://arxiv.org/abs/1903.10075
19. Athey, S., Wager, S. (2021). *Policy Learning with Observational Data*. Econometrica 89(1) (verificado vía arXiv). https://arxiv.org/abs/1702.02896
20. Chernozhukov, V., Hansen, C., Kallus, N., Spindler, M., Syrgkanis, V. (2024). *Applied Causal Inference Powered by ML and AI*. Libro de acceso abierto (versión arXiv verificada; sitio del libro: https://causalml-book.org/). https://arxiv.org/abs/2403.02467
21. Dalal, A., Blöbaum, P., Kasiviswanathan, S., Ramdas, A. (2024, preprint; sin publicación en revista constatada). *Anytime-Valid Inference for Double/Debiased Machine Learning of Causal Parameters*. https://arxiv.org/abs/2408.09598

:::note[Nota de verificación]
Todas las fuentes se abrieron y leyeron en la fecha de corte. INFORMS y SSRN no fueron accesibles a la verificación automatizada; esas fuentes se verificaron vía arXiv, fichas bibliográficas oficiales o working papers.
:::
