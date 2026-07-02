---
title: "Forecasting: de M5 a los modelos fundacionales"
kicker: "Frontera del conocimiento"
chapterMeta: "34 fuentes verificadas"
---

Pídele a un modelo el forecast de la semana que viene y te dará un número: 120 unidades. Bonito, redondo e inútil. Ninguna decisión seria — inventario, staffing, presupuesto — se toma sobre un punto; todas dependen de *cuánto puede desviarse* la realidad de ese punto. Por eso el campo giró hacia el forecasting probabilístico: predecir la distribución completa o sus cuantiles, como consagró DeepAR en la industria [7] y como exigió M5 Uncertainty, que pidió nueve cuantiles para 42.840 series jerárquicas de ventas reales de Walmart [5]. Y ahí empieza el problema práctico: las series de retail son conteos intermitentes, sobredispersos y llenos de ceros, y las funciones de pérdida de los métodos que todo el mundo usa (LightGBM, XGBoost) no están diseñadas para eso [6].

Mientras tanto, entre 2023 y 2026, llegó la fiebre del oro: más de una docena de familias de **modelos fundacionales de series de tiempo** (TSFM) — Chronos, TimesFM, Moirai, TimeGPT, Lag-Llama, TiRex, Toto, Sundial — preentrenados sobre miles de millones de observaciones y capaces de pronosticar series que nunca vieron, en modo zero-shot [9][12][15][17]. La pregunta que divide al gremio es doble: ¿superan de verdad a baselines estadísticos bien ajustados, o el margen depende del benchmark que eligieron los propios autores? [27][28][30] Y más de fondo: ¿existe suficiente estructura aprendible y transferible entre dominios temporales como para que el paradigma fundacional tenga sentido, como lo tuvo en lenguaje? [28][30][31]

Y una trampa final cruza todo: un buen forecast no es automáticamente una buena base para decidir. Si el modelo aprendió correlaciones confundidas por tus propias decisiones — precios que bajaron anticipando demanda floja, promociones que coinciden con temporada alta — predecirá de maravilla el statu quo y fallará justo al simular una intervención: "¿qué pasa si subo el precio 5%?" [32][33][34]. Ese gap entre precisión predictiva y validez causal es donde el forecasting se vuelve caro en dinero de verdad.

:::caution[Fecha de corte: 2026-06-12]
El área de modelos fundacionales cambia mes a mes: todo lo dicho sobre versiones, leaderboards y rankings debe leerse con esa fecha en mente. Cada afirmación sustantiva lleva una fuente [n] cuya URL fue abierta y leída durante la investigación.
:::

## Dónde está la frontera

### Probabilístico y jerárquico: el problema que parece contable y no lo es

Las ventas existen a la vez a nivel SKU-tienda, categoría, región y total compañía, y los pronósticos hechos por separado en cada nivel *no suman*: el plan de la dirección y el del almacén se contradicen. La coherencia jerárquica — que las predicciones agreguen igual que los datos — es un requisito estructural, no un capricho estético [3]. El método de referencia es **MinT** (Wickramasuriya, Athanasopoulos & Hyndman, *JASA* 2019): minimiza la traza de la covarianza de los errores de los pronósticos coherentes, con forma cerrada y escalable [1]. La revisión de Athanasopoulos et al. (*IJF*, 2024) ordena el campo: coherencia **transversal** (entre niveles), **temporal** (entre frecuencias) y **cross-temporal**, más el repertorio bottom-up, top-down, MinT y variantes probabilísticas [2].

La evidencia a escala viene de M5: 42.840 series diarias de Walmart (2011–2016), 12 niveles de agregación [4]. En la pista de Accuracy, los 50 mejores equipos superaron al mejor benchmark estadístico (exponential smoothing bottom-up) por más de 14%, y el ganador — una combinación de LightGBM entrenados por tienda, tienda-categoría y tienda-departamento — por 22,4%; casi todos los punteros usaron LightGBM [4]. En Uncertainty se pidió la distribución completa vía nueve cuantiles [5]. Ziel (2021) documenta por qué eso duele: sobredispersión y demanda esporádica que las funciones objetivo de lightgbm/xgboost no atienden; propone forecasting distribucional tipo GAMLSS con binomial negativa [6]. Nada de esto exige sufrimiento artesanal: `hierarchicalforecast` (Nixtla) trae BottomUp, TopDown, MiddleOut, MinTrace y ERM, más reconciliación probabilística (Normality, Bootstrap, PERMBU, Conformal) [8]; en R, `hts`/`fable` cubre lo mismo [1][3].

:::note[Establecido]
Coherencia como requisito y MinT en forma cerrada [1][2][3]; LightGBM global por encima de los benchmarks estadísticos en retail a escala [4]; cuantiles como estándar probabilístico [5].
:::

:::caution[En debate]
Pérdidas estándar de GBM vs. modelos distribucionales explícitos para conteos intermitentes [6].
:::

:::tip[Problema abierto]
Reconciliar *distribuciones* (no puntos) de forma escalable, seleccionar el método automáticamente, extender a datos discretos, no-negativos y mixtos [2].
:::

### Los modelos fundacionales: el mapa a la fecha de corte

DeepAR estableció el patrón en 2017 — un modelo global, autorregresivo, probabilístico, entrenado sobre muchas series relacionadas, con mejoras de ~15% sobre el estado del arte de entonces [7] — y los TSFM son su descendencia con esteroides. El mapa, verificado paper por paper:

| Modelo (org.) | Qué lo distingue | Acceso |
|---|---|---|
| **Chronos → Chronos-2** (Amazon, 2024–2025) | Tokeniza valores a vocabulario fijo; T5, 20M–710M params; corpus público + sintético [9]. Bolt: hasta 250× más rápido, 20× menos memoria [11]. Chronos-2 (120M params [11]): zero-shot multivariado y **con covariables**, group attention [10] | Apache 2.0 [11] |
| **TimesFM → 2.5** (Google, 2023–2025) | Decoder-only con parches; 200M params; ~100 mil millones de puntos reales [12][13]. La 2.5 baja de 500M a 200M, contexto 16k, cabezal opcional de cuantiles continuos [14] | Pesos abiertos [13][14] |
| **Moirai → 2.0** (Salesforce, 2024–2025) | Masked encoder con any-variate attention; corpus LOTSA >27 mil millones de observaciones [15]. La 2.0 pasa a decoder-only con pérdida cuantílica, 30× más pequeña; resultados competitivos reportados por sus autores en GIFT-Eval (a fecha de corte) [16] | Pesos abiertos [15][16] |
| **TimeGPT-1** (Nixtla, 2023) | Se autodenomina "el primer modelo fundacional de series de tiempo"; el paper no da tamaño, capas ni corpus [17] | API comercial, pesos cerrados [18] |
| **Lag-Llama** (2023) | Decoder-only con lags como covariables; probabilístico univariado; todo open-source [19] | Pesos abiertos [19] |
| **TiRex** (NXAI/Hochreiter, 2025) | **xLSTM** recurrente, no transformer; state-tracking para horizonte largo; resultados competitivos reportados por sus autores en GIFT-Eval frente a modelos mucho más grandes (a fecha de corte) [20] | Pesos en HF [20] |
| **Toto → 2.0** (Datadog, 2025–2026) | 151M params, telemetría multivariada, introduce el benchmark BOOM [21]. La 2.0: familia de 4M a **2,5B params**, resultados competitivos reportados por sus autores en BOOM, GIFT-Eval y TIME —este último resistente a contaminación— (a fecha de corte), escalado sin saturación [22] | Apache 2.0 [21][22] |
| **Sundial** (THU, 2025) | Valores continuos sin tokenización vía TimeFlow loss (flow matching); generativo; corpus TimeBench ~10^12 puntos [23] | Código abierto [23] |

Cuatro tendencias en la serie de releases: (i) convergencia hacia decoder-only con salida cuantílica [14][16][21]; (ii) los modelos se hacen *más chicos* y rápidos, no más grandes [14][16] — Toto 2.0 como excepción militante [22]; (iii) la frontera funcional pasó de "univariado zero-shot" a covariables y multivariado [10][25]; (iv) los datos sintéticos pasaron de complemento a ingrediente central [9][10][22].

:::note[Establecido]
Existencia, arquitectura y corpus de cada modelo, según su paper o repo oficial [9]–[23].
:::

:::caution[En debate]
Las afirmaciones "SOTA" de cada release: se miden en benchmarks elegidos por los propios autores y caducan en meses.
:::

:::tip[Problema abierto]
Si existe una ley de escalado robusta para series de tiempo: Toto 2.0 dice que sí, hasta 2,5B [22]; la tendencia de la industria a achicar modelos sugiere que la evidencia previa decía lo contrario [14][16].
:::

### La disputa: ¿le ganan de verdad a un baseline serio?

Los benchmarks estándar existen y son buenos: **GIFT-Eval** (23 datasets, ~144.000 series, 7 dominios, 17 baselines, y un corpus de preentrenamiento "sin fuga" de ~230 mil millones de puntos contra la contaminación) [24], y **fev-bench** (100 tareas, 46 con covariables, win rates y skill scores con intervalos bootstrap) [25]. Pero el leaderboard cuenta una historia incómoda: a la fecha de corte, según el tracker TSFM.ai, los primeros puestos de GIFT-Eval ya no eran de TSFM puros en zero-shot sino de sistemas agénticos, ensembles y variantes ajustadas — y el propio leaderboard etiqueta entradas con el sufijo "-leaking", señal de que la contaminación no es paranoia sino preocupación operativa viva [26]. (TSFM.ai es un tracker de terceros; el leaderboard canónico vive en Hugging Face/Salesforce [24].)

La crítica con evidencia llega por tres flancos. Uno: baselines supervisados simples — nada más exótico que una ResNet ancha ligeramente modificada — igualan o superan a los foundation models con solo datos de la tarea objetivo y entre 2 y 5 órdenes de magnitud menos datos [27]. Dos: el zero-shot está atado a los dominios de preentrenamiento, y los TSFM fine-tuneados no superan consistentemente a modelos pequeños especializados [28]. Tres: quizá la arquitectura ni siquiera importa — un transformer de parches genérico con entrenamiento simple iguala a los mejores TSFM en zero-shot; los drivers son escala, datos y entrenamiento, no las innovaciones que cada paper reivindica [30]. Se suma la crítica conceptual (blog técnico, fuente secundaria): si cientos de millones de parámetros entrenados en millones de series logran skill scores de ~35–40% frente a un Seasonal Naive, la estructura aprendible en estos benchmarks es limitada, y quizá el futuro sean agentes que buscan sobre el problema específico [29] — argumento consistente con la tendencia agéntica observada en el leaderboard a la fecha de corte [26].

El contrapunto no es trivial: Adler et al. (ICLR 2026) encuentran que cinco TSFM están consistentemente *mejor calibrados* que los baselines, sin sesgo sistemático de sobre/sub-confianza [31] — y la calibración probabilística es justo lo que importa para inventario. Y Chronos-2 reporta ventajas amplias precisamente en tareas con covariables, el caso de uso real de retail [10].

:::note[Establecido]
Metodología de GIFT-Eval y fev-bench [24][25]; zero-shot de TSFM competitivo con modelos supervisados en benchmarks estándar [9][12][15].
:::

:::caution[En debate]
Si esa competitividad sobrevive a baselines supervisados serios [27] y a dominios fuera del preentrenamiento [28]; si la ventaja es arquitectura o datos [30]; la magnitud real de la ganancia sobre baselines estacionales [29].
:::

:::tip[Problema abierto]
Benchmarks resistentes a contaminación (TIME [22], corpus non-leaking [24], flags "-leaking" [26]) y una teoría de cuánta estructura transferible hay entre dominios temporales [28][29].
:::

### Predecir bien, decidir mal

La distinción de fondo es anterior al deep learning: Shmueli (2010) mostró que modelar para explicar y modelar para predecir son objetivos distintos que exigen decisiones metodológicas distintas en todo el pipeline, y que asumir que uno implica el otro es un error extendido [33]. La versión moderna tiene precio en la etiqueta: para fijar precios óptimos hay que modelar la relación *causal* precio→demanda, pero los datos históricos están confundidos — los precios pasados respondieron a la demanda esperada. Schultz et al. demuestran que forecasters con excelente error predictivo fallan al estimar el efecto de cambios de precio, y que Double Machine Learning acoplado a un forecaster transformer gana off-policy quedando apenas detrás on-policy [32]. Traducción operativa: el modelo "menos preciso" según tu backtesting es el que sirve para decidir.

Lyft lo dice sin rodeos: "nuestros datos están fuertemente confundidos por nuestras decisiones previas, así que un modelo meramente correlacional nos fallaría". Su Causal Forecasting System organiza submodelos en un DAG causal explícito y pronostica métricas de negocio condicionales a variables de política — precios, cupones, bonos — para decidir asignación de capital [34]. Implicación para los TSFM: incluso los que aceptan covariables [10] aprenden asociaciones del histórico; nada en su preentrenamiento les da validez off-policy. A la fecha de corte no hay fuente verificable de ningún TSFM con identificación causal explícita.

:::note[Establecido]
La distinción explicar/predecir [33]; la precisión predictiva estándar no garantiza estimaciones causales válidas, demostrado en pricing [32].
:::

:::caution[En debate]
Cuánta precisión predictiva sacrificar por validez causal en cada aplicación — el trade-off on-policy/off-policy de [32].
:::

:::tip[Problema abierto]
Integrar identificación causal en forecasters de propósito general y TSFM; evaluación off-policy estandarizada para forecasting.
:::

## Por qué te importa si trabajas en esto

1. **Inventario y supply son problemas de cuantiles, no de medias.** Quedarse corto y sobrestockear cuestan distinto; por eso M5 Uncertainty pidió nueve cuantiles, no un punto [5]. Entrega distribuciones (al menos P10/P50/P90) y evalúa con pérdidas cuantílicas, no con MAPE [5][6][7].
2. **La coherencia jerárquica es un problema político además de estadístico.** Finanzas planifica al total, trade marketing a categoría-cadena, el almacén al SKU-tienda; sin reconciliación, cada área trabaja con números incompatibles. MinT y la reconciliación probabilística ya están empaquetados en `hierarchicalforecast`/`fable` [1][2][8] — y reconciliar suele *mejorar* la precisión, no solo la consistencia [1][2].
3. **El baseline correcto en retail ya no es ARIMA: es un LightGBM global** con features de calendario, precio y promoción — la lección central de M5 Accuracy (+22,4% del ganador sobre el mejor benchmark estadístico) [4]. Cualquier método nuevo se compara contra eso, no contra naive.
4. **Los TSFM son el "primer borrador" más barato que existe** para cientos de series con poco histórico — lanzamientos, long tail, cold-start: zero-shot decente sin pipeline de entrenamiento [9][12][15], con calibración sorprendentemente buena [31]. Pero un equipo con tiempo y datos de la tarea puede igualarlos con modelos supervisados simples [27][28]. Regla práctica: TSFM para escala y cold-start; modelo propio para las series que mueven el P&L.
5. **Si el forecast alimenta una decisión de precio o promoción, exige validez causal, no solo backtesting.** Un modelo entrenado con precios confundidos simulará mal cualquier política nueva [32][34]. Para elasticidades: experimentos o double ML sobre el forecaster [32]; para planeación: variables de política como inputs explícitos, al estilo Lyft [34].
6. **Cuidado con la contaminación al evaluar TSFM sobre datos públicos** — M5 incluido, que está en todos los corpus. Usa benchmarks con corpus non-leaking [24], tareas con covariables tipo fev-bench [25], o datos propios posteriores al corte de entrenamiento [22][26].

## Preguntas dignas de tesis

**T1. Reconciliación probabilística de pronósticos generados por TSFM en jerarquías de retail.**
*Qué se sabe:* la reconciliación puntual está resuelta (MinT [1]) y la probabilística tiene métodos (Normality, Bootstrap, PERMBU, Conformal [8][2]); los TSFM producen cuantiles zero-shot razonablemente calibrados [31], pero pronostican cada serie (o grupo [10]) sin garantizar coherencia jerárquica. *Dónde está el aporte:* estudiar (p. ej., sobre M5 [4][5]) si reconciliar las distribuciones de un TSFM preserva o destruye su calibración, qué método probabilístico interactúa mejor con salidas cuantílicas, y si la coherencia mejora la precisión en niveles intermedios, como con forecasters clásicos [1][2]. Es un cruce que ninguna de las dos literaturas cubre.

**T2. ¿Cuánto del desempeño de los TSFM en retail es estructura transferible y cuánto es contaminación o memoria del dominio?**
*Qué se sabe:* el zero-shot depende del solapamiento con los dominios de preentrenamiento [28]; los benchmarks responden con corpus non-leaking [24], TIME [22] y flags de leaking en leaderboards [26]; baselines supervisados simples igualan a los TSFM con datos de la tarea [27]; la arquitectura importa menos que los datos [30]. *Dónde está el aporte:* un protocolo de evaluación para retail con datos privados post-corte que descomponga la ganancia del TSFM sobre (i) Seasonal Naive, (ii) LightGBM global estilo M5 [4] y (iii) el mismo TSFM fine-tuneado, midiendo además calibración [31] y cuantiles extremos relevantes para inventario [5][6]. La pregunta está planteada; para retail, no está resuelta.

**T3. Forecasting causal para promociones: extender el enfoque off-policy de pricing a la mezcla promocional.**
*Qué se sabe:* en pricing, los forecasters correlacionales fallan off-policy y el double ML acoplado a un transformer recupera el efecto causal del precio con costo predictivo pequeño on-policy [32]; en marketplaces, los sistemas de forecasting causal con DAG explícito sostienen decisiones de presupuesto a escala [34]; la distinción explicar/predecir da el marco [33]. *Dónde está el aporte:* replicar el diseño de [32] para *promociones* (descuento, display, feature — variables más discretas y con más interacciones que el precio), evaluando off-policy con experimentos o cambios de política naturales, y comparando contra TSFM con covariables [10] usados ingenuamente como simuladores. Hipótesis fundada en [32]: el TSFM ganará en backtesting y perderá en la simulación contrafactual — cuantificar ese gap sería útil de inmediato para revenue management.

## Fuentes

Todas las URLs fueron abiertas y leídas durante la investigación.

1. Wickramasuriya, S. L., Athanasopoulos, G. & Hyndman, R. J. (2019). *Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization.* Journal of the American Statistical Association, 114(526), 804–819. https://robjhyndman.com/publications/mint/
2. Athanasopoulos, G., Hyndman, R. J., Kourentzes, N. & Panagiotelis, A. (2024). *Forecast reconciliation: A review.* International Journal of Forecasting, 40(2), 430–456. https://robjhyndman.com/papers/hf_review.pdf
3. Hyndman, R. J. & Athanasopoulos, G. *Forecasting: Principles and Practice* (3.ª ed.), cap. 11 "Forecasting hierarchical and grouped time series". https://otexts.com/fpp3/hierarchical.html
4. Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022; preprint verificado de oct 2020). *The M5 Accuracy competition: Results, findings and conclusions.* International Journal of Forecasting. https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf
5. Makridakis, S., Spiliotis, E., Assimakopoulos, V., Chen, Z., Gaba, A., Tsetlin, I. & Winkler, R. L. (2022). *The M5 uncertainty competition: Results, findings and conclusions.* International Journal of Forecasting, 38(4), 1365–1385. https://pure.unic.ac.cy/en/publications/the-m5-uncertainty-competition-results-findings-and-conclusions
6. Ziel, F. (2021). *M5 Competition Uncertainty: Overdispersion, distributional forecasting, GAMLSS and beyond.* arXiv:2107.06675. https://arxiv.org/abs/2107.06675
7. Salinas, D., Flunkert, V. & Gasthaus, J. (2017, rev. 2019). *DeepAR: Probabilistic forecasting with autoregressive recurrent networks.* arXiv:1704.04110. https://arxiv.org/abs/1704.04110
8. Nixtla. *HierarchicalForecast* — documentación oficial. https://nixtlaverse.nixtla.io/hierarchicalforecast/index.html
9. Ansari, A. F., Stella, L., Turkmen, C. et al. (2024). *Chronos: Learning the language of time series.* arXiv:2403.07815. https://arxiv.org/abs/2403.07815
10. Ansari, A. F. et al. (2025). *Chronos-2: From univariate to universal forecasting.* arXiv:2510.15821. https://arxiv.org/abs/2510.15821
11. Amazon Science. Repo oficial `chronos-forecasting` (GitHub). https://github.com/amazon-science/chronos-forecasting
12. Das, A., Kong, W., Sen, R. & Zhou, Y. (2023, rev. 2024). *A decoder-only foundation model for time-series forecasting.* arXiv:2310.10688. https://arxiv.org/abs/2310.10688
13. Google Research (2024-02-02, act. mayo 2024). *A decoder-only foundation model for time-series forecasting* (blog). https://research.google/blog/a-decoder-only-foundation-model-for-time-series-forecasting/
14. Google Research. Repo oficial `timesfm` (GitHub). https://github.com/google-research/timesfm
15. Woo, G., Liu, C., Kumar, A., Xiong, C., Savarese, S. & Sahoo, D. (2024). *Unified training of universal time series forecasting transformers* (Moirai). arXiv:2402.02592. https://arxiv.org/abs/2402.02592
16. Liu, C., Aksu, T., Liu, J. et al. (2025). *Moirai 2.0: When less is more for time series forecasting.* arXiv:2511.11698. https://arxiv.org/abs/2511.11698
17. Garza, A., Challu, C. & Mergenthaler-Canseco, M. (2023, rev. 2024). *TimeGPT-1.* arXiv:2310.03589. https://arxiv.org/abs/2310.03589
18. Nixtla. Repo oficial del SDK `nixtla` (GitHub). https://github.com/Nixtla/nixtla
19. Rasul, K. et al. (2023, rev. 2024). *Lag-Llama: Towards foundation models for probabilistic time series forecasting.* arXiv:2310.08278. https://arxiv.org/abs/2310.08278
20. Auer, A., Podest, P., Klotz, D., Böck, S., Klambauer, G. & Hochreiter, S. (2025). *TiRex* (NeurIPS 2025). arXiv:2505.23719. https://arxiv.org/abs/2505.23719
21. Cohen, B., Khwaja, E. et al. — Datadog (2025). *This time is different: An observability perspective on time series foundation models* (Toto + benchmark BOOM). arXiv:2505.14766. https://arxiv.org/abs/2505.14766
22. Datadog (2026-05-14). *Toto 2.0: Time series forecasting enters the scaling era* (blog oficial). https://www.datadoghq.com/blog/ai/toto-2/
23. Liu, Y., Qin, G., Shi, Z. et al. (2025, rev. may 2026). *Sundial: A family of highly capable time series foundation models.* arXiv:2502.00816. https://arxiv.org/abs/2502.00816
24. Aksu, T., Woo, G., Liu, J. et al. (2024). *GIFT-Eval: A benchmark for general time series forecasting model evaluation.* arXiv:2410.10393. https://arxiv.org/abs/2410.10393
25. Shchur, O., Ansari, A. F., Turkmen, C., Stella, L., Erickson, N. et al. (2025, rev. feb 2026). *fev-bench: A realistic benchmark for time series forecasting.* arXiv:2509.26468. https://arxiv.org/abs/2509.26468
26. TSFM.ai. *GIFT-Eval Leaderboard* (tracker de terceros del leaderboard oficial). https://tsfm.ai/benchmarks/gift-eval
27. Xu, Z., Gupta, A., Cheng, W., Shen, A., Shen, J., Talwalkar, A. & Khodak, M. (2024, rev. 2025). *Specialized foundation models struggle to beat supervised baselines.* arXiv:2411.02796. https://arxiv.org/abs/2411.02796
28. Karaouli, N., Coquenet, D., Fromont, E., Mermillod, M. & Reyboz, M. (2025). *How foundational are foundation models for time series forecasting?* (NeurIPS 2025 Workshop BERT2S). arXiv:2510.00742. https://arxiv.org/abs/2510.00742
29. Shako (2026-03-10). *Against time-series foundation models* (blog técnico; fuente secundaria). https://shakoist.substack.com/p/against-time-series-foundation-models
30. Wen, Y., Gifford, W. M., Reddy, C., Nguyen, L. M., Kalagnanam, J. & Julius, A. A. (2026-02-06). *Revisiting the generic transformer: Deconstructing a strong baseline for time series foundation models.* arXiv:2602.06909. https://arxiv.org/abs/2602.06909
31. Adler, C., Chang, Y., Draxler, F., Abdi, S. & Smyth, P. (2025, rev. may 2026). *Beyond accuracy: Are time series foundation models well-calibrated?* (ICLR 2026). arXiv:2510.16060. https://arxiv.org/abs/2510.16060
32. Schultz, D., Stephan, J., Sieber, J., Yeh, T., Kunz, M., Doupe, P. & Januschowski, T. (2023, rev. 2024). *Causal forecasting for pricing.* arXiv:2312.15282. https://arxiv.org/abs/2312.15282
33. Shmueli, G. (2010). *To explain or to predict?* Statistical Science, 25(3), 289–310. https://projecteuclid.org/journals/statistical-science/volume-25/issue-3/To-Explain-or-to-Predict/10.1214/10-STS330.full
34. Rich, D. (DJ Rich) & Manek, S. (2022-06-28). *Causal forecasting at Lyft (Part 1).* Lyft Engineering. https://eng.lyft.com/causal-forecasting-at-lyft-part-1-14cca6ff3d6d

## Nota de verificación

La fuente de Lyft [34] no era accesible a la verificación automatizada por un problema de certificado del sitio; se verificó descargando la página directamente y el contenido citado se leyó íntegro.
