---
title: "Inferencia causal en marketing"
kicker: "Frontera del conocimiento"
chapterMeta: "28 fuentes verificadas"
---

eBay pagaba por salir en el buscador cuando alguien tecleaba «eBay». Blake, Nosko y Tadelis hicieron el experimento que nadie quería: apagar el paid search en mercados aleatorizados. Las keywords de marca no mostraron beneficio medible a corto plazo, los retornos generales quedaron muy por debajo de las estimaciones no experimentales, y el poco efecto real se concentraba en usuarios nuevos o infrecuentes [14]. La atribución llevaba años contando como incremental la demanda orgánica con peaje.

La pregunta central de la medición de marketing es engañosamente simple: **¿cuántas de estas conversiones habrían ocurrido de todos modos?** Esa diferencia —el contrafactual— es la *incrementalidad*: una cantidad causal, no una métrica de reporting. La infraestructura construida entre 2000 y 2020 (last-click, atribución multi-touch, ROAS de plataforma) responde a otra pregunta, correlacional: ¿qué anuncios *tocaron* a los que convirtieron? Una década de experimentos masivos demostró que ambas dan respuestas sistemáticamente distintas [13][14][15][16].

El problema sigue abierto por tres razones que se refuerzan. **Estadística**: el efecto de la publicidad es pequeño frente a la varianza natural de las ventas; con 25 experimentos de campo, Lewis y Rao mostraron que el intervalo de confianza típico del ROI supera los 100 puntos porcentuales y que un experimento informativo puede requerir más de 10 millones de personas-semana [13] — incluso un RCT bien hecho responde con ruido. **Econométrica**: la publicidad está targetizada por diseño, la exposición es endógena, y los métodos observacionales no recuperan el efecto experimental ni con miles de covariables [15][16]. **De infraestructura**: el sustrato de la atribución individual —cookies de terceros, identificadores de dispositivo— se está desmantelando por regulación y decisiones de plataforma [18][19][20][21]. La paradoja es productiva: justo cuando existen las mejores herramientas para estimar efectos causales heterogéneos [2][3][5][6], el dato individual que las alimentaba escasea. Esa tensión es la frontera. *(Fecha de corte de las fuentes: 2026-06-12.)*

## Dónde está la frontera

### Uplift: de predecir conversiones a decidir a quién tratar

El uplift modeling no pregunta «¿quién convertirá?» sino «¿en quién el tratamiento *causa* la conversión?»; Gutierrez y Gérardy lo formalizan bajo el modelo causal de Rubin y ordenan el campo en tres familias [1]. La frontera metodológica es hoy la literatura de efectos heterogéneos (CATE): los meta-learners de Künzel et al. [2] y los causal forests de Wager y Athey [3]. Las herramientas son industriales —**CausalML** (Uber) [5], **EconML** (Microsoft, hoy en PyWhy) [6]— y existe un benchmark público de Criteo construido sobre varios RCTs [4]. El efecto individual τ(x) nunca se observa, así que evaluar y seleccionar modelos de uplift es más frágil que en ML supervisado [1][4] *(desarrollo completo: Frontera 05)*.

### Geo-experimentos: medir sin saber quién eres

El diseño es de una sobriedad encantadora: regiones no superpuestas asignadas al azar a tratamiento o control, condición materializada con publicidad geo-segmentada, medición sobre series agregadas. Lo sistematizaron Vaver y Koehler (Google) en 2011 [7], y su virtud moderna es que no usa dato individual: el colapso del tracking le resbala [7][20]. El problema duro: pocas unidades, muy heterogéneas —un geo "Ciudad de México" no se parece a un geo "Mérida"— y presupuestos que inducen interferencia. Tres ataques conviven. **Trimmed Match** (Chen y Au, *Annals of Applied Statistics* 2022): estimador robusto, libre de distribución e interpretable del iROAS (retorno incremental por unidad de gasto) para pares de geos aleatorizados, que recorta adaptativamente los pares mal emparejados, con librería abierta de diseño y post-análisis [8][9]. **GeoLift** (Meta): paquete R de punta a punta —selección de mercados, poder, inferencia— sobre control sintético aumentado [10]; su base, el ASCM de Ben-Michael, Feller y Rothstein, corrige con ridge el sesgo cuando el ajuste pre-tratamiento es imperfecto [11]. Y **CausalImpact** (BSTS, Brodersen et al.): contrafactuales con series de tiempo estructurales bayesianas, con el lift de campañas como caso de uso explícito [12].

:::caution[En debate]
Qué estimador conviene en cada régimen no tiene árbitro neutral: cada empresa empuja su stack y lo valida en sus propios datos [8][10][12].
:::

:::tip[Problema abierto]
La interferencia entre geos (spillovers, presupuesto compartido) y los experimentos con muy pocas unidades: Trimmed Match lo ataca; no lo cierra [8].
:::

### La crítica causal a la atribución

Gordon, Zettelmeyer, Bhargava y Chapsky compararon 15 RCTs publicitarios en Facebook —500 millones de observaciones usuario-experimento, 1.600 millones de impresiones— contra múltiples modelos observacionales: fallan con frecuencia en reproducir los efectos experimentales, incluso condicionando en demografía y comportamiento extensos [15]. La secuela ("Close Enough?", con Moakler) subió a 663 experimentos y más de 5.000 features por usuario para evaluar double/debiased ML y propensity score matching estratificado: ninguno recupera el efecto causal de forma confiable [16]. Es lo más parecido a un veredicto que tiene el campo: el problema no es de capacidad de modelado, es de identificación. Berman puso la pata teórica: modelada como compensación de equipo con externalidades, la atribución last-touch *sobre-incentiva* exposiciones y suele reducir las ganancias del anunciante; un reparto tipo Shapley lo mejora, con efectos paradójicos sobre publishers y eficiencia de mercado [17]. Y el MTA "sofisticado" (Shapley, Markov) sigue siendo reparto de crédito sobre datos observacionales, no un estimador del contrafactual: la crítica le aplica entera [15][16][17].

:::note[Establecido]
Los métodos observacionales de medición publicitaria —incluido el MTA— divergen sistemáticamente de los experimentos [13][14][15][16]; el last-touch genera incentivos distorsionados [17].
:::

**En debate**: si mejores confounders rescatan los métodos no experimentales — [16] sugiere que no con los datos de hoy, pero es un resultado sobre Facebook, no un teorema. **Problema abierto**: un MTA causalmente válido sin experimento no existe como método aceptado; la dirección dominante es experimentación más modelos calibrados [15][16].

### El giro por privacidad: del tracking individual al agregado

Desde iOS, iPadOS y tvOS 14.5, una app necesita permiso explícito del usuario —el framework App Tracking Transparency— para rastrearlo; sin permiso, el IDFA devuelve todo ceros y el tracking queda prohibido [18]. La vía de medición sancionada es **AdAttributionKit**, sucesor que mejora SKAdNetwork: postbacks firmados por Apple, valores de conversión limitados y *crowd anonymity* —los campos sensibles solo se rellenan al superar umbrales de instalaciones atribuidas—, con el fingerprinting prohibido [19]. La plataforma móvil más valiosa institucionalizó la medición agregada y retardada. En Chrome la saga fue más barroca: el 22 de abril de 2025 Google anunció que **mantiene las cookies de terceros** con el modelo de elección existente [20]; el 17 de octubre de 2025 retiró **diez tecnologías de Privacy Sandbox por baja adopción** —incluidas Attribution Reporting API, Topics y Protected Audience—, conservando CHIPS, FedCM y Private State Tokens, y apuntando a un estándar web interoperable de atribución aún en proceso [21]. Ni la deprecación ni el reemplazo ocurrieron como se anunciaron: quedó incertidumbre estructural, en sí misma un argumento para métodos que no dependen del tracking [20][21]. En el punto medio, los *clean rooms*: **Ads Data Hub** cruza tu first-party data con datos de evento de Google aplicando agregación antes de que nada salga —el dato bruto nunca es accesible— [22]; **Amazon Marketing Cloud** consulta señales pseudonimizadas a nivel evento pero solo devuelve salidas agregadas y anónimas [23].

:::note[Establecido]
Los hechos de plataforma de arriba —ATT/IDFA [18], AdAttributionKit [19], las decisiones de Chrome de 2025 [20][21], clean rooms con salida solo agregada [22][23]— son documentación primaria estable.
:::

**En debate**: cómo quedará ese estándar interoperable de atribución (sin especificación estable a la fecha de corte) [21]. **Problema abierto**: la medición causal *individual* multi-plataforma; la industria está respondiendo abandonándola por experimentos y agregados. Este eje cambia rápido.

### El renacimiento del MMM, con experimentos como ancla

El marketing mix modeling —regresión sobre series agregadas de ventas y medios— pasó de jurásico a imprescindible por la mejor razón posible: no necesita dato individual y es, por construcción, la solución privacy-safe [25]. Sus grietas son las de siempre —observacional sobre datos targetizados, sensible a los priors con muestra pequeña [26]—, y la síntesis que define la frontera es usar geo-experimentos u holdouts como anclas causales y el MMM como interpolador que reparte presupuesto entre anclas [24][27], como encarna Netflix al medir el paid media solo sobre los signups que la campaña *causó* [28]; cuántos experimentos anclan suficientemente un modelo sigue en debate. *(Tratamiento completo: Frontera 02.)*

## Por qué te importa si trabajas en esto

1. **El ROAS de plataforma y el MTA no estiman el contrafactual** [14][15][16]: las divergencias son grandes y no se corrigen con más covariables. Decidir presupuesto así es optimizar contra una métrica sesgada con signo y magnitud desconocidos.
2. **El geo-experimento da la mejor relación rigor/viabilidad** sin experimentos a nivel usuario: cero dato individual, tooling maduro (GeoLift, trimmed_match, CausalImpact) y metodología publicada y revisada [7][8][9][10][12].
3. **Dimensiona el poder antes de prometer respuestas**: muchos experimentos nacen muertos por potencia insuficiente; calcular MDE en fase de diseño, como hacen GeoLift y trimmed_match, es la diferencia entre medir y teatralizar [8][10][13].
4. **El uplift convierte la causalidad en targeting**: no a quién le predigo conversión, sino en quién el tratamiento la causa. CausalML y EconML están listos para producción y el encuadre CATE conecta con pricing y CRM [1][2][3][5][6].
5. **La volatilidad de plataforma es riesgo de arquitectura**: Attribution Reporting API, retirada en octubre de 2025 [21]; el IDFA, a cero [18]. Los métodos agregados y los clean rooms [22][23] son la cobertura estructural.
6. **El stack completo lo opera un solo equipo**: MMM bayesiano + geo-experimentos + uplift, de punta a punta, con software libre [5][6][9][10][24][25][27].

## Preguntas dignas de tesis

**T1. Atribución multi-touch con validez causal: ¿puede el reparto de crédito acercarse al contrafactual?**
*Qué se sabe:* los métodos observacionales de atribución divergen sistemáticamente de los experimentos, incluso con miles de features por usuario [15][16]; el last-touch distorsiona los incentivos y un reparto tipo Shapley los mejora sin volverse causal [17]; y los experimentos que servirían de vara son caros y ruidosos [13]. *Dónde estaría el aporte:* un MTA híbrido que use pocos experimentos como anclas causales para corregir —o al menos acotar— el reparto de crédito observacional: ¿bajo qué supuestos un Shapley calibrado con RCTs aproxima el efecto incremental?, evaluado contra experimentos held-out al estilo de [15][16]. Un resultado de imposibilidad riguroso también sería publicable.

**T2. Estimadores para geo-experimentos con interferencia y pocas unidades: ¿Trimmed Match, synthetic control aumentado o híbridos?**
*Qué se sabe:* Trimmed Match maneja heterogeneidad extrema y algo de interferencia presupuestaria [8]; GeoLift/ASCM, el caso cuasi-experimental con pocas unidades tratadas y mal ajuste pre-tratamiento [10][11]; BSTS, contrafactuales de series temporales [12]. *Dónde estaría el aporte:* una comparación sistemática y honesta (simulación más replicación sobre experimentos reales) de las tres familias bajo spillovers explícitos entre geos —e-commerce con envío cruzado, medios con derrame de señal— y en mercados pequeños (menos de 30 geos útiles), de los que las publicaciones corporativas dicen poco: cada empresa valida su método en sus propios datos [8][10][12].

**T3. Uplift bajo señal agregada y censurada por privacidad.** Aprender y evaluar políticas de targeting cuando la recompensa llega agregada, retardada y con umbrales de crowd anonymity [18][19], no con las etiquetas individuales que la literatura clásica da por sentadas [1][4] *(ver Frontera 05)*.

## Fuentes

1. Gutierrez, P. & Gérardy, J.-Y. (2017). *Causal Inference and Uplift Modelling: A Review of the Literature*. PMLR vol. 67 (PAPIs). http://proceedings.mlr.press/v67/gutierrez17a.html
2. Künzel, S., Sekhon, J., Bickel, P. & Yu, B. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. PNAS (preprint arXiv). https://arxiv.org/abs/1706.03461
3. Wager, S. & Athey, S. (2018). *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests*. JASA (preprint arXiv). https://arxiv.org/abs/1510.04342
4. Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T. & Rahier, T. (2021). *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling*. arXiv. https://arxiv.org/abs/2111.10106
5. Uber. *CausalML* (repositorio). GitHub. https://github.com/uber/causalml
6. Microsoft Research / PyWhy. *EconML* (repositorio). GitHub. https://github.com/py-why/EconML
7. Vaver, J. & Koehler, J. (2011). *Measuring Ad Effectiveness Using Geo Experiments*. Google Research. https://research.google/pubs/measuring-ad-effectiveness-using-geo-experiments/
8. Chen, A. & Au, T. (2022). *Robust Causal Inference for Incremental Return on Ad Spend with Randomized Paired Geo Experiments*. Annals of Applied Statistics (preprint arXiv 1908.02922). https://arxiv.org/abs/1908.02922
9. Google. *trimmed_match* (repositorio). GitHub. https://github.com/google/trimmed_match
10. Meta (Facebook Incubator). *GeoLift* (repositorio). GitHub. https://github.com/facebookincubator/GeoLift
11. Ben-Michael, E., Feller, A. & Rothstein, J. (2018, rev. 2020). *The Augmented Synthetic Control Method*. arXiv. https://arxiv.org/abs/1811.04170 — Se cita el preprint; la versión final de journal no fue verificada.
12. Brodersen, K., Gallusser, F., Koehler, J., Remy, N. & Scott, S. (2015). *Inferring causal impact using Bayesian structural time-series models*. Annals of Applied Statistics / Google Research. https://research.google/pubs/inferring-causal-impact-using-bayesian-structural-time-series-models/
13. Lewis, R. & Rao, J. (2015). *The Unfavorable Economics of Measuring the Returns to Advertising*. Quarterly Journal of Economics 130(4), 1941–1973. https://ideas.repec.org/a/oup/qjecon/v130y2015i4p1941-1973.html
14. Blake, T., Nosko, C. & Tadelis, S. (2014/2015). *Consumer Heterogeneity and Paid Search Effectiveness: A Large Scale Field Experiment*. NBER WP 20171 (publicado en Econometrica 83, 155–174). https://www.nber.org/papers/w20171
15. Gordon, B., Zettelmeyer, F., Bhargava, N. & Chapsky, D. (2019). *A Comparison of Approaches to Advertising Measurement: Evidence from Big Field Experiments at Facebook*. Marketing Science 38(2), 193–225. https://ideas.repec.org/a/inm/ormksc/v38y2019i2p193-225.html
16. Gordon, B., Moakler, R. & Zettelmeyer, F. (2022). *Close Enough? A Large-Scale Exploration of Non-Experimental Approaches to Advertising Measurement*. arXiv. https://arxiv.org/abs/2201.07055 — Se cita el preprint; la versión de journal posterior no fue verificada.
17. Berman, R. (2018). *Beyond the Last Touch: Attribution in Online Advertising*. Marketing Science 37(5), 771–792. https://ideas.repec.org/a/inm/ormksc/v37y2018i5p771-792.html
18. Apple. *User Privacy and Data Use* (App Store, documentación para desarrolladores). https://developer.apple.com/app-store/user-privacy-and-data-use/
19. Apple. *Ad Attribution* (AdAttributionKit / SKAdNetwork, documentación para desarrolladores). https://developer.apple.com/app-store/ad-attribution/
20. Chavez, A. (2025-04-22). *Next steps for Privacy Sandbox and tracking protections in Chrome*. Blog de Privacy Sandbox (Google). https://privacysandbox.google.com/blog/privacy-sandbox-next-steps
21. Google (2025-10-17). *Update on plans for Privacy Sandbox technologies*. Blog de Privacy Sandbox. https://privacysandbox.google.com/blog/update-on-plans-for-privacy-sandbox-technologies
22. Google. *Ads Data Hub: introducción* (documentación oficial). https://developers.google.com/ads-data-hub/guides/intro
23. Amazon Ads. *Amazon Marketing Cloud* (página oficial de producto). https://advertising.amazon.com/solutions/products/amazon-marketing-cloud
24. Google. *Meridian* (sitio oficial para desarrolladores). https://developers.google.com/meridian
25. Meta Marketing Science. *Robyn* (repositorio). GitHub. https://github.com/facebookexperimental/Robyn
26. Jin, Y., Wang, Y., Sun, Y., Chan, D. & Koehler, J. (2017). *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects*. Google Research. https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/
27. PyMC Labs. *PyMC-Marketing* (documentación oficial). https://www.pymc-marketing.io/
28. Netflix Technology Blog (2019-02-04). *Engineering to Improve Marketing Effectiveness (Part 3) — Scaling Paid Media campaigns*. https://netflixtechblog.com/engineering-to-scale-paid-media-campaigns-84ba018fb3fa

## Nota de verificación

Para [13], [15] y [17] el texto completo del journal está tras paywall: se verificaron el abstract y los metadatos en las páginas citadas. La fuente de Netflix [28] no era accesible a la verificación automatizada por un problema de certificado; se verificó accediendo directamente al sitio y el contenido citado se leyó íntegro.
