---
title: "Marketing Mix Modeling"
kicker: "Frontera del conocimiento"
chapterMeta: "26 fuentes verificadas"
---

La historia de este regreso empieza con un interruptor: Apple condicionó el tracking al permiso explícito del usuario [1], Google pasó años anunciando el funeral de las cookies de terceros en Chrome para acabar archivando el expediente [2][3], y para entonces la industria ya había movido el presupuesto de medición hacia métodos que no dependen de saber quién es cada usuario *(los hitos, en el giro por privacidad de Frontera 01)*.

El gran beneficiario fue la técnica que nunca lo necesitó: el Marketing Mix Modeling. Series temporales agregadas —semanales o diarias, nacionales o por región— de inversión publicitaria y de ventas, y un modelo que estima cuánto incremento causa cada canal. Sin identificadores, sin rutas de conversión individuales: inmune por construcción a la pérdida de señal de tracking. El regreso es medible: 49% de los marketers a nivel mundial usaban MMM (Supermetrics, sept-2024), 56% de los compradores de medios de EE. UU. planeaban apoyarse más en él en 2025 (IAB, dic-2024) y un 61,4% lo quería "mejor y más rápido" (EMARKETER/Snap, jul-2024) [4]. El IAB ya publicó su guía de modernización del MMM [5], y la academia encuadra el fenómeno igual: la privacidad empuja a los anunciantes —también pymes— hacia técnicas probabilísticas de medición, viables ahora gracias al open source [22]. Dos matices antes de emocionarse: esas cifras de adopción salen de encuestas comerciales con metodologías no auditadas (tómalas como dirección, no como decimal), y cuánto del resurgimiento es estructural y cuánto moda de ciclo sigue en debate.

La trampa: esa gran virtud —solo agregados— es también la debilidad estadística del MMM. Esto es inferencia causal con datos observacionales: dos o tres años de datos semanales son ~100-150 observaciones para estimar carryover (adstock), saturación (curvas tipo Hill) y ROI por canal [6], con inversiones correlacionadas entre canales, rango de gasto limitado y un sesgo de selección de libro: targeting, estacionalidad y efectos de funnel mueven la inversión junto con la demanda, así que la correlación gasto-ventas no es efecto causal [7]. Y hay algo peor: modelos con saturación y modelos con efectividad que cambia en el tiempo pueden producir datos indistinguibles entre sí — e implicar asignaciones óptimas de presupuesto radicalmente distintas [20]. La respuesta dominante de la última década tiene dos patas: volverse bayesiano [6][8] y calibrar el modelo con experimentos [9][12][18][23]. Cómo hacer esa calibración de forma estadísticamente honesta, y hasta dónde llega, es exactamente la frontera.

*Fecha de corte de las fuentes: 2026-06-12, todas verificadas ese día. Las versiones de librerías y estados de mantenimiento son los observados en esa fecha; en este ecosistema, caducan rápido.*

## Dónde está la frontera

### El núcleo bayesiano: priors, jerarquías geo y el tiempo como sospechoso

El paper plantilla es el de Jin, Wang, Sun, Chan y Koehler (Google, 2017): adstock para el carryover, curva de Hill para la saturación, estimación bayesiana "para aprovechar el conocimiento previo acumulado en modelos de media mix anteriores o relacionados", y ROAS y ROAS marginal calculados desde la posterior completa, de modo que la incertidumbre llega viva hasta la decisión de presupuesto. Con datos simulados y de un anunciante real de champú, los autores mostraron que la varianza de los estimadores cambia la mezcla óptima recomendada [6]. Casi todas las herramientas bayesianas actuales son variaciones de ese diseño.

La segunda pieza ataca la escasez de datos: el Geo-level Bayesian Hierarchical MMM de Sun, Wang, Jin, Chan y Koehler (2017) sustituye la serie nacional por decenas o cientos de regiones con parámetros parcialmente compartidos. Más observaciones y más variación útil del gasto significan intervalos de credibilidad más estrechos y, bajo ciertas condiciones, menos sesgo de targeting; la ganancia se degrada cuando algún canal solo tiene datos nacionales [8]. Esta línea es la base directa de Meridian [10][11].

La tercera pieza es la dinámica temporal: coeficientes que cambian. Ng, Wang y Dai (motivados por el MMM de Uber) propusieron un modelo bayesiano de coeficientes variables en el tiempo (BTVC) con estructura jerárquica e inferencia variacional estocástica [19]; PyMC-Marketing implementa la idea con aproximaciones de procesos gaussianos [17]. Suena necesario, y probablemente lo sea — pero la efectividad cambiante es justo una de las cosas que el problema de identificación confunde con la saturación [20].

:::note[Establecido]
La formulación adstock + Hill + priors bayesianos con propagación de incertidumbre hasta la decisión es el estándar de facto [6]. El modelado geo-jerárquico gana precisión real cuando hay datos subnacionales [8].
:::

:::caution[En debate]
Qué tan informativos deben ser los priors: el campo no tiene consenso sobre priors por defecto y cada herramienta elige distinto. Y si los coeficientes time-varying añaden señal o sobreajuste, dada la identificación débil [19][20].
:::

### El ecosistema open-source

La barrera de entrada colapsó: tres frameworks serios, gratuitos, con licencias permisivas.

| Herramienta | Enfoque | Estado verificado |
|---|---|---|
| **Google Meridian** [10][11][26] | Bayesiano causal, MCMC con NUTS, soporte GPU, geo-escala, calibración con experimentos, reach & frequency | v1.x; desarrollo activo a fecha de corte (jun-2026) |
| **Meta Robyn** [14][15][16][25] | Ridge + optimización evolutiva multiobjetivo (Nevergrad) con frente de Pareto, descomposición de series, optimizador de presupuesto | v3.x; mantenimiento activo a fecha de corte |
| **PyMC-Marketing** [17] | Bayesiano; adstock y saturación intercambiables, time-varying vía GP, lift tests, módulos CLV y customer choice | v0.x; desarrollo muy activo a fecha de corte |
| **Google LightweightMMM** [13] | Bayesiano ligero | Archivado y de solo lectura desde el 19-ene-2026; migración oficial recomendada a Meridian |

Robyn es el disidente metodológico: nada de posteriores, sino ridge más evolución. Se autodefine como "experimental, semi-automated", su versión Python es una "LLM-translated Beta version" que "might encounter bugs" [14] —al menos avisan—, y su paper de presentación lo enmarca como un "empaquetado" del MMM para reducir barreras de adopción en pymes y sesgos del modelador [16]. Sobre Uber Orbit: el paper BTVC está verificado [19]; el estado de mantenimiento actual del paquete, no, así que aquí no se afirma nada al respecto.

La primera comparación con revisión por pares acaba de llegar: Runge y Pauwels (2026) ordenan los cuatro paquetes en un eje automatización/usabilidad vs. rigor/personalización —Robyn el más automatizado, PyMC-Marketing el más personalizable, Meridian como framework bayesiano con optimización de presupuesto completa— y señalan los retos: balancear accesibilidad contra rigor, vetar las innovaciones computacionales (el Pareto multiobjetivo de Robyn carece de justificación estadística formal completa) y garantizar que las estimaciones observacionales admitan lectura causal [22].

:::note[Establecido]
Existencia, autoría, licencia, metodología declarada y estado de mantenimiento de cada herramienta a la fecha de corte [10][11][13][14][15][17][25].
:::

:::caution[En debate]
Cuál enfoque produce mejores decisiones —ridge+evolutivo vs. bayesiano completo—: la comparación sistemática con revisión por pares apenas empieza [22]. Y las cifras de versión y actividad caducan rápido.
:::

### Calibrar con experimentos: la respuesta causal y su letra pequeña

La jugada central de la frontera tiene tres capas verificadas.

**La fuente de verdad.** Los geo-experimentos de Vaver y Koehler siguen siendo el estándar para generar los puntos de anclaje causales del MMM [23] *(el diseño geo, en Frontera 01)*.

**Cómo inyectar el experimento en el modelo.** Hay tres mecanismos documentados. Zhang et al. (Google, 2024) reparametrizan el modelo para que el ROAS sea un parámetro explícito cuyo prior se fija directamente con resultados experimentales; en simulaciones, esto "reduce significativamente el sesgo y la incertidumbre de las posteriores de ROAS" [9]. Es el mecanismo de Meridian, cuya documentación recomienda usar el punto estimado del experimento como media del prior y su error estándar como desviación, con helpers para construir las lognormales [12]. PyMC-Marketing va por otro lado: `add_lift_test_measurements()` añade un término de verosimilitud Gamma sobre el cambio en la curva de saturación implicado por cada experimento; el efecto demostrado en su documentación es menos sesgo, intervalos más estrechos y —clave— capacidad de distinguir canales con gasto correlacionado [18]. Robyn incorpora calibración contra ground truth dentro de su selección de modelos Pareto [15][25].

**La letra pequeña.** La propia documentación de Meridian lo admite: los experimentos están ligados a sus condiciones específicas —ventana temporal, regiones, configuración de campaña—, así que el ROI experimental y el ROI del MMM miden cosas distintas, y la traducción exige añadir incertidumbre más allá del error estándar del experimento [12]. La brecha entre estimands está reconocida pero no resuelta formalmente.

Que esto funciona fuera del paper también está documentado: Lemonade describe un MMM bayesiano en producción validado contra A/B tests y holdouts de ventana deslizante, con las contribuciones predichas por canal coincidiendo con los tests [24].

:::note[Establecido]
Los geo-experimentos como medición causal del gasto publicitario [23]; que la calibración con evidencia experimental reduce sesgo y varianza en simulación [9][18].
:::

:::caution[En debate]
Cuál mecanismo de calibración es preferible: prior sobre ROAS, likelihood sobre la curva de saturación, o selección de modelos calibrada.
:::

:::tip[Problema abierto]
La traducción formal entre el estimand experimental (ventana corta, regiones concretas) y el estimand del MMM (efecto promedio de largo plazo) [12].
:::

### Lo que sigue roto: identificabilidad y carryover largo

Dew, Padilla y Shchetkina lo demuestran con teoría y simulación: efectos no lineales y efectos variables en el tiempo "a menudo no son identificables a partir de datos estándar de marketing mix". Patrones que sugieren saturación pueden surgir de modelos más simples con efectividad dinámica, y viceversa; el problema se agrava con variables autocorrelacionadas — exactamente lo que produce el adstock. Importa porque las dos lecturas implican presupuestos opuestos: si hay saturación conviene diversificar; si lo que cambió es la efectividad, no necesariamente. Su receta práctica: diseñar experimentos que manipulen el gasto estratégicamente para fijar la forma del modelo [20]. Mientras tanto, el catálogo de Chan y Perry (2017) sigue vigente —datos limitados, colinealidad, sesgo de selección, e incertidumbre de selección de modelo que rara vez se reporta [7]—; la desagregación geográfica mitiga pero no elimina [8].

El otro frente es el carryover de largo plazo: el adstock paramétrico clásico captura mal los efectos que se despliegan en horizontes largos (construcción de marca). Dos ataques recientes: los coeficientes dinámicos bayesianos del BTVC [19], y NNN (Google, 2025), un enfoque experimental con Transformers que sustituye los inputs escalares por embeddings —~8M de consultas de búsqueda embebidas con un modelo de lenguaje, más creatividades publicitarias—, usa atención sobre secuencias históricas largas con regularización L1 para sobrevivir al régimen de pocos datos, y modela las búsquedas como señal intermedia entre publicidad y ventas. Reporta mejoras considerables de poder predictivo y se posiciona como complemento del MMM causal, no como sustituto [21]. Queda, además, el reto meta: validar experimentalmente las recomendaciones de los propios paquetes open-source — Runge y Pauwels llegan a explorar agentes LLM para ese vetting [22].

:::note[Establecido]
El catálogo de sesgos y limitaciones de los datos agregados [7]; la no-identificabilidad saturación-vs-dinámica bajo autocorrelación [20].
:::

:::caution[En debate]
Si los enfoques neuronales pueden ofrecer algo más que poder predictivo — es decir, estimaciones causales utilizables para asignar presupuesto [21][22].
:::

:::tip[Problema abierto]
Medir el carryover de largo plazo y los efectos de marca dentro del MMM [6][19][21]; identificar la forma funcional sin experimentación adicional [20]; validar sistemáticamente las recomendaciones de los paquetes [22].
:::

## Por qué te importa si trabajas en esto

**Es el problema de inferencia causal aplicada más demandado del marketing post-privacidad.** Las encuestas lo devuelven al centro del stack de medición [4][5] y la barrera técnica colapsó con tres frameworks gratuitos y serios [10][14][17]. Saber elegir entre ellos —y entender el eje automatización vs. rigor [22]— ya es una competencia profesional concreta.

**Es el punto de encuentro de las dos culturas que ya manejas: modelado observacional y experimentación.** La calibración con geo-experimentos y lift tests [9][12][18][23] convierte al MMM en el libro mayor donde se consolidan los experimentos sueltos. Quien sabe diseñar el experimento *y* meterlo como prior tiene ventaja sobre quien solo hace una de las dos cosas.

**Sus fallos son los mismos que acechan a pricing y forecasting.** El sesgo de selección por targeting [7] es el gemelo de la endogeneidad en elasticidades de precio; la no-identificabilidad de formas funcionales [20] es la misma trampa que confundir saturación de demanda con cambio de régimen en un forecast. Estudiar MMM es estudiar, en un caso concreto y bien documentado, por qué "el modelo ajusta bien" no implica "el modelo decide bien" [6][20].

**Hay presupuestos reales colgando de las posteriores.** Jin et al. mostraron que la varianza de los estimadores cambia la mezcla óptima [6]; Meridian y PyMC-Marketing traen optimizadores de presupuesto integrados [10][17]. Quien no propaga la incertidumbre hasta la decisión está entregando una recomendación con precisión ilusoria.

## Preguntas dignas de tesis

**T1. Diseño óptimo de experimentos para identificar la *forma* del MMM, no solo el nivel del ROAS.**
*Qué se sabe:* los geo-experimentos miden bien el lift promedio de un canal [23]; la calibración estándar usa ese lift como prior de ROAS [9][12]; y Dew et al. demostraron que saturación y dinámica temporal son confundibles con datos observacionales, sugiriendo que experimentos que manipulan el gasto estratégicamente pueden fijar la forma del modelo [20]. *Dónde está el aporte:* formalizarlo como diseño experimental óptimo —qué perfiles de gasto (escalones, rampas, pulsos multi-nivel por geo) maximizan el poder para distinguir curvatura de dinámica bajo un presupuesto experimental dado— y conectarlo con el mecanismo de calibración: ¿prior sobre ROAS [9] o likelihood sobre la curva de saturación [18]? Nadie publica hoy una receta de diseño con garantías, y sería contrastable con los simuladores de los propios frameworks.

**T2. Transferencia formal entre estimands: del lift experimental (corto plazo, regional) al ROI del MMM (largo plazo, nacional).**
*Qué se sabe:* la documentación de Meridian reconoce que experimento y MMM miden estimands distintos y que la traducción requiere incertidumbre adicional, pero solo ofrece heurísticas [12]; Zhang et al. resuelven el "cómo inyectar", no el "cómo trasladar" [9]. *Dónde está el aporte:* un modelo de mapeo entre estimands —à la generalización/transporte en inferencia causal— que descomponga la brecha (ventana temporal, selección de geos, carryover no observado en la ventana del experimento [6][20]) y la convierta en un prior con varianza inflada de forma principiada, validado contra experimentos longitudinales repetidos.

**T3. Priors empíricos jerárquicos de ROAS por industria o categoría.**
*Qué se sabe:* la motivación original del enfoque bayesiano era reutilizar el conocimiento acumulado en modelos previos [6], y la jerarquía geo demostró que compartir fuerza estadística estrecha las posteriores [8]; pero ningún trabajo verificado en esta búsqueda construye sistemáticamente priors meta-analíticos de ROAS/adstock por vertical. *Dónde está el aporte:* un meta-análisis bayesiano (jerarquía entre marcas y categorías) que produzca priors por defecto empíricamente fundados para las herramientas open-source —hoy cada librería elige por convención—, evaluado por su capacidad de reducir el sesgo de ROAS contra experimentos held-out [9][23]. El interés práctico es directo: es la pieza que les falta a Meridian y PyMC-Marketing para que un anunciante pequeño sin experimentos propios calibre razonablemente [22].

## Fuentes

1. Apple (s.f., vigente a 2026). *User Privacy and Data Use*. Apple Developer — App Store. https://developer.apple.com/app-store/user-privacy-and-data-use/
2. Chavez, A. (2024, 22 de julio). *A new path for Privacy Sandbox on the web*. Blog de Privacy Sandbox (Google). https://privacysandbox.google.com/blog/privacy-sandbox-update
3. Chavez, A. (2025, 22 de abril). *Next steps for Privacy Sandbox and tracking protections in Chrome*. Privacy Sandbox (Google). https://privacysandbox.google.com/news/privacy-sandbox-next-steps
4. eMarketer (2025, 16 de julio). *FAQ: What marketers need to know about marketing mix modeling (MMM)*. https://www.emarketer.com/content/why-mmm-making-comeback
5. IAB (2025, 15 de diciembre). *Modernizing MMM Best Practices for Marketers*. Interactive Advertising Bureau. https://www.iab.com/guidelines/modernizing-mmm-best-practices-for-marketers/
6. Jin, Y., Wang, Y., Sun, Y., Chan, D., & Koehler, J. (2017). *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects*. Google Research. https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/
7. Chan, D., & Perry, M. (2017). *Challenges and Opportunities in Media Mix Modeling*. Google Research. https://research.google/pubs/challenges-and-opportunities-in-media-mix-modeling/ (PDF: https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/2d0395bc7d4d13ddedef54d744ba7748e8ba8dd1.pdf)
8. Sun, Y., Wang, Y., Jin, Y., Chan, D., & Koehler, J. (2017). *Geo-level Bayesian Hierarchical Media Mix Modeling*. Google Research. https://research.google/pubs/geo-level-bayesian-hierarchical-media-mix-modeling/
9. Zhang, Y., Wurm, M., Li, E., Wakim, A., Kelly, J., Price, B., & Liu, Y. (2024). *Media Mix Model Calibration With Bayesian Priors*. Google Research. https://research.google/pubs/media-mix-model-calibration-with-bayesian-priors/
10. Google — Meridian MMM Team (consultado 2026-06-12). Repositorio *google/meridian*. GitHub. https://github.com/google/meridian
11. Google (consultado 2026-06-12). *About Meridian*. Google for Developers — documentación de Meridian. https://developers.google.com/meridian/docs/basics/about-the-project
12. Google (consultado 2026-06-12). *ROI priors and calibration*. Documentación de Meridian. https://developers.google.com/meridian/docs/advanced-modeling/roi-priors-and-calibration
13. Google (archivado 2026-01-19). Repositorio *google/lightweight_mmm*. GitHub. https://github.com/google/lightweight_mmm
14. Meta Marketing Science (consultado 2026-06-12). Repositorio *facebookexperimental/Robyn*. GitHub. https://github.com/facebookexperimental/Robyn
15. CRAN (2025, 2 de julio). *Robyn: Semi-Automated Marketing Mix Modeling (MMM) from Meta Marketing Science*, versión 3.12.1. https://cran.r-project.org/web/packages/Robyn/index.html
16. Runge, J., Skokan, I., Zhou, G., & Pauwels, K. (2024, rev. 2025). *Packaging Up Media Mix Modeling: An Introduction to Robyn's Open-Source Approach*. arXiv:2403.14674. https://arxiv.org/abs/2403.14674
17. PyMC Labs (consultado 2026-06-12). Repositorio *pymc-labs/pymc-marketing*. GitHub. https://github.com/pymc-labs/pymc-marketing
18. PyMC-Marketing (consultado 2026-06-12). *Lift Test Calibration* (notebook de documentación oficial). https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_lift_test.html
19. Ng, E., Wang, Z., & Dai, A. (2021, rev. 2024). *Bayesian Time Varying Coefficient Model with Applications to Marketing Mix Modeling*. arXiv:2106.03322. https://arxiv.org/abs/2106.03322
20. Dew, R., Padilla, N., & Shchetkina, A. (2024). *Your MMM is Broken: Identification of Nonlinear and Time-varying Effects in Marketing Mix Models*. arXiv:2408.07678. https://arxiv.org/abs/2408.07678
21. Mulc, T., Anderson, M., Cubre, P., Zhang, H., Liu, I., & Kumar, S. (2025). *NNN: Next-Generation Neural Networks for Marketing Measurement*. arXiv:2504.06212. https://arxiv.org/abs/2504.06212
22. Runge, J., & Pauwels, K. (2026). *Open-Source Media and Marketing Mix Modeling: Practice-Oriented Overview, Challenges, Opportunities*. Customer Needs and Solutions. https://link.springer.com/article/10.1007/s40547-026-00161-4
23. Vaver, J., & Koehler, J. (2011). *Measuring Ad Effectiveness Using Geo Experiments*. Google Research. https://research.google/pubs/measuring-ad-effectiveness-using-geo-experiments/
24. Ravid, R. (2025). *Marketing Mix Modeling in Lemonade*. arXiv:2501.01276. https://arxiv.org/abs/2501.01276
25. Meta (consultado 2026-06-12). *Releases — facebookexperimental/Robyn*. GitHub. https://github.com/facebookexperimental/Robyn/releases
26. Google (2025, 29 de enero). *Meridian is now available to everyone*. The Keyword (blog oficial de Google). https://blog.google/products/ads-commerce/meridian-marketing-mix-model-open-to-everyone/
