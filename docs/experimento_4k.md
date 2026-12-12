# Qué aporta el texto a la segmentación de videojuegos

## Diseño y reproducción

La pregunta para un equipo de análisis de mercado es si leer descripciones y reseñas cambia los grupos de referencia de un producto. Partimos de los 4.365 juegos elegibles. Los 129 con menos de diez reseñas utilizables quedan fuera de **todos** los ajustes. El alcance es por tanto el catálogo seleccionado con suficiente texto en inglés. Los títulos menos visibles y las comunidades de otros idiomas pueden estar infrarrepresentados.

Desde la raíz del proyecto, ejecutar `python scripts/experimento_4k.py`. Se utilizaron Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1 y scikit-learn 1.10.0. El script lee las características y los indicadores 4K versionados, sin consultar las API. Guarda las asignaciones por appid y los resultados numéricos en [experimento_controlado](../modelos/4k/experimento_controlado/).

A y B comparten las mismas 86 columnas de metadatos, los mismos juegos y el mismo orden. Fijamos K-Means euclídeo con dos grupos para replicar la decisión de la fase inicial y aislar el cambio de representación. Cada ajuste usa diez inicializaciones y semilla 42. A_stats añade a A el porcentaje de reseñas positivas y la longitud media. A_texto añade únicamente los 50 componentes de reseñas y los 50 de descripción. B combina los cuatro bloques. En B cada bloque semántico tiene la misma varianza total que los metadatos, y las estadísticas de reseñas tienen una cuarta parte. B_mitad y B_doble multiplican las coordenadas semánticas por 0,5 y 2, respectivamente. Su contribución a la distancia cuadrática cambia por factores de 0,25 y 4.

Silhouette mide separación y cohesión en la geometría de cada modelo. Al cambiar las variables cambia también la distancia, por lo que su valor por sí solo resulta insuficiente para escoger una representación comercial. El ARI entre A y B mide concordancia corregida por azar sobre los mismos títulos. Un valor próximo a cero no demuestra independencia estadística. Para medir estabilidad repetimos cada ajuste en cinco submuestras comunes del 80 % sin reemplazo y comparamos sus etiquetas con las del ajuste completo en los juegos compartidos. Este ensayo mantiene fijo el preprocesamiento y evalúa únicamente la etapa de agrupamiento.

## Validación externa

SteamSpy proporciona intervalos estimados de propietarios. Usamos el orden de los intervalos, evitando interpretar sus puntos medios como ventas observadas. Para cada modelo contrastamos tres distribuciones entre los dos segmentos con Mann–Whitney bilateral, aproximación normal y corrección por empates. Analizamos el rango SteamSpy, la presencia de Metacritic como variable binaria y la puntuación entre los títulos puntuados. Ajustamos los seis valores p por Bonferroni. El delta de Cliff es la probabilidad de que un título del grupo 0 supere a uno del grupo 1 menos la probabilidad inversa. Para presencia equivale a la diferencia de cobertura. Los identificadores de grupo son locales a cada ajuste.

Entre los 4.236 juegos, SteamSpy cubre ambos grupos completos. La diferencia de rangos tiene |delta| de 0,319 en A y 0,402 en B (ambos p ajustados < 0,001). B separa más los rangos observados en esta muestra. La comparación de tamaños de efecto es descriptiva y no permite inferir una mejora predictiva ni atribuir ventas al contenido de las reseñas.

Sólo 742 títulos (17,5 %) tienen puntuación. En A la cobertura es 308/2.369 frente a 434/1.867 (13,0 % y 23,2 %). Entre los puntuados, las medianas son 79,5 y 74, con delta 0,321 y p ajustado < 0,001. En B la cobertura es 599/2.204 frente a 143/2.032 (27,2 % y 7,0 %). La brecha de cobertura de 20,1 puntos es mayor que en A y ambas son significativas (p ajustado < 0,001). En cambio, entre los puntuados de B las medianas son 77 y 75, con delta 0,077 y p ajustado 0,925. La evidencia de separación por crítica es débil para B. Extrapolar esas notas a los juegos sin crítica requeriría justificar cómo se seleccionan los títulos reseñados. Además, los contrastes tratan los juegos como observaciones independientes, supuesto que pueden debilitar las franquicias.

## Aportación del texto y sensibilidad

Al reajustar A sobre los mismos juegos, el ARI A–B queda en 0,0051. Añadir sólo los componentes textuales a A ya cambia sustancialmente la partición (ARI 0,034 respecto a A). Añadir sólo las estadísticas también la cambia (0,162). Frente a B, A_texto alcanza un ARI de 0,478 y A_stats de 0,250. El vocabulario aporta estructura más allá del tono y la longitud de las reseñas, aunque el resultado completo depende de ambos.

A tiene mayor Silhouette que B (0,113 frente a 0,055). Ambos ajustes son relativamente reproducibles al remuestrear, con ARI medio de 0,970 y 0,951. Un ajuste puede reproducirse aunque los grupos se solapen. Al reducir a la mitad o duplicar el peso textual, el ARI frente a B baja a 0,394 y 0,346. Con medio peso, una submuestra alcanza sólo 0,635 de estabilidad. Por tanto, las etiquetas concretas dependen de la importancia que la organización asigne a las semejanzas textuales.

Como alternativa sin fijar k, HDBSCAN sobre B con distancia euclídea, tamaño mínimo 50 y diez vecinos mínimos encuentra grupos de 122 y 120 juegos. Clasifica los otros 3.994 (94,3 %) como ruido. Esta configuración podría aislar nichos densos, pero ofrece cobertura insuficiente para segmentar el catálogo completo. Se ensayó una configuración exploratoria y queda abierta la sensibilidad a esos parámetros.

## Decisión de mercado con Left 4 Dead 2

Un analista que prepara un estudio de posicionamiento puede seleccionar los cinco títulos más próximos dentro del segmento del juego objetivo (appid 550). Con metadatos, la lista incluye The Evil Within, METAL SLUG 3 y Quake II. Al incorporar texto, esos tres puestos pasan a Killing Floor, ORION: Prelude y Counter-Strike: Condition Zero. Ambas listas conservan Left 4 Dead y Dead Island Definitive Edition. El primer título es de la misma saga, por lo que conviene distinguirlo al estudiar competencia externa.

Para un estudio centrado en la experiencia cooperativa, el cambio concreto sería incorporar Killing Floor a la revisión de fichas, modos y mensajes comerciales. La lista de B también incluye Counter-Strike, lo que ilustra por qué un analista debe comprobar el tipo de experiencia antes de aceptar un competidor. Dos coincidencias entre cinco miden el cambio de candidatos. Para medir acierto comercial harían falta etiquetas independientes de comparabilidad o datos de sustitución entre productos.

## Registro de cambios respecto a la comparación inicial

- La comparación archivada filtraba etiquetas de A tras el entrenamiento. El experimento de cierre vuelve a ajustar A y B y conserva las asignaciones comunes para auditoría.
- Se incorporaron dos ablaciones, dos cambios de peso textual, cinco submuestras por ajuste y una alternativa de densidad con recuento explícito de ruido.
- Se corrigió la interpretación de ortogonalidad del resumen inicial. La memoria distingue separación interna, estabilidad y concordancia entre representaciones.
- La validación descriptiva se amplió con contrastes ajustados, tamaños de efecto y denominadores de cobertura por segmento.
- Se añadió una decisión de selección de competidores con títulos reales y resultados verificables. El registro toma como referencia los resultados iniciales conservados en el repositorio.
