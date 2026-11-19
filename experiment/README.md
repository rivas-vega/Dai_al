# Dos ajustes del mismo corte cerebral

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rivas-vega/Dai_al/blob/main/experiment/metric_repeatability.ipynb) · [Cuaderno con las salidas de la ejecución](metric_repeatability.ipynb) · [Datos por iteración de evaluación](results/distances.csv)

Dos inicializaciones de DenseED se entrenaron sobre el mismo campo de orientaciones del sujeto HCP 100610. Tras 1.001 actualizaciones, la distancia log-euclídea entre los dos campos métricos fue **0,986904**, o **0,874395** al retirar la escala global. Al repetir la inferencia con el mismo estado interno, la diferencia máxima entre los logaritmos de las métricas fue **0** para ambas semillas.

![Residuo de los dos ajustes, distancia entre las métricas a lo largo del entrenamiento y mapa final de discrepancia](results/repeatability.png)

La curva de la izquierda mide el residuo cuadrático geodésico de cada ajuste respecto al de la métrica identidad. En el centro se comparan los dos campos métricos, antes y después de retirar una escala global. A la derecha, cada píxel muestra su discrepancia final tras esa corrección. El exterior de la máscara está en blanco.

| Actualizaciones | Residuo A0 / identidad | Residuo A1 / identidad | Distancia sin escala global | Factor mediano de longitud |
|---:|---:|---:|---:|---:|
| 20 | 0,584716 | 0,585164 | 1,042713 | 1,2061 |
| 250 | 0,000951 | 0,000526 | 0,873179 | 1,1803 |
| 500 | 0,0000874 | 0,0001060 | 0,874634 | 1,1800 |
| 1.001 | 0,00000134 | 0,00000237 | 0,874395 | 1,1807 |

## Cómo se calcula la distancia

La red devuelve tres entradas independientes de una matriz simétrica $S(x)$ por píxel. La métrica es $g(x)=\exp S(x)$, de modo que su logaritmo matricial se obtiene directamente de la salida. Sean $S_0$ y $S_1$ las salidas de ambos ajustes y $H(x)=S_0(x)-S_1(x)$. En la misma base, la distancia **sin corrección** es la raíz del promedio de $\|H(x)\|_F^2$ sobre los 3.063 píxeles de la máscara $M$. La entrada fuera de la diagonal se cuenta dos veces en el cuadrado de la norma.

Al multiplicar una métrica por una constante positiva se conservan sus geodésicas. Para descontar esa ambigüedad ajustamos un único escalar para todo el corte. En dimensión dos, el minimizador y la distancia corregida son

$$
a^*=\frac{1}{2|M|}\sum_{x\in M}\operatorname{tr} H(x),\qquad
D=\left(\frac{1}{|M|}\sum_{x\in M}\|H(x)-a^* I\|_F^2\right)^{1/2}.
$$

El mapa muestra $\|H(x)-a^*I\|_F$. Esta distancia depende de la correspondencia espacial y de la base de coordenadas. El número 0,874395 está en unidades logarítmicas. Para interpretarlo físicamente, en cada píxel medimos el mismo vector de difusión $v$ bajo $g_0$ y $e^{a^*}g_1$ mediante $\sqrt{v^\top g v}$. Tomando la longitud mayor dividida por la menor, la mediana fue **1,180729** y el percentil 90 **1,527863**. Son longitudes **locales** de vectores del campo.

## Ejecución

- Corte humano público de la implementación 2D de Dai et al. Mismo campo, máscara, optimizador, presupuesto y arquitectura. Semillas 0 y 1, inicialización independiente.
- Google Colab, NVIDIA L4, PyTorch 2.14.1+cu130. Dos ajustes de 1.001 pasos con Adadelta y tasa inicial 0,01. Tiempo registrado dentro del bucle de cada ajuste: 22,5 s y 19,6 s.
- Se conservaron la escala de entrada del entrenamiento y las estadísticas de lote de la inferencia publicada. Se restauran los buffers después de los controles intermedios. El residuo se evalúa con el campo exportado y con los vectores a su escala original.
- El CSV del repositorio recoge las cifras impresas en el cuaderno. Al ejecutar todas las celdas se descarga un ZIP con el historial completo, el CSV de evaluación a precisión de cálculo, los logaritmos de las dos métricas en la máscara, los parámetros de la ejecución y ambos gráficos.

[Datos, red y scripts originales de Dai et al.](https://github.com/aarentai/Metric-Cnn-2D-IPMI/tree/26b5c26192e42730c1d1a35d396033049a8dea67) · [Artículo](https://arxiv.org/abs/2203.06122) · [Matriz de distancias de la ejecución](results/distance_matrix.png)

## Añadir un tercer punto

La ejecución guardada contiene un individuo. Para incorporar un segundo corte humano, el parámetro `SECOND_NPZ` admite su campo de orientaciones y máscara ya registrados al corte de referencia, con las componentes vectoriales expresadas en la misma base. El cuaderno documenta el formato, entrena B0 con la semilla de A0 y calcula las tres distancias sobre **una única máscara común**. Al cambiar la máscara se recalcula también A0–A1.

El par del mismo sujeto es el más próximo en el triplete si $D(A0,A1)<\min\{D(A0,B0),D(A1,B0)\}$. El resultado se imprime junto a la matriz. La capacidad de discriminar individuos se estimaría con más sujetos, adquisiciones y semillas.
