# Plan de Instrucciones: Experimentos 2D (sin LLM)

> **Regla del curso:** todo el código de los experimentos, análisis y figuras debe escribirse a mano. Este documento es una **guía metodológica y checklist** con las ecuaciones, controles y pasos que debes implementar y verificar por tu cuenta.

---

## 1. Objetivo científico

Evaluar la **estabilidad e identificabilidad** del método de Dai et al. (2023) en 2D.

- **Qué afirma el artículo:** una red DenseED (CEDNN) puede estimar una métrica riemanniana $g(x)$ cuyas geodésicas sigan los campos de direcciones de DWI, permitiendo luego comparar la geometría de distintos cerebros.
- **Qué queremos comprobar:** si dos entrenamientos sobre el **mismo cerebro** que solo difieren en la **semilla aleatoria de inicialización** alcanzan residuos geodésicos muy bajos pero producen métricas $g$ significativamente distintas —y si esas diferencias se reflejan también en las trayectorias geodésicas y frente a un segundo sujeto $B$.

---

## 2. Entorno y flujo de trabajo (Local + Google Colab)

Como **no dispones de GPU local**, dividimos el flujo de trabajo en dos partes:

1. **En tu ordenador (CPU local):**
   - Auditar el repositorio 2D original de Dai et al.
   - Escribir y depurar tus scripts Python (`.py`).
   - Ejecutar los **tests unitarios y analíticos** (Bloque 1), el análisis de distancias ya guardadas, el disparo geodésico 2D (Bloque 3) y la generación de figuras.
2. **En Google Colab (GPU cuando haya disponible —T4/L4/A100— o CPU de Colab como respaldo):**
   - Ejecutar todos los **entrenamientos de la red neuronal** (Bloque 2 y Bloque 4).
   - **Buenas prácticas en Colab para no perder resultados:**
     - Monta tu Google Drive (`drive.mount('/content/drive')`) al inicio del notebook y guarda ahí los pesos, los campos $g$ (`.npz` o `.pt`), los logs de residuo (`.csv`) y la configuración (`.json`) en cada checkpoint.
     - Registra en cada ejecución qué dispositivo se usó (`torch.cuda.get_device_name(0)` o `CPU`), la versión de PyTorch y las semillas fijadas.
     - Mantén tu código en archivos `.py` limpios (subidos a Drive o clonados) e impórtalos desde el notebook de Colab, para que sea fácil reproducir y auditar.

---

## 3. Estructura sugerida dentro de `experimentos sin llm/`

- `dai_repo_2d/` — copia intacta del repositorio oficial 2D de Dai et al. (`aarentai/Metric-Cnn-2D-IPMI`).
- `dai_2d_core.py` — réplica limpia en PyTorch + NumPy puros de `DenseED`, `lin2mat_2d`, `matrix_exp_2d_safe`, `covariant_derivative_2d` y lectura `.nhdr`/`.raw` (3.063 píxeles exactos en HCP `100610`, sin depender de `SimpleITK`, `scikit-image`, `lazy_import` ni `numba`).
- `01_distancias.py` — funciones de distancia (log-euclídea sin escala y Ebin 2D) + tests analíticos.
- `02_entrenar_semillas.py` — entrenamiento controlado de $A_0, A_1$ (y semillas extra) guardando checkpoints y residuos.
- `03_geodesicas.py` — integrador geodésico 2D (RK4) y comparación de trayectorias entre $A_0$ y $A_1$.
- `04_sujeto_B.py` — comparación $A_0, A_1, B_0, B_1$ y matriz $4 \times 4$ sobre $M = M_A \cap M_B$ (soporta deformación angular controlada sobre HCP `100610`, `--dai-pair cos sin`, o dos sujetos reales `.npz`).
- `Experimentos_2D_GDA.ipynb` — notebook completo listo para Google Colab con generación de figuras PDF/PNG para `report.tex`.
- `outputs/` — resultados descargados de Colab (CSVs, campos `.npz`, figuras `.png`/`.pdf`).

---

## 4. Bloque 0 — Preparación y auditoría del código 2D de Dai et al.

Antes de escribir tus scripts, clona el repositorio 2D oficial de Dai et al. (`aarentai` en GitHub) en `experimentos sin llm/dai_repo/` y responde por escrito estas 5 preguntas leyendo su código:

- [ ] **Datos de entrada:** ¿Qué dimensiones tienen el campo de direcciones $v$ y la máscara binaria $M$ del corte 2D (HCP 100610)? ¿En qué formato vienen?
- [ ] **Parametrización de $g(x)$ en 2D:** ¿Cómo transforma la red los canales de salida en una matriz $2\times 2$ simétrica definida positiva (SPD)? (Por ejemplo, $R\Lambda R^\top$ con $\lambda_i = e^{\mu_i}$ y ángulo $\theta$, o Cholesky; comprobar también si la red predice $g$ o $g^{-1}$).
- [ ] **Pérdida geodésica:** ¿Cómo calcula el código las derivadas espaciales (diferencias finitas centrales, paso de rejilla, bordes excluidos), los símbolos de Christoffel $\Gamma^k_{ij}$ y el término tangencial $\sigma_i$ (producto interno euclídeo o con $g$)?
- [ ] **Fuentes de aleatoriedad:** ¿Hay `Dropout`, `BatchNorm` o solo inicialización aleatoria de pesos? Identifica todas las semillas que debes fijar (`random`, `numpy`, `torch`, `torch.cuda`).
- [ ] **Receta de entrenamiento:** ¿Qué arquitectura, optimizador (ej. `Adadelta`), *learning rate* y número de actualizaciones usa por defecto?

---

## 5. Bloque 1 — Distancias entre métricas 2D y tests analíticos (`01_distancias.py`)

> **Dónde se ejecuta:** CPU local.

### 5.1. Fórmulas que debes implementar

Dado un conjunto de píxeles válidos $M$ (máscara binaria) y dos campos de matrices SPD $2\times 2$, $g(x)$ y $h(x)$:

1. **Logaritmo matricial de una SPD $2\times 2$:**
   Descompón $g(x) = Q \operatorname{diag}(\lambda_1, \lambda_2) Q^\top$ (con `eigh` para matrices simétricas, verificando $\lambda_i > 0$), entonces:
   $$\log g(x) = Q \operatorname{diag}(\ln \lambda_1, \ln \lambda_2) Q^\top.$$

2. **Distancia log-euclídea ajustada por un único factor de escala global:**
   $$D_{\text{LE}}(g, h) = \min_{a \in \mathbb{R}} \left( \frac{1}{|M|} \sum_{x \in M} \left\| \log g(x) - \log h(x) - a I_2 \right\|_F^2 \right)^{1/2}.$$
   *Pista analítica:* derivando respecto a $a$ e igualando a cero, en dimensión $n=2$ (donde $\|I_2\|_F^2 = 2$) el óptimo cerrado es:
   $$a^* = \frac{1}{2|M|} \sum_{x \in M} \operatorname{tr}\!\bigl(\log g(x) - \log h(x)\bigr).$$
   Recuerda que escalar toda la métrica por una constante global $c > 0$ ($g \mapsto c g$, es decir $\log g \mapsto \log g + (\ln c) I$) **no cambia las geodésicas**.

3. **Distancia de Ebin (normalizada por área riemanniana en 2D):**
   - Calcula el área riemanniana $V_g = \sum_{x \in M} \sqrt{\det g(x)}\,\Delta A$ (si el espaciado físico es constante, $\Delta A = \Delta x \Delta y$).
   - Normaliza con un único factor global por campo: $\hat{g} = g / V_g$ (y análogamente $\hat{h} = h / V_h$).
   - Implementa la integral discreta sobre $M$ de la distancia puntual de Ebin $d_{\text{Ebin}}(\hat{g}(x), \hat{h}(x))$ entre dos métricas SPD en dimensión $n=2$. Guarda también la versión sin normalizar para comparar.

4. **Cociente de longitudes para un mismo vector observado $v(x)$:**
   Tras ajustar por la escala global $e^{a^*}$, para cada $x \in M$ calcula $\|v(x)\|_{g} = \sqrt{v(x)^\top g(x) v(x)}$ y $\|v(x)\|_{h}$, y reporta la **mediana** y el **percentil 90** de $\max(\|v\|_g/\|v\|_h,\; \|v\|_h/\|v\|_g)$.

### 5.2. Tests unitarios obligatorios antes de pasar al Bloque 2

- [ ] **Identidad:** $D(g, g) = 0$ (hasta precisión numérica) tanto en log-euclídea como en Ebin.
- [ ] **Invarianza a escala global:** $D(g, 4g) = 0$ tras la normalización de escala.
- [ ] **Contraejemplo analítico:** para $g_a = \operatorname{diag}(e^a, e^{-a})$ constante en toda la malla ($\det g_a = 1$, mismas geodésicas rectilíneas que $I_2$), comprobar que $D_{\text{LE}}(g_a, I_2) = \sqrt{2}\,|a|$.

---

## 6. Bloque 2 — Fase 1: Variabilidad entre inicializaciones (`02_entrenar_semillas.py`)

> **Dónde se ejecuta:** Google Colab (con GPU si está disponible; guardar resultados en Google Drive).

### 6.1. Protocolo controlado

- **Variables fijas:** mismo campo de direcciones $v$, misma máscara $M$, misma arquitectura DenseED 2D, mismo optimizador, mismo *learning rate* y mismo número de actualizaciones (ej. 1.001 pasos, más una prueba opcional más larga de 3.000–5.000 pasos para comprobar si la distancia converge o persiste).
- **Única variable que cambia:** la semilla de inicialización (`seed = 0` para $A_0$, `seed = 1` para $A_1$; si el tiempo en Colab lo permite, ampliar a 5–10 semillas).

### 6.2. Controles y salidas a registrar

- [ ] **Control de inferencia determinista:** evaluar dos veces la misma red ya entrenada sobre la misma entrada y verificar que $\max_x \|\log g^{(1)}(x) - \log g^{(2)}(x)\|_F = 0$.
- [ ] **Control de reproducibilidad de entrenamiento:** repetir al menos un entrenamiento con la misma semilla y comprobar si reproduce el mismo resultado (o documentar la pequeña discrepancia si el backend GPU no es 100% determinista).
- [ ] **Residuo geodésico relativo:** dividir el residuo cuadrático medio de cada paso por el residuo obtenido al evaluar la métrica identidad $I_2$ sobre la misma máscara.
- [ ] **Checkpoints:** guardar en Drive el residuo relativo y el campo $g(x)$ en pasos prefijados (por ejemplo: `0, 20, 50, 100, 250, 500, 750, 1000`).
- [ ] **Figuras (hechas por ti en local con `matplotlib`):**
  1. Panel izquierdo: residuo relativo vs. actualizaciones (eje Y en escala logarítmica) para $A_0$ y $A_1$.
  2. Panel derecho: distancia $D(A_0, A_1)$ (log-euclídea sin escala y Ebin) vs. actualizaciones.
  3. Mapa espacial 2D de la discrepancia local $\|\log g_{A_0}(x) - \log g_{A_1}(x) - a^* I\|_F$ sobre la máscara.

---

## 7. Bloque 3 — Fase 2: ¿Predicen las mismas trayectorias? (`03_geodesicas.py`)

> **Dónde se ejecuta:** CPU local (con los campos $g_{A_0}$ y $g_{A_1}$ descargados de Colab).

### 7.1. Implementación del disparo geodésico (*geodesic shooting*)

1. A partir de $g(x)$ en la rejilla 2D, calcula sus derivadas espaciales $\partial_1 g, \partial_2 g$ (diferencias finitas centrales) y los **símbolos de Christoffel**:
   $$\Gamma^k_{ij} = \frac{1}{2} \sum_{l=1}^2 g^{kl}\left(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij}\right).$$
2. Integra el sistema de EDO de primer orden para $(x(t), u(t))$ con Runge-Kutta de orden 4 (RK4), interpolando bilinealmente $\Gamma^k_{ij}(x)$ en puntos fuera de la rejilla:
   $$\dot{x}^k = u^k, \qquad \dot{u}^k = -\sum_{i,j=1}^2 \Gamma^k_{ij}(x)\,u^i u^j.$$
3. **Test previo de tu integrador:** sobre la métrica constante $g_a = \operatorname{diag}(e^a, e^{-a})$, comprueba que $\Gamma^k_{ij} = 0$ y que las trayectorias son líneas rectas exactas.

### 7.2. Comparación entre $A_0$ y $A_1$

- [ ] Fija un conjunto de puntos iniciales $x_0 \in M$ bien dentro de la máscara.
- [ ] Lanza geodésicas en $A_0$ y $A_1$ desde los mismos $x_0$ con:
  - la dirección observada $v(x_0)$, y
  - perturbaciones angulares simétricas (ej. $\pm 5^\circ, \pm 15^\circ, \pm 30^\circ$).
- [ ] Aplica exactamente la misma regla de parada (longitud máxima o salida de la máscara $M$) y **verifica convergencia numérica** repitiendo con paso $\Delta t / 2$.
- [ ] Re-muestrea cada curva por longitud de arco euclídea y mide:
  - separación simétrica media/máxima entre la geodésica de $A_0$ y la de $A_1$,
  - distancia entre extremos,
  - alineación respecto a la curva integral del campo observado $v$.

---

## 8. Bloque 4 — Fase 3: Mismo sujeto vs. sujeto distinto ($A_0, A_1, B_0, B_1$) (`04_sujeto_B.py`)

> **Dónde se ejecuta:** preparación de datos en local/Colab; entrenamiento de $B_0, B_1$ en **Google Colab**; matriz de distancias y figuras en local.

- [ ] Obtener un segundo campo 2D de un sujeto $B$ en la **misma rejilla y orientación anatómica** que $A$, conservando $M_A$, $M_B$ y la intersección común $M = M_A \cap M_B$ (reportar el porcentaje de cobertura).
- [ ] Entrenar $B_0$ y $B_1$ en Colab con exactamente los mismos hiperparámetros, arquitectura y semillas que $A_0$ y $A_1$.
- [ ] **Recalcular todas las distancias sobre el mismo dominio $M = M_A \cap M_B$** (incluyendo $D(A_0, A_1)$) para los 6 pares posibles.
- [ ] Construir la matriz $4\times 4$ de distancias y evaluar el criterio de separación:
  $$\max\bigl\{D(A_0, A_1),\; D(B_0, B_1)\bigr\} \stackrel{?}{<} \min_{i,j \in \{0,1\}} D(A_i, B_j).$$
- [ ] Interpretar el resultado con cautela: dos sujetos constituyen un contraste descriptivo, no una estadística poblacional.
