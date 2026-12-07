"""
03_geodesicas.py
----------------
Bloque 3 (Fase 2): Disparo geodésico 2D (geodesic shooting) y comparación de
trayectorias entre las dos métricas aprendidas A0 y A1.

Responde a la pregunta clave de la Fase 2:
  "Aunque los tensores g_A0 y g_A1 difieran mucho entre sí, ¿predicen las mismas
   geodésicas desde los mismos puntos semilla y direcciones iniciales (observadas
   y perturbadas angularmente)?"

Se ejecuta en CPU local (solo requiere numpy y matplotlib; NO necesita GPU ni SimpleITK).

Ejemplos de uso:
  1) Ejecutar primero los tests analíticos de verificación del integrador RK4:
        python3 03_geodesicas.py --test

  2) Comparar trayectorias de A0 y A1 tras descargar los resultados de Colab:
        python3 03_geodesicas.py \
            --campo-a0 outputs/fase1_100610/campo_seed0_step01000.npz \
            --campo-a1 outputs/fase1_100610/campo_seed1_step01000.npz \
            --vector-nhdr dai_repo_2d/Brains/100610/100610_vector_field.nhdr \
            --output-dir outputs/fase2_100610
"""

import argparse
import csv
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 1. Símbolos de Christoffel 2D (misma convención de ejes que Dai et al.)
# ---------------------------------------------------------------------------
def simbolos_christoffel_2d(g: np.ndarray) -> np.ndarray:
    """
    Calcula los símbolos de Christoffel Gamma^k_{ij} en toda la rejilla 2D.

    Convención (idéntica a dai_repo_2d/Packages/util/riemann.py):
      - Eje 0 (fila)    -> coordenada x^0 (derivada d_0 = np.gradient(..., axis=0))
      - Eje 1 (columna) -> coordenada x^1 (derivada d_1 = np.gradient(..., axis=1))
      - g tiene forma (H, W, 2, 2).

    Fórmula:
        Gamma^k_{ij} = 0.5 * sum_l g^{kl} * (d_i g_{jl} + d_j g_{il} - d_l g_{ij})

    Devuelve:
        Gamma de forma (H, W, 2, 2, 2), indexado como Gamma[fila, col, k, i, j].
    """
    g = np.asarray(g, dtype=np.float64)
    g_inv = np.linalg.inv(g)  # (H, W, 2, 2)

    # Derivadas espaciales centrales de orden 2 con paso de rejilla unitario (1 píxel)
    dg_0 = np.gradient(g, axis=0)  # d/dx^0 de g_{ij} -> (H, W, 2, 2)
    dg_1 = np.gradient(g, axis=1)  # d/dx^1 de g_{ij} -> (H, W, 2, 2)

    # Apilamos dg en un tensor (H, W, 2, 2, 2) donde dg[..., a, b, c] = d_a g_{bc}
    dg = np.stack([dg_0, dg_1], axis=2)

    # Construimos el paréntesis: T_{ijl} = d_i g_{jl} + d_j g_{il} - d_l g_{ij}
    # Con índices (H, W, i, j, l):
    #   dg[..., i, j, l] + dg[..., j, i, l] - dg[..., l, i, j]
    T = (
        dg
        + np.swapaxes(dg, 2, 3)
        - np.transpose(dg, (0, 1, 3, 4, 2))
    )

    # Contraemos con 0.5 * g^{kl} para obtener Gamma[..., k, i, j]
    Gamma = 0.5 * np.einsum("...kl,...ijl->...kij", g_inv, T)
    return Gamma


# ---------------------------------------------------------------------------
# 2. Interpolación bilineal en coordenadas continuas (x0, x1)
# ---------------------------------------------------------------------------
def interpolar_bilineal(campo: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """
    Evalúa un campo 2D `campo` de forma (H, W, ...) en una posición continua
    pos = (x0, x1) mediante interpolación bilineal entre los 4 vecinos enteros.
    """
    H, W = campo.shape[:2]
    r, c = float(pos[0]), float(pos[1])

    # Índice de la esquina superior-izquierda
    r0 = int(np.floor(r))
    c0 = int(np.floor(c))
    r1 = min(max(r0 + 1, 0), H - 1)
    c1 = min(max(c0 + 1, 0), W - 1)
    r0 = min(max(r0, 0), H - 1)
    c0 = min(max(c0, 0), W - 1)

    dr = r - np.floor(r)
    dc = c - np.floor(c)

    val = (
        (1.0 - dr) * (1.0 - dc) * campo[r0, c0]
        + (1.0 - dr) * dc * campo[r0, c1]
        + dr * (1.0 - dc) * campo[r1, c0]
        + dr * dc * campo[r1, c1]
    )
    return val


def dentro_de_mascara(mask: np.ndarray, pos: np.ndarray) -> bool:
    """
    Comprueba si la posición continua (r, c) sigue dentro del interior de `mask`
    (con 1 píxel de margen respecto al borde de la imagen para interpolar).
    """
    H, W = mask.shape
    r, c = float(pos[0]), float(pos[1])
    if r < 1.0 or r >= H - 2.0 or c < 1.0 or c >= W - 2.0:
        return False
    return bool(mask[int(round(r)), int(round(c))])


# ---------------------------------------------------------------------------
# 3. Integrador RK4 para la ecuación geodésica y para curvas integrales
# ---------------------------------------------------------------------------
def _aceleracion_geodesica(Gamma: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """
    Calcula a^k = -sum_{i,j} Gamma^k_{ij}(pos) * vel^i * vel^j.
    """
    G_loc = interpolar_bilineal(Gamma, pos)  # (2, 2, 2)
    return -np.einsum("kij,i,j->k", G_loc, vel, vel)


def disparar_geodesica(
    Gamma: np.ndarray,
    mask: np.ndarray,
    x0: np.ndarray,
    u0: np.ndarray,
    dt: float = 0.25,
    max_pasos: int = 400,
    max_longitud: float = 35.0,
):
    """
    Integra la ecuación geodésica con Runge-Kutta de orden 4 (RK4):
        dx/dt = u
        du/dt = -Gamma(x)[u, u]

    Se detiene cuando:
      - la longitud euclídea recorrida supera `max_longitud`,
      - la curva sale de `mask`,
      - se alcanza `max_pasos` o aparece un valor no finito.
    """
    pos = np.asarray(x0, dtype=np.float64).copy()
    vel = np.asarray(u0, dtype=np.float64).copy()
    norm_u = np.linalg.norm(vel)
    if norm_u == 0:
        return pos[None, :], "velocidad_nula"
    vel = vel / norm_u  # velocidad inicial unitaria

    trayectoria = [pos.copy()]
    longitud = 0.0
    razon = "max_pasos"

    for _ in range(max_pasos):
        if not dentro_de_mascara(mask, pos):
            razon = "borde_mascara"
            break

        # 4 etapas de RK4
        k1_x = vel
        k1_u = _aceleracion_geodesica(Gamma, pos, vel)

        p2 = pos + 0.5 * dt * k1_x
        u2 = vel + 0.5 * dt * k1_u
        if not dentro_de_mascara(mask, p2):
            razon = "borde_mascara"
            break
        k2_x = u2
        k2_u = _aceleracion_geodesica(Gamma, p2, u2)

        p3 = pos + 0.5 * dt * k2_x
        u3 = vel + 0.5 * dt * k2_u
        if not dentro_de_mascara(mask, p3):
            razon = "borde_mascara"
            break
        k3_x = u3
        k3_u = _aceleracion_geodesica(Gamma, p3, u3)

        p4 = pos + dt * k3_x
        u4 = vel + dt * k3_u
        if not dentro_de_mascara(mask, p4):
            razon = "borde_mascara"
            break
        k4_x = u4
        k4_u = _aceleracion_geodesica(Gamma, p4, u4)

        pos_nuevo = pos + (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
        vel_nuevo = vel + (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)

        if not (np.all(np.isfinite(pos_nuevo)) and np.all(np.isfinite(vel_nuevo))):
            razon = "no_finito"
            break

        paso = float(np.linalg.norm(pos_nuevo - pos))
        if paso > 5.0 * dt:  # explosión numérica (curvatura extrema en el borde)
            razon = "inestable"
            break

        if longitud + paso >= max_longitud and paso > 0:
            # Recortamos linealmente el último paso para terminar exactamente en max_longitud
            frac = (max_longitud - longitud) / paso
            pos_final = pos + frac * (pos_nuevo - pos)
            trayectoria.append(pos_final)
            razon = "longitud"
            break

        pos, vel = pos_nuevo, vel_nuevo
        longitud += paso
        trayectoria.append(pos.copy())

    return np.array(trayectoria, dtype=np.float64), razon


def integrar_curva_integral(
    v_field: np.ndarray,
    mask: np.ndarray,
    x0: np.ndarray,
    u0: np.ndarray,
    dt: float = 0.25,
    max_pasos: int = 400,
    max_longitud: float = 35.0,
):
    """
    Integra la curva integral de referencia dx/dt = +/- v(x)/||v(x)|| usando RK4.
    Como en DWI v y -v representan la misma orientación, en cada evaluación
    alineamos el signo de v(x) con la dirección previa para evitar giros de 180°.
    """
    def dir_alineada(pos, dir_ref):
        v_loc = interpolar_bilineal(v_field, pos)
        nrm = np.linalg.norm(v_loc)
        if nrm < 1e-12:
            return np.zeros(2)
        v_unit = v_loc / nrm
        if np.dot(v_unit, dir_ref) < 0:
            v_unit = -v_unit
        return v_unit

    pos = np.asarray(x0, dtype=np.float64).copy()
    dir_actual = np.asarray(u0, dtype=np.float64).copy()
    dir_actual = dir_actual / max(np.linalg.norm(dir_actual), 1e-12)

    trayectoria = [pos.copy()]
    longitud = 0.0

    for _ in range(max_pasos):
        if not dentro_de_mascara(mask, pos):
            break
        k1 = dir_alineada(pos, dir_actual)
        if np.linalg.norm(k1) == 0:
            break
        k2 = dir_alineada(pos + 0.5 * dt * k1, k1)
        k3 = dir_alineada(pos + 0.5 * dt * k2, k2)
        k4 = dir_alineada(pos + dt * k3, k3)

        step_vec = (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        paso = float(np.linalg.norm(step_vec))
        if paso < 1e-12:
            break
        pos = pos + step_vec
        dir_actual = step_vec / paso
        longitud += paso
        trayectoria.append(pos.copy())
        if longitud >= max_longitud:
            break

    return np.array(trayectoria, dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Métricas de comparación entre dos curvas
# ---------------------------------------------------------------------------
def rotar_vector(u: np.ndarray, grados: float) -> np.ndarray:
    """Rota un vector 2D un ángulo dado en grados."""
    rad = np.deg2rad(grados)
    c, s = np.cos(rad), np.sin(rad)
    R = np.array([[c, -s], [s, c]])
    return R @ u


def remuestrear_curva(curva: np.ndarray, n_puntos: int = 100) -> np.ndarray:
    """Re-muestrea una curva 2D uniformemente por longitud de arco euclídea."""
    if len(curva) < 2:
        return np.repeat(curva[:1], n_puntos, axis=0)
    diffs = np.diff(curva, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    total = s[-1]
    if total < 1e-12:
        return np.repeat(curva[:1], n_puntos, axis=0)
    s_nuevo = np.linspace(0.0, total, n_puntos)
    x0_new = np.interp(s_nuevo, s, curva[:, 0])
    x1_new = np.interp(s_nuevo, s, curva[:, 1])
    return np.stack([x0_new, x1_new], axis=1)


def distancia_simetrica_curvas(c1: np.ndarray, c2: np.ndarray) -> float:
    """
    Separación simétrica media entre dos curvas 2D (re-muestreadas por longitud
    de arco): promedio de la distancia media de c1 a c2 y de c2 a c1.
    """
    p1 = remuestrear_curva(c1, 100)
    p2 = remuestrear_curva(c2, 100)
    # Matriz de distancias euclídeas entre todos los puntos de p1 y p2
    D = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
    d12 = float(np.mean(np.min(D, axis=1)))
    d21 = float(np.mean(np.min(D, axis=0)))
    return 0.5 * (d12 + d21)


def distancia_extremos(c1: np.ndarray, c2: np.ndarray) -> float:
    """Distancia euclídea entre los puntos finales de dos curvas."""
    return float(np.linalg.norm(c1[-1] - c2[-1]))


# ---------------------------------------------------------------------------
# 5. Lector ligero de .nhdr/.raw (sin depender de SimpleITK en local)
# ---------------------------------------------------------------------------
def leer_vector_field_nhdr(nhdr_path: Path) -> np.ndarray:
    """
    Lee el archivo `100610_vector_field.nhdr` (y su `.raw`) devolviendo un array
    de forma (H, W, 2) alineado con `mask` de forma (145, 174).
    Usa SimpleITK si está disponible, o un lector puro en NumPy como respaldo.
    """
    try:
        import SimpleITK as sitk
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(nhdr_path)))
        # En dataset.py de Dai: sitk devuelve (145, 174, 2) -> coincide con (H, W, 2)
        return np.asarray(arr, dtype=np.float64)
    except ImportError:
        pass

    header = {}
    with open(nhdr_path, "r") as f:
        for line in f:
            line = line.strip()
            if ":" in line and not line.startswith("#"):
                k, v = line.split(":", 1)
                header[k.strip().lower()] = v.strip()

    sizes = [int(x) for x in header["sizes"].split()]  # en nhdr: [2, 174, 145]
    raw_file = nhdr_path.parent / header["data file"]
    dtype_map = {"float": np.float32, "double": np.float64}
    dtype = dtype_map.get(header["type"].lower(), np.float32)

    data = np.fromfile(raw_file, dtype=dtype)
    # NRRD guarda en orden Fortran respecto a `sizes` -> en C-order es sizes[::-1] = (145, 174, 2)
    return data.reshape(sizes[::-1]).astype(np.float64)


# ---------------------------------------------------------------------------
# 6. Selección de puntos semilla interiores bien dentro de la máscara
# ---------------------------------------------------------------------------
def elegir_semillas_interiores(mask: np.ndarray, n_semillas: int = 30, margen: int = 3):
    """
    Erosiona la máscara `margen` píxeles y selecciona `n_semillas` puntos
    distribuidos uniformemente en el interior de la sustancia blanca.
    """
    H, W = mask.shape
    interior = mask.copy()
    for _ in range(margen):
        er = np.zeros_like(interior)
        er[1:-1, 1:-1] = (
            interior[1:-1, 1:-1]
            & interior[:-2, 1:-1]
            & interior[2:, 1:-1]
            & interior[1:-1, :-2]
            & interior[1:-1, 2:]
        )
        interior = er

    coords = np.argwhere(interior)  # (K, 2) en orden (fila, col)
    if len(coords) == 0:
        coords = np.argwhere(mask)
    idx = np.linspace(0, len(coords) - 1, min(n_semillas, len(coords)), dtype=int)
    return coords[idx].astype(np.float64)


# ---------------------------------------------------------------------------
# 7. Tests analíticos del integrador (sin necesidad de redes entrenadas)
# ---------------------------------------------------------------------------
def ejecutar_tests_analiticos():
    print("=== Tests analíticos del integrador geodésico (03_geodesicas.py) ===")
    H, W = 40, 40
    mask = np.ones((H, W), dtype=bool)

    # Test 1: Métrica constante anisotrópica g_a = diag(e^a, e^-a)
    #   Gamma debe ser 0 y las geodésicas deben ser rectas exactas.
    a = 0.8
    ga = np.broadcast_to(np.diag([np.exp(a), np.exp(-a)]), (H, W, 2, 2)).copy()
    Gamma_a = simbolos_christoffel_2d(ga)
    assert np.max(np.abs(Gamma_a)) < 1e-12, "Gamma no es cero para métrica constante"

    x0 = np.array([10.0, 10.0])
    u0 = np.array([1.0, 0.5])
    u0 = u0 / np.linalg.norm(u0)
    curva, razon = disparar_geodesica(Gamma_a, mask, x0, u0, dt=0.25, max_longitud=15.0)
    # Todos los puntos deben caer sobre la recta x0 + t * u0
    desp = curva - x0
    proy = np.outer(desp @ u0, u0)
    err_recta = float(np.max(np.linalg.norm(desp - proy, axis=1)))
    assert err_recta < 1e-12, f"La geodésica en métrica constante se desvió: {err_recta}"
    print(f"[OK] Test 1 (Métrica constante g_a): max|Gamma|={np.max(np.abs(Gamma_a)):.2e}, err_recta={err_recta:.2e}")

    # Test 2: Convergencia RK4 (dt vs dt/2) en una métrica curva suave g(x) = exp(0.05*x0) * I
    r_grid = np.arange(H)[:, None]
    escala = np.exp(0.05 * r_grid)  # (H, 1)
    g_curva = np.zeros((H, W, 2, 2), dtype=np.float64)
    g_curva[..., 0, 0] = escala
    g_curva[..., 1, 1] = escala
    Gamma_c = simbolos_christoffel_2d(g_curva)

    c_dt, _ = disparar_geodesica(Gamma_c, mask, np.array([20.0, 8.0]), np.array([0.0, 1.0]), dt=0.25, max_longitud=15.0)
    c_dt2, _ = disparar_geodesica(Gamma_c, mask, np.array([20.0, 8.0]), np.array([0.0, 1.0]), dt=0.125, max_longitud=15.0)
    sep_dt = distancia_simetrica_curvas(c_dt, c_dt2)
    assert sep_dt < 1e-3, f"Integrador RK4 no converge entre dt y dt/2: {sep_dt}"
    print(f"[OK] Test 2 (Convergencia dt vs dt/2 en métrica curva): sep={sep_dt:.2e} píxeles")


# ---------------------------------------------------------------------------
# 8. Comparación principal entre A0 y A1
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Fase 2 (2D): Disparo geodésico A0 vs A1")
    parser.add_argument("--test", action="store_true", help="Ejecutar solo los tests analíticos")
    parser.add_argument("--campo-a0", type=str, help="Archivo .npz del campo A0")
    parser.add_argument("--campo-a1", type=str, help="Archivo .npz del campo A1")
    parser.add_argument("--vector-nhdr", type=str, help="Archivo .nhdr del campo observado v")
    parser.add_argument("--output-dir", type=str, default="outputs/fase2_100610")
    parser.add_argument("--n-semillas", type=int, default=30)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--max-longitud", type=float, default=25.0)
    args = parser.parse_args()

    if args.test:
        ejecutar_tests_analiticos()
        return

    if not (args.campo_a0 and args.campo_a1 and args.vector_nhdr):
        parser.error("Indica --campo-a0, --campo-a1 y --vector-nhdr (o usa --test).")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d0 = np.load(args.campo_a0)
    d1 = np.load(args.campo_a1)
    g0 = d0["g"].astype(np.float64)
    g1 = d1["g"].astype(np.float64)
    mask = (d0["mask"].astype(bool)) & (d1["mask"].astype(bool))
    v_field = leer_vector_field_nhdr(Path(args.vector_nhdr))

    print(f"Calculando símbolos de Christoffel para A0 y A1 (rejilla {mask.shape})...")
    Gamma0 = simbolos_christoffel_2d(g0)
    Gamma1 = simbolos_christoffel_2d(g1)

    semillas = elegir_semillas_interiores(mask, n_semillas=args.n_semillas, margen=3)
    angulos = [0.0, -5.0, 5.0, -15.0, 15.0, -30.0, 30.0]

    filas = []
    curvas_ang0 = []  # guardamos curvas a 0° para la figura izquierda

    for idx_s, x0 in enumerate(semillas):
        v0 = interpolar_bilineal(v_field, x0)
        if np.linalg.norm(v0) < 1e-12:
            continue
        v0 = v0 / np.linalg.norm(v0)

        # Curva integral de referencia del campo observado desde x0
        c_int = integrar_curva_integral(
            v_field, mask, x0, v0, dt=args.dt, max_longitud=args.max_longitud
        )

        for ang in angulos:
            u0 = rotar_vector(v0, ang)
            c0, r0 = disparar_geodesica(Gamma0, mask, x0, u0, dt=args.dt, max_longitud=args.max_longitud)
            c1, r1 = disparar_geodesica(Gamma1, mask, x0, u0, dt=args.dt, max_longitud=args.max_longitud)

            sep_01 = distancia_simetrica_curvas(c0, c1)
            end_01 = distancia_extremos(c0, c1)
            sep_0_int = distancia_simetrica_curvas(c0, c_int) if ang == 0.0 else np.nan
            sep_1_int = distancia_simetrica_curvas(c1, c_int) if ang == 0.0 else np.nan

            # Control de paso dt/2 en ángulo 0°
            sep_dt_check = np.nan
            if ang == 0.0:
                c0_half, _ = disparar_geodesica(
                    Gamma0, mask, x0, u0, dt=args.dt / 2.0, max_pasos=800, max_longitud=args.max_longitud
                )
                sep_dt_check = distancia_simetrica_curvas(c0, c0_half)
                curvas_ang0.append((c_int, c0, c1))

            filas.append(
                {
                    "semilla_id": idx_s,
                    "x0_r": x0[0],
                    "x0_c": x0[1],
                    "angulo_deg": ang,
                    "sep_A0_A1": sep_01,
                    "extremo_A0_A1": end_01,
                    "sep_A0_integral": sep_0_int,
                    "sep_A1_integral": sep_1_int,
                    "control_dt_mitad": sep_dt_check,
                    "parada_A0": r0,
                    "parada_A1": r1,
                }
            )

    # Guardamos CSV
    csv_path = out_dir / "comparacion_trayectorias.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    # Resumen por |ángulo|
    abs_angs = sorted({abs(a) for a in angulos})
    meds, p90s = [], []
    print("\n================ RESUMEN FASE 2 (A0 vs A1) ================")
    for aa in abs_angs:
        vals = [r["sep_A0_A1"] for r in filas if abs(r["angulo_deg"]) == aa]
        med, p90 = float(np.median(vals)), float(np.percentile(vals, 90))
        meds.append(med)
        p90s.append(p90)
        print(f"  |Δθ| = {aa:4.1f}° -> sep. simétrica mediana = {med:.3f} px | p90 = {p90:.3f} px")

    dt_checks = [r["control_dt_mitad"] for r in filas if np.isfinite(r["control_dt_mitad"])]
    print(f"  Control numérico (dt vs dt/2 en A0, θ=0°): mediana = {np.median(dt_checks):.3e} px")

    # Figura de Fase 2 (importamos matplotlib solo aquí para que --test funcione sin él)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=160)

    # Panel izquierdo: curvas superpuestas sobre la máscara (θ = 0°)
    ax = axes[0]
    ax.imshow(mask.astype(float), origin="lower", cmap="gray_r", alpha=0.25)
    for k, (c_int, c0, c1) in enumerate(curvas_ang0):
        lbl_int = "Curva integral (v)" if k == 0 else None
        lbl_0 = "Geodésica $A_0$" if k == 0 else None
        lbl_1 = "Geodésica $A_1$" if k == 0 else None
        ax.plot(c_int[:, 1], c_int[:, 0], "k-", lw=1.0, alpha=0.6, label=lbl_int)
        ax.plot(c0[:, 1], c0[:, 0], color="tab:green", lw=1.1, alpha=0.8, label=lbl_0)
        ax.plot(c1[:, 1], c1[:, 0], color="tab:orange", lw=1.1, ls="--", alpha=0.8, label=lbl_1)
    ax.set_title("Trayectorias desde las mismas semillas ($\\Delta\\theta = 0^\\circ$)")
    ax.set_xlabel("columna (píxeles)")
    ax.set_ylabel("fila (píxeles)")
    ax.legend(loc="best", fontsize=8)

    # Panel derecho: separación A0 vs A1 en función de |Δθ|
    ax = axes[1]
    ax.plot(abs_angs, meds, "o-", label="Mediana separación $A_0$ vs $A_1$")
    ax.plot(abs_angs, p90s, "s--", label="Percentil 90")
    ax.set_xlabel("Perturbación angular inicial $|\\Delta\\theta|$ (grados)")
    ax.set_ylabel("Separación simétrica entre curvas (píxeles)")
    ax.set_title("Estabilidad de trayectorias frente a perturbaciones angulares")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "figura_fase2_geodesicas.png")
    plt.close(fig)
    print(f"\nGuardado en: {out_dir}")


if __name__ == "__main__":
    main()
