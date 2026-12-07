"""
01_distancias.py
----------------
Funciones para comparar dos campos de métricas riemannianas 2D (matrices 2x2
simétricas definidas positivas, SPD) sobre una máscara común M:

1. log_spd_2d: logaritmo matricial de matrices SPD 2x2.
2. dist_log_euclidea: distancia log-euclídea (opcionalmente invariante a escala global).
3. dist_ebin_2d: distancia de Ebin en 2D (opcionalmente normalizada por área riemanniana).
4. cociente_longitudes: cociente mayor/menor de longitudes ||v||_g vs ||v||_h
   para un campo vectorial observado v tras corregir la escala global.

Al ejecutar este archivo directamente (`python3 01_distancias.py`), corre 4 tests
unitarios y analíticos para verificar que todas las fórmulas son correctas.
"""

import numpy as np


def log_spd_2d(G):
    """
    Calcula el logaritmo matricial log(G) para una matriz SPD 2x2 o un lote de
    matrices SPD de forma (..., 2, 2).

    Paso a paso matemático:
      - Como G es simétrica, admite descomposición espectral G = Q * diag(lambda) * Q^T,
        donde Q es ortogonal (sus columnas son los autovectores unitarios) y lambda > 0.
      - El logaritmo matricial se obtiene aplicando ln() solo a los autovalores:
            log(G) = Q * diag(ln(lambda)) * Q^T.
    """
    # eigh aprovecha que G es simétrica -> devuelve autovalores reales y Q ortogonal
    spectrum, Q = np.linalg.eigh(G)

    # Comprobación de seguridad: una métrica riemanniana debe ser definida positiva
    assert np.all(spectrum > 0), "La matriz no es definida positiva (autovalor <= 0)"

    # Aplicamos logaritmo natural a cada autovalor
    log_spec = np.log(spectrum)

    # Multiplicar Q por diag(log_spec) a la derecha equivale a multiplicar cada
    # columna j de Q por log_spec[..., j]. Usamos [..., None, :] para broadcasting.
    Q_scaled = Q * log_spec[..., None, :]

    # Multiplicamos por Q^T transponiendo solo los dos últimos ejes (-1, -2)
    # para que funcione tanto con (2, 2) como con un lote (N, 2, 2).
    logG = Q_scaled @ np.swapaxes(Q, -1, -2)
    return logG


def dist_log_euclidea(g, h, mask, quitar_escala=True):
    """
    Calcula la distancia log-euclídea entre dos campos métricos g y h de forma
    (H, W, 2, 2) sobre la máscara booleana `mask` de forma (H, W).

    Fórmula:
        D_LE(g, h) = min_{a in R} sqrt( (1/|M|) * sum_{x in M} ||log g(x) - log h(x) - a I||_F^2 )

    ¿Por qué restar a*I cuando quitar_escala=True?
      Multiplicar toda la métrica por una constante global c > 0 (h -> c*h) no
      cambia las geodésicas. En espacio logarítmico eso equivale a sumar (ln c)*I.
      Restar el escalar óptimo a* elimina ese cambio trivial de unidades.
    """
    # 1. Nos quedamos solo con los píxeles válidos dentro de la máscara -> (N, 2, 2)
    mask_bool = np.asarray(mask, dtype=bool)
    g_valid = g[mask_bool]
    h_valid = h[mask_bool]
    assert g_valid.shape[0] > 0, "La máscara está vacía (0 píxeles válidos)"

    # 2. Pasamos ambos campos al espacio plano de matrices simétricas y restamos
    D = log_spd_2d(g_valid) - log_spd_2d(h_valid)

    # 3. Buscamos el factor de escala global óptimo a* en dimensión n=2:
    #    Derivando sum ||D(x) - a I_2||_F^2 respecto a `a` e igualando a 0:
    #        sum tr(D(x)) - a * N * tr(I_2) = 0  =>  a* = (1 / 2N) * sum tr(D(x))
    if quitar_escala:
        trazas = np.trace(D, axis1=-2, axis2=-1)  # traza en cada píxel -> (N,)
        a_opt = float(np.mean(trazas) / 2.0)
        D = D - a_opt * np.eye(2)
    else:
        a_opt = 0.0

    # 4. Norma de Frobenius al cuadrado en cada píxel: suma de los 4 elementos^2
    frob_sq = np.sum(D ** 2, axis=(-2, -1))

    # 5. Raíz del promedio sobre todos los píxeles de la máscara
    dist = float(np.sqrt(np.mean(frob_sq)))
    return dist, a_opt


def _inv_sqrt_spd_2d(G):
    """
    Auxiliar: calcula G^(-1/2) = Q * diag(lambda^(-1/2)) * Q^T para un lote (N, 2, 2).
    """
    spectrum, Q = np.linalg.eigh(G)
    assert np.all(spectrum > 0), "La matriz no es definida positiva"
    inv_sqrt_spec = 1.0 / np.sqrt(spectrum)
    return (Q * inv_sqrt_spec[..., None, :]) @ np.swapaxes(Q, -1, -2)


def dist_ebin_2d(g, h, mask, area_pixel=1.0, normalizar_volumen=True):
    """
    Calcula la distancia de Ebin en 2D entre dos campos métricos g y h sobre `mask`.

    Paso a paso (fórmula cerrada de Clarke para la métrica de Ebin en n=2):
      1. (Opcional) Normalizamos cada campo por su área riemanniana total:
             V_g = sum_{x in M} sqrt(det g(x)) * area_pixel
             g_hat = g / V_g
         En 2D, det(g / V_g) = det(g) / V_g^2, así que el área de g_hat es 1.
      2. En cada píxel x, formamos la matriz simétrica M = g0^(-1/2) * g1 * g0^(-1/2),
         que tiene los mismos autovalores mu_1, mu_2 > 0 que K = g0^(-1) * g1.
      3. Calculamos la parte sin traza de log(K):
             k0 = ln(mu_1) + ln(mu_2)
             tr(K0^2) = (ln mu_1)^2 + (ln mu_2)^2 - (1/2) * k0^2
      4. En coordenadas polares del cono de Ebin (n=2):
             r0 = sqrt(2) * (det g0)^(1/4)
             r1 = sqrt(2) * (det g1)^(1/4)
             theta = min(pi, (sqrt(2)/4) * sqrt(tr(K0^2)))
             d_E^2(g0, g1) = r0^2 + r1^2 - 2 * r0 * r1 * cos(theta)
      5. Integramos sobre la máscara: sqrt(sum d_E^2 * area_pixel).
    """
    mask_bool = np.asarray(mask, dtype=bool)
    g0 = np.array(g[mask_bool], dtype=np.float64)
    g1 = np.array(h[mask_bool], dtype=np.float64)
    assert g0.shape[0] > 0, "La máscara está vacía"

    # Determinantes puntuales
    det0 = np.linalg.det(g0)
    det1 = np.linalg.det(g1)
    assert np.all(det0 > 0) and np.all(det1 > 0), "Determinante <= 0 en la máscara"

    # 1. Normalización global por área riemanniana (en 2D, escala por 1/V)
    if normalizar_volumen:
        V0 = float(np.sum(np.sqrt(det0)) * area_pixel)
        V1 = float(np.sum(np.sqrt(det1)) * area_pixel)
        g0 = g0 / V0
        g1 = g1 / V1
        det0 = det0 / (V0 ** 2)
        det1 = det1 / (V1 ** 2)

    # 2. Matriz simétrica semejante M = g0^(-1/2) g1 g0^(-1/2)
    g0_inv_sqrt = _inv_sqrt_spd_2d(g0)
    M = g0_inv_sqrt @ g1 @ g0_inv_sqrt
    # Forzamos simetría numérica exacta antes de eigh
    M = 0.5 * (M + np.swapaxes(M, -1, -2))
    mu = np.linalg.eigvalsh(M)
    assert np.all(mu > 0), "Autovalores no positivos en g0^(-1/2) g1 g0^(-1/2)"

    # 3. Parte sin traza de log(K) en n=2
    log_mu = np.log(mu)  # (N, 2)
    k0 = np.sum(log_mu, axis=-1)
    tr_K0_sq = np.sum(log_mu ** 2, axis=-1) - 0.5 * (k0 ** 2)
    # Por redondeo numérico tr_K0_sq puede dar -1e-16 cuando g0 == g1
    tr_K0_sq = np.maximum(tr_K0_sq, 0.0)

    # 4. Fórmula del cono de Ebin en n=2
    #    Usamos la identidad trigonométrica r0^2 + r1^2 - 2*r0*r1*cos(theta)
    #    = (r0 - r1)^2 + 4*r0*r1*sin^2(theta/2) para evitar cancelación numérica
    #    cuando g0 ≈ g1 (r0 ≈ r1 y theta ≈ 0).
    r0 = np.sqrt(2.0) * (det0 ** 0.25)
    r1 = np.sqrt(2.0) * (det1 ** 0.25)
    theta = np.minimum(np.pi, (np.sqrt(2.0) / 4.0) * np.sqrt(tr_K0_sq))

    d_sq = (r0 - r1) ** 2 + 4.0 * r0 * r1 * (np.sin(0.5 * theta) ** 2)

    # 5. Integral discreta sobre la máscara
    return float(np.sqrt(np.sum(d_sq) * area_pixel))


def cociente_longitudes(g, h, v, mask, a_optimo=0.0):
    """
    Mide cuánto cambia la longitud riemanniana de un mismo vector observado v(x)
    entre dos métricas g y h, tras corregir h por el factor de escala global e^(a*).

    Explicación del signo de a*:
      En dist_log_euclidea minimizamos ||log(g) - log(h) - a* I||_F,
      lo que significa que log(g) ≈ log(h) + a* I = log(e^(a*) * h).
      Por eso la métrica h reescalada a la escala de g es h_esc = exp(a*) * h.

    Args:
      g, h: (H, W, 2, 2)
      v:    (H, W, 2) campo de direcciones observado
      mask: (H, W) booleana

    Returns:
      dict con 'mediana', 'p90' y 'ratios' (cociente mayor/menor >= 1 en cada píxel).
    """
    mask_bool = np.asarray(mask, dtype=bool)
    g_v = g[mask_bool]
    h_esc = np.exp(a_optimo) * h[mask_bool]
    vec = v[mask_bool]  # (N, 2)

    # Norma riemanniana ||v||_g = sqrt(v^T g v) usando einsum
    len_g = np.sqrt(np.einsum("ni,nij,nj->n", vec, g_v, vec))
    len_h = np.sqrt(np.einsum("ni,nij,nj->n", vec, h_esc, vec))

    # Evitamos píxeles donde v sea nulo
    valid = (len_g > 0) & (len_h > 0)
    ratio = np.maximum(len_g[valid] / len_h[valid], len_h[valid] / len_g[valid])

    return {
        "mediana": float(np.median(ratio)),
        "p90": float(np.percentile(ratio, 90)),
        "ratios": ratio,
    }


# ---------------------------------------------------------------------------
# Tests unitarios y contraejemplo analítico (se ejecutan en CPU en <1 segundo)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    H, W = 12, 15
    mask = np.zeros((H, W), dtype=bool)
    mask[2:10, 3:12] = True  # máscara de prueba de 72 píxeles

    # Generamos un campo SPD aleatorio: g = A^T A + 0.5 I (garantiza SPD)
    A = rng.normal(size=(H, W, 2, 2))
    g_rand = np.swapaxes(A, -1, -2) @ A + 0.5 * np.eye(2)

    # Test 1: Identidad -> D(g, g) debe ser 0
    d_le_id, a_id = dist_log_euclidea(g_rand, g_rand, mask, quitar_escala=True)
    d_eb_id = dist_ebin_2d(g_rand, g_rand, mask, normalizar_volumen=True)
    assert d_le_id < 1e-10 and abs(a_id) < 1e-10, f"Fallo Test 1 LE: {d_le_id}, {a_id}"
    assert d_eb_id < 1e-10, f"Fallo Test 1 Ebin: {d_eb_id}"
    print(f"[OK] Test 1 (Identidad): D_LE={d_le_id:.2e}, D_Ebin={d_eb_id:.2e}")

    # Test 2: Invarianza a escala global -> D(g, 4g) debe ser 0 tras normalizar
    d_le_sc, a_sc = dist_log_euclidea(g_rand, 4.0 * g_rand, mask, quitar_escala=True)
    d_eb_sc = dist_ebin_2d(g_rand, 4.0 * g_rand, mask, normalizar_volumen=True)
    assert d_le_sc < 1e-10, f"Fallo Test 2 LE: {d_le_sc}"
    assert abs(a_sc - (-np.log(4.0))) < 1e-10, f"a* inesperado: {a_sc}"
    assert d_eb_sc < 1e-10, f"Fallo Test 2 Ebin: {d_eb_sc}"
    print(f"[OK] Test 2 (Escala g vs 4g): D_LE={d_le_sc:.2e} (a*={a_sc:.4f}), D_Ebin={d_eb_sc:.2e}")

    # Test 3: Contraejemplo analítico g_a = diag(e^a, e^-a) vs I_2
    #   - Tiene det(g_a) = 1 y símbolos de Christoffel = 0 -> geodésicas rectas igual que I_2.
    #   - Sin embargo, log(g_a) = diag(a, -a), traza = 0 => a* = 0 y D_LE(g_a, I_2) = sqrt(2)|a|.
    for a_val in [0.5, 1.0]:
        I_field = np.broadcast_to(np.eye(2), (H, W, 2, 2)).copy()
        ga_field = np.broadcast_to(np.diag([np.exp(a_val), np.exp(-a_val)]), (H, W, 2, 2)).copy()
        d_le_a, a_opt_a = dist_log_euclidea(ga_field, I_field, mask, quitar_escala=True)
        esperado = np.sqrt(2.0) * abs(a_val)
        assert abs(d_le_a - esperado) < 1e-10 and abs(a_opt_a) < 1e-10
        print(f"[OK] Test 3 (Contraejemplo a={a_val}): D_LE={d_le_a:.6f} == sqrt(2)*|a|={esperado:.6f}")

    # Test 4: Chequeo de signo en cociente_longitudes (g vs 4g tras corregir escala -> ratio = 1.0)
    v_rand = rng.normal(size=(H, W, 2))
    res_len = cociente_longitudes(g_rand, 4.0 * g_rand, v_rand, mask, a_optimo=a_sc)
    assert abs(res_len["mediana"] - 1.0) < 1e-10 and abs(res_len["p90"] - 1.0) < 1e-10
    print(f"[OK] Test 4 (Signo cociente_longitudes): mediana={res_len['mediana']:.6f}, p90={res_len['p90']:.6f}")
