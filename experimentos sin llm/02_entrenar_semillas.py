"""
02_entrenar_semillas.py
-----------------------
Bloque 2 (Fase 1): Variabilidad por inicialización en el corte 2D HCP 100610.

Entrena la red DenseED 2D oficial de Dai et al. (dai_repo_2d) varias veces sobre
EXACTAMENTE el mismo campo de direcciones y la misma máscara, cambiando ÚNICAMENTE
la semilla aleatoria de inicialización (por defecto: seed=0 -> A0, seed=1 -> A1).

Pensado para ejecutarse en Google Colab (con GPU T4/L4/A100 cuando esté disponible,
o en CPU como respaldo) guardando todo en Google Drive para no perder nada.

Ejemplo de uso en Google Colab:
    !pip install -q SimpleITK scikit-image lazy_import
    !python3 02_entrenar_semillas.py \
        --dai-repo "/content/drive/MyDrive/experimentos_sin_llm/dai_repo_2d" \
        --output-dir "/content/drive/MyDrive/experimentos_sin_llm/outputs/fase1_100610" \
        --seeds 0 1 \
        --epochs 1001
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin pantalla (compatible con Colab y servidores)
import matplotlib.pyplot as plt
import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Reproducibilidad: fijar todas las semillas aleatorias
# ---------------------------------------------------------------------------
def fijar_semilla(seed: int) -> None:
    """
    Fija la semilla en Python, NumPy y PyTorch (CPU y GPU) para que la única
    diferencia entre A0 y A1 sea el número `seed`.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1b. Carga de muestra 2D idéntica a dataset.py de Dai (compatible con skimage moderno)
# ---------------------------------------------------------------------------
def cargar_muestra_dai(dai_repo: Path, sample_name: str, device: torch.device):
    """
    Replica exactamente dai_repo_2d/Scripts/dataset.py (SimpleITK + erosión de
    borde con filters.laplace), pasando un array de NumPy a skimage.filters.laplace
    para evitar el AttributeError ('torch.dtype' has no attribute 'kind') en
    versiones modernas de scikit-image.
    """
    import SimpleITK as sitk
    from skimage import filters

    vf_path = dai_repo / "Brains" / str(sample_name) / f"{sample_name}_vector_field.nhdr"
    mk_path = dai_repo / "Brains" / str(sample_name) / f"{sample_name}_filt_mask.nhdr"

    vf_np = sitk.GetArrayFromImage(sitk.ReadImage(str(vf_path)))  # (H, W, 2)
    vector_field = torch.from_numpy(vf_np).permute(2, 0, 1).to(device).float() * 1000.0

    mask_np = sitk.GetArrayFromImage(sitk.ReadImage(str(mk_path))).T.astype(np.float32)  # (H, W)
    boundary = (filters.laplace(mask_np) > 0).astype(np.float32)
    mask_clean = np.clip(mask_np - boundary, 0.0, 1.0)
    mask_t = torch.from_numpy(mask_clean).to(device).float()
    return vector_field, mask_t


# ---------------------------------------------------------------------------
# 2. Exponencial matricial 2D segura (CPU y GPU, sin NaN cuando q -> 0)
# ---------------------------------------------------------------------------
def matrix_exp_2d_safe(A: torch.Tensor) -> torch.Tensor:
    """
    Misma fórmula cerrada de Dai et al. (Scripts/pde.py) para exp(A) en 2x2:
        exp(A) = exp(s) * [ (cosh(q) - s * sinh(q)/q) * I + (sinh(q)/q) * A ]
    donde s = tr(A)/2 y q = sqrt(-det(A - s*I)).

    Dos mejoras respecto a dai_repo_2d/Scripts/pde.py:
      1. Usa `device=A.device` en lugar de 'cuda' fijo (funciona también en CPU).
      2. Cuando q ≈ 0 (matriz cercana a s*I), usa el límite analítico sinh(q)/q -> 1
         para evitar divisiones 0/0 (NaN).
    """
    I = torch.zeros_like(A)
    I[..., 0, 0] = 1.0
    I[..., 1, 1] = 1.0

    s = 0.5 * (A[..., 0, 0] + A[..., 1, 1]).unsqueeze(-1).unsqueeze(-1)
    # Para una matriz simétrica 2x2, -det(A - s*I) = ((a00-a11)/2)^2 + a01^2 >= 0
    neg_det = torch.clamp(-torch.det(A - s * I), min=0.0)
    q = torch.sqrt(neg_det).unsqueeze(-1).unsqueeze(-1)

    # Evitamos 0/0 cuando q es muy pequeño: sinh(q)/q -> 1 + q^2/6
    eps = 1e-6
    q_safe = torch.where(q > eps, q, torch.ones_like(q))
    sinhc = torch.where(q > eps, torch.sinh(q_safe) / q_safe, 1.0 + (q ** 2) / 6.0)

    psd = torch.exp(s) * ((torch.cosh(q) - s * sinhc) * I + sinhc * A)
    return psd


# ---------------------------------------------------------------------------
# 3. Residuo geodésico (idéntico a Dai et al.) + residuo de referencia I_2
# ---------------------------------------------------------------------------
def calcular_residuo_geodesico(metric_mat, vector_lin, mask, riemann_mod, criterion):
    """
    Calcula el residuo geodésico enmascarado y su MSELoss:
        r = nabla_v^g v - sigma * v,  con sigma = (v · nabla_v^g v) / (v · v)
    Exactamente igual que en dai_repo_2d/Scripts/pde.py y el notebook HCP.
    """
    nabla_vv = riemann_mod.covariant_derivative_2d(
        vector_lin, metric_mat, mask, differential_accuracy=2
    )
    v_norm_sq = vector_lin[0] * vector_lin[0] + vector_lin[1] * vector_lin[1]
    # Evitamos 0/0 fuera de la máscara (en la máscara v es no nulo)
    v_norm_sq_safe = torch.where(v_norm_sq > 0, v_norm_sq, torch.ones_like(v_norm_sq))
    sigma = (vector_lin[0] * nabla_vv[0] + vector_lin[1] * nabla_vv[1]) / v_norm_sq_safe

    pde_res = torch.stack(
        (nabla_vv[0] - sigma * vector_lin[0], nabla_vv[1] - sigma * vector_lin[1]),
        dim=0,
    )
    # Aplicamos la máscara a las dos componentes del residuo
    f_pred = pde_res * mask.unsqueeze(0).expand(2, -1, -1)
    f_true = torch.zeros_like(f_pred)
    return criterion(f_pred, f_true)


def calcular_residuo_identidad(vector_lin, mask, riemann_mod, criterion):
    """
    Evalúa la pérdida geodésica para la métrica euclídea identidad g(x) = I_2.
    Sirve como denominador para el 'residuo relativo' (adimensional y comparable).
    """
    H, W = mask.shape
    I_field = torch.zeros((H, W, 2, 2), dtype=vector_lin.dtype, device=vector_lin.device)
    I_field[..., 0, 0] = 1.0
    I_field[..., 1, 1] = 1.0
    with torch.no_grad():
        loss_id = calcular_residuo_geodesico(
            I_field, vector_lin, mask, riemann_mod, criterion
        )
    return float(loss_id.item())


# ---------------------------------------------------------------------------
# 4. Entrenamiento de una semilla con checkpoints y control determinista
# ---------------------------------------------------------------------------
def entrenar_una_semilla(
    seed: int,
    vector_lin: torch.Tensor,
    mask: torch.Tensor,
    epochs: int,
    lr: float,
    checkpoint_steps: list,
    loss_identidad: float,
    output_dir: Path,
    DenseED_cls,
    tensors_mod,
    riemann_mod,
    device: torch.device,
):
    """
    Entrena una instancia de DenseED 2D con la semilla `seed` y guarda:
      - el historial de pérdidas (absoluta y relativa a I_2),
      - los campos g y log(g) en cada paso de `checkpoint_steps`,
      - el control de inferencia determinista al finalizar.
    """
    print(f"\n================ Semilla {seed} (dispositivo: {device}) ================")
    fijar_semilla(seed)

    # Arquitectura EXACTA del notebook MetricCnnTrainingInferenceHCP.ipynb de Dai et al.
    model = DenseED_cls(
        in_channels=2,
        out_channels=3,
        imsize=100,
        blocks=[6, 8, 6],
        growth_rate=16,
        init_features=48,
        drop_rate=0,
        out_activation=None,
        upsample="nearest",
    ).to(device)
    model.train()

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5
    )

    H, W = mask.shape
    input_batch = vector_lin.unsqueeze(0)  # (1, 2, H, W)
    ckpt_set = set(checkpoint_steps)
    historial = []
    campos_ckpt = {}

    t0 = time.time()
    for epoch in range(epochs):
        # Forward: la red devuelve un poco más grande y Dai recorta [..., 1:H+1, 1:W+1]
        u_pred = model(input_batch)[..., 1 : H + 1, 1 : W + 1].squeeze(0)  # (3, H, W)
        s_pred = tensors_mod.lin2mat(u_pred)        # (H, W, 2, 2) = log(g)
        metric_mat = matrix_exp_2d_safe(s_pred)     # (H, W, 2, 2) = g

        loss = calcular_residuo_geodesico(
            metric_mat, vector_lin, mask, riemann_mod, criterion
        )

        # Guardamos checkpoint ANTES del paso de optimización en epoch=0 (estado inicial)
        # y en el resto de checkpoints después de evaluar la pérdida de ese paso.
        rel_loss = float(loss.item()) / loss_identidad
        historial.append((seed, epoch, float(loss.item()), rel_loss))

        if epoch in ckpt_set:
            g_np = metric_mat.detach().cpu().numpy().astype(np.float64)
            s_np = s_pred.detach().cpu().numpy().astype(np.float64)
            campos_ckpt[epoch] = (g_np, s_np)
            np.savez_compressed(
                output_dir / f"campo_seed{seed}_step{epoch:05d}.npz",
                g=g_np.astype(np.float32),
                log_g=s_np.astype(np.float32),
                mask=mask.detach().cpu().numpy().astype(bool),
                seed=seed,
                epoch=epoch,
                mse_loss=float(loss.item()),
                rel_residual=rel_loss,
            )
            elapsed = time.time() - t0
            print(
                f"  [seed {seed}] step {epoch:5d}/{epochs-1} | "
                f"MSE={loss.item():.3e} | rel={rel_loss:.3e} | {elapsed:.1f}s"
            )

        # Backward y actualización de pesos
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step(float(loss.item()))

    # Guardamos pesos finales del modelo
    torch.save(
        {
            "seed": seed,
            "epochs": epochs,
            "model_state_dict": model.state_dict(),
            "final_mse_loss": historial[-1][2],
            "final_rel_residual": historial[-1][3],
        },
        output_dir / f"modelo_seed{seed}.pt",
    )

    # Control 1 del Plan: inferencia determinista repetida con pesos fijos
    # Evaluamos dos veces seguidas en modo eval() y comprobamos diferencia == 0
    model.eval()
    with torch.no_grad():
        s1 = tensors_mod.lin2mat(
            model(input_batch)[..., 1 : H + 1, 1 : W + 1].squeeze(0)
        )
        s2 = tensors_mod.lin2mat(
            model(input_batch)[..., 1 : H + 1, 1 : W + 1].squeeze(0)
        )
        max_diff_inf = float(torch.max(torch.abs(s1 - s2)).item())
    print(f"  [Control determinista seed {seed}] max |log g(1) - log g(2)| = {max_diff_inf:.2e}")

    return historial, campos_ckpt, max_diff_inf


# ---------------------------------------------------------------------------
# 5. Figuras de la Fase 1 (residuo, distancia vs pasos y mapa de discrepancia)
# ---------------------------------------------------------------------------
def generar_figuras(
    historial_total,
    filas_distancias,
    campos_por_semilla,
    mask_np,
    seeds,
    last_step,
    output_dir: Path,
    log_spd_fn,
):
    # --- Figura 1: Residuo relativo (izq) y Distancia A0 vs A1 (der) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)

    # Panel izquierdo: residuo relativo en escala logarítmica
    ax = axes[0]
    for s in seeds:
        ep = [r[1] for r in historial_total if r[0] == s]
        rel = [r[3] for r in historial_total if r[0] == s]
        ax.semilogy(ep, rel, label=f"$A_{{{s}}}$ (seed {s})", linewidth=1.6)
    ax.set_xlabel("Actualizaciones")
    ax.set_ylabel("Residuo relativo ($E(g) / E(I)$)")
    ax.set_title("Convergencia del residuo geodésico")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel derecho: distancia entre el primer par (seed0 vs seed1) vs pasos
    ax = axes[1]
    if len(seeds) >= 2:
        s0, s1 = seeds[0], seeds[1]
        pares = [r for r in filas_distancias if r["seed_a"] == s0 and r["seed_b"] == s1]
        steps = [r["epoch"] for r in pares]
        d_le = [r["d_le_scale_free"] for r in pares]
        d_eb = [r["d_ebin_norm"] for r in pares]
        ax.plot(steps, d_le, "o-", label=f"Log-euclídea sin escala ($A_{{{s0}}}, A_{{{s1}}}$)")
        ax.plot(steps, d_eb, "s--", label=f"Ebin normalizada ($A_{{{s0}}}, A_{{{s1}}}$)")
        ax.set_xlabel("Actualizaciones")
        ax.set_ylabel("Distancia entre métricas")
        ax.set_title("Distancia entre inicializaciones")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "figura_fase1_curvas.png")
    plt.close(fig)

    # --- Figura 2: Mapa espacial 2D de discrepancia local ||log g0 - log g1 - a*I||_F ---
    if len(seeds) >= 2 and last_step in campos_por_semilla[seeds[0]]:
        s0, s1 = seeds[0], seeds[1]
        g0, _ = campos_por_semilla[s0][last_step]
        g1, _ = campos_por_semilla[s1][last_step]

        D_valid = log_spd_fn(g0[mask_np]) - log_spd_fn(g1[mask_np])
        a_opt = float(np.mean(np.trace(D_valid, axis1=-2, axis2=-1)) / 2.0)
        D_valid = D_valid - a_opt * np.eye(2)
        frob_valid = np.sqrt(np.sum(D_valid ** 2, axis=(-2, -1)))

        mapa = np.full(mask_np.shape, np.nan, dtype=np.float64)
        mapa[mask_np] = frob_valid

        fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=160)
        im = ax.imshow(mapa, origin="lower", cmap="viridis")
        plt.colorbar(im, ax=ax, label=r"$\|\log g_{A_0} - \log g_{A_1} - a^* I\|_F$")
        ax.set_title(f"Discrepancia local entre $A_{{{s0}}}$ y $A_{{{s1}}}$ (paso {last_step})")
        ax.set_xlabel("x (píxeles)")
        ax.set_ylabel("y (píxeles)")
        fig.tight_layout()
        fig.savefig(output_dir / "figura_fase1_mapa_discrepancia.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Programa principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fase 1 (2D): entrenamiento multi-semilla sobre HCP 100610"
    )
    parser.add_argument(
        "--dai-repo",
        type=str,
        default=str(Path(__file__).resolve().parent / "dai_repo_2d"),
        help="Ruta a la carpeta dai_repo_2d clonada de GitHub",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "fase1_100610"),
        help="Carpeta donde guardar CSVs, campos .npz, pesos y figuras",
    )
    parser.add_argument(
        "--brain-id", type=str, default="100610", help="ID de muestra en dai_repo_2d/Brains"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1], help="Lista de semillas (ej: 0 1)"
    )
    parser.add_argument(
        "--epochs", type=int, default=1001, help="Número de actualizaciones (ej: 1001)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-2, help="Learning rate de Adadelta (Dai usa 1e-2)"
    )
    args = parser.parse_args()

    dai_repo = Path(args.dai_repo).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Añadimos los módulos de dai_repo_2d y nuestro 01_distancias.py al path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(dai_repo / "Scripts"))
    sys.path.insert(0, str(dai_repo / "Packages"))

    # Importamos nuestras funciones de distancia del Bloque 1
    from importlib import import_module
    dist_mod = import_module("01_distancias")

    # Importamos el modelo y los operadores riemannianos de Dai et al.
    from model import DenseED
    from util import riemann, tensors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo activo: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        # Dai et al. llaman a torch.zeros(...) sin `device=` dentro de riemann.py
        # y tensors.py, así que fijamos el dispositivo por defecto a CUDA igual
        # que hace su notebook oficial.
        if hasattr(torch, "set_default_device"):
            torch.set_default_device("cuda")
        else:
            torch.set_default_tensor_type("torch.cuda.FloatTensor")

    # Cargamos el corte 2D exactamente como en el notebook oficial de Dai
    vector_lin, mask = cargar_muestra_dai(dai_repo, args.brain_id, device)

    mask_np = mask.detach().cpu().numpy().astype(bool)
    # Campo vectorial en forma (H, W, 2) para cociente_longitudes
    v_np = np.transpose(vector_lin.detach().cpu().numpy(), (1, 2, 0))
    print(f"Corte cargado: {args.brain_id} | rejilla={mask_np.shape} | píxeles válidos={mask_np.sum()}")

    # Residuo de referencia para la métrica identidad I_2
    criterion = torch.nn.MSELoss()
    loss_identidad = calcular_residuo_identidad(vector_lin, mask, riemann, criterion)
    print(f"Residuo MSE de referencia (métrica identidad I_2): {loss_identidad:.6e}")

    # Pasos donde guardaremos checkpoints del campo g para trazar D(A0, A1) vs pasos
    base_ckpts = [0, 20, 50, 100, 250, 500, 750, 1000, 2000, 3000, 5000, 10000]
    checkpoint_steps = sorted({s for s in base_ckpts if s < args.epochs} | {args.epochs - 1})
    print(f"Checkpoints programados: {checkpoint_steps}")

    # Entrenamos cada semilla
    historial_total = []
    campos_por_semilla = {}
    control_det = {}

    for seed in args.seeds:
        hist, ckpts, max_diff = entrenar_una_semilla(
            seed=seed,
            vector_lin=vector_lin,
            mask=mask,
            epochs=args.epochs,
            lr=args.lr,
            checkpoint_steps=checkpoint_steps,
            loss_identidad=loss_identidad,
            output_dir=output_dir,
            DenseED_cls=DenseED,
            tensors_mod=tensors,
            riemann_mod=riemann,
            device=device,
        )
        historial_total.extend(hist)
        campos_por_semilla[seed] = ckpts
        control_det[str(seed)] = max_diff

    # Guardamos historial de residuos en CSV
    with open(output_dir / "historial_residuos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epoch", "mse_loss", "rel_residual"])
        w.writerows(historial_total)

    # Calculamos distancias por pares en todos los checkpoints usando 01_distancias.py
    filas_distancias = []
    for step in checkpoint_steps:
        for idx_a in range(len(args.seeds)):
            for idx_b in range(idx_a + 1, len(args.seeds)):
                sa, sb = args.seeds[idx_a], args.seeds[idx_b]
                ga, _ = campos_por_semilla[sa][step]
                gb, _ = campos_por_semilla[sb][step]

                d_le_raw, _ = dist_mod.dist_log_euclidea(ga, gb, mask_np, quitar_escala=False)
                d_le_sf, a_opt = dist_mod.dist_log_euclidea(ga, gb, mask_np, quitar_escala=True)
                d_ebin = dist_mod.dist_ebin_2d(ga, gb, mask_np, area_pixel=1.0, normalizar_volumen=True)
                ratios = dist_mod.cociente_longitudes(ga, gb, v_np, mask_np, a_optimo=a_opt)

                filas_distancias.append(
                    {
                        "epoch": step,
                        "seed_a": sa,
                        "seed_b": sb,
                        "d_le_raw": d_le_raw,
                        "d_le_scale_free": d_le_sf,
                        "a_opt": a_opt,
                        "d_ebin_norm": d_ebin,
                        "ratio_mediana": ratios["mediana"],
                        "ratio_p90": ratios["p90"],
                    }
                )

    with open(output_dir / "distancias_checkpoints.csv", "w", newline="") as f:
        fieldnames = [
            "epoch", "seed_a", "seed_b",
            "d_le_raw", "d_le_scale_free", "a_opt",
            "d_ebin_norm", "ratio_mediana", "ratio_p90",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(filas_distancias)

    # Imprimimos resumen del último paso en pantalla
    last_step = args.epochs - 1
    print("\n================ RESUMEN FINAL (paso", last_step, ") ================")
    for r in filas_distancias:
        if r["epoch"] == last_step:
            print(
                f"Par (A{r['seed_a']}, A{r['seed_b']}): "
                f"D_LE_raw={r['d_le_raw']:.4f} | D_LE_sin_escala={r['d_le_scale_free']:.4f} | "
                f"D_Ebin={r['d_ebin_norm']:.4f} | "
                f"cociente long. mediana={r['ratio_mediana']:.3f}, p90={r['ratio_p90']:.3f}"
            )

    # Guardamos metadatos para trazabilidad
    resumen = {
        "brain_id": args.brain_id,
        "grid_shape": list(mask_np.shape),
        "mask_pixels": int(mask_np.sum()),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "lr": args.lr,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "loss_identidad": loss_identidad,
        "control_determinista_max_diff": control_det,
    }
    with open(output_dir / "resumen_experimento.json", "w") as f:
        json.dump(resumen, f, indent=2)

    # Generamos las figuras
    generar_figuras(
        historial_total=historial_total,
        filas_distancias=filas_distancias,
        campos_por_semilla=campos_por_semilla,
        mask_np=mask_np,
        seeds=args.seeds,
        last_step=last_step,
        output_dir=output_dir,
        log_spd_fn=dist_mod.log_spd_2d,
    )
    print(f"\nTodo guardado en: {output_dir}")


if __name__ == "__main__":
    main()
