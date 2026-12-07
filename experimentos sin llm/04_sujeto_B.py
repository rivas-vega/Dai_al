"""
04_sujeto_B.py
--------------
Bloque 4 (Fase 3): Variabilidad intra-sujeto vs. inter-sujeto (A0, A1, B0, B1).

Entrena dos semillas (0 y 1) para el sujeto A y dos semillas (0 y 1) para el
sujeto B en la MISMA rejilla 2D, y calcula la matriz de distancias 4x4 sobre la
máscara común M = M_A ∩ M_B (tanto en distancia log-euclídea sin escala como en
distancia de Ebin normalizada por área).

Soporta dos modos de entrada:
  1) Dos muestras ya incluidas en `dai_repo_2d/Brains/` (por ejemplo `cos` y `sin`,
     100x100, sin necesidad de descargar DWI):
       python3 04_sujeto_B.py \
           --dai-repo "/content/drive/MyDrive/experimentos_sin_llm/dai_repo_2d" \
           --dai-pair cos sin \
           --output-dir "/content/drive/MyDrive/experimentos_sin_llm/outputs/fase3_cos_sin" \
           --epochs 1001

  2) Dos sujetos reales preparados en la misma plantilla 2D como archivos `.npz`
     (cada `.npz` debe contener `field` de forma (2, H, W) y `mask` de forma (H, W)):
       python3 04_sujeto_B.py \
           --dai-repo "/content/drive/MyDrive/experimentos_sin_llm/dai_repo_2d" \
           --input-a "/content/drive/MyDrive/experimentos_sin_llm/datos/sujeto_A.npz" \
           --input-b "/content/drive/MyDrive/experimentos_sin_llm/datos/sujeto_B.npz" \
           --output-dir "/content/drive/MyDrive/experimentos_sin_llm/outputs/fase3_real" \
           --epochs 1001

Pensado para ejecutarse en Google Colab (GPU si hay disponible; CPU como respaldo).
"""

import argparse
import csv
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Carga unificada de entradas (mismo contrato para A y para B)
# ---------------------------------------------------------------------------
def cargar_desde_npz(path: Path, device: torch.device):
    """
    Carga un archivo .npz preparado con la misma receta para A y B.
    Debe contener:
      - `field`: (2, H, W) o (H, W, 2) campo de direcciones 2D
      - `mask`:  (H, W) máscara binaria de sustancia blanca
    """
    data = np.load(path)
    field = np.asarray(data["field"], dtype=np.float32)
    mask = np.asarray(data["mask"], dtype=bool)

    if field.ndim == 3 and field.shape[-1] == 2 and field.shape[0] != 2:
        field = np.transpose(field, (2, 0, 1))
    assert field.shape[0] == 2 and field.shape[1:] == mask.shape, (
        f"Dimensiones incompatibles en {path}: field={field.shape}, mask={mask.shape}"
    )
    assert np.all(np.isfinite(field)), f"Valores no finitos en {path}"

    # Reescalamos igual que ImageDataset de Dai (*1000) solo si es unitario (opcional)
    v_t = torch.from_numpy(field).to(device).float()
    m_t = torch.from_numpy(mask.astype(np.float32)).to(device).float()
    return v_t, m_t, mask


def cargar_desde_dai(dai_repo: Path, sample_name: str, device: torch.device):
    """
    Carga una muestra directamente desde `dai_repo_2d/Brains/<sample_name>`
    usando el ImageDataset oficial de Dai et al.
    """
    from dataset import ImageDataset

    ds = ImageDataset(str(dai_repo / "Brains"), sample_name_list=[sample_name])
    sample = ds[0]
    v_t = sample["vector_field"].to(device).float()       # (2, H, W)
    m_t = sample["mask"].squeeze(0).to(device).float()    # (H, W)
    mask_np = m_t.detach().cpu().numpy().astype(bool)
    return v_t, m_t, mask_np


# ---------------------------------------------------------------------------
# 2. Entrenamiento de un ajuste (sujeto, semilla) con recorte adaptable a (H, W)
# ---------------------------------------------------------------------------
def entrenar_ajuste(
    etiqueta: str,
    seed: int,
    vector_lin: torch.Tensor,
    mask: torch.Tensor,
    epochs: int,
    lr: float,
    output_dir: Path,
    DenseED_cls,
    tensors_mod,
    riemann_mod,
    mod02,
    device: torch.device,
):
    """
    Entrena un ajuste (por ejemplo A0, A1, B0 o B1) sobre la máscara válida del
    sujeto correspondiente y devuelve el campo final g (H, W, 2, 2) y el residuo relativo.
    """
    print(f"\n================ Ajuste {etiqueta} (seed={seed}) ================")
    mod02.fijar_semilla(seed)

    criterion = torch.nn.MSELoss()
    loss_id = mod02.calcular_residuo_identidad(vector_lin, mask, riemann_mod, criterion)

    H, W = mask.shape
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

    optimizer = torch.optim.Adadelta(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5
    )

    input_batch = vector_lin.unsqueeze(0)  # (1, 2, H, W)
    t0 = time.time()
    last_rel = None
    g_final = None

    for epoch in range(epochs):
        u_raw = model(input_batch)
        # Recorte centrado adaptable a cualquier (H, W):
        #   - para 145x174 (salida 148x176) coincide con [..., 1:146, 1:175] de Dai
        #   - para 100x100 (salida 100x100) toma [..., 0:100, 0:100]
        dh = u_raw.shape[-2] - H
        dw = u_raw.shape[-1] - W
        r0, c0 = dh // 2, dw // 2
        u_pred = u_raw[..., r0 : r0 + H, c0 : c0 + W].squeeze(0)

        s_pred = tensors_mod.lin2mat(u_pred)
        metric_mat = mod02.matrix_exp_2d_safe(s_pred)
        loss = mod02.calcular_residuo_geodesico(
            metric_mat, vector_lin, mask, riemann_mod, criterion
        )
        rel_loss = float(loss.item()) / loss_id

        if epoch in {0, 100, 250, 500, epochs - 1}:
            print(
                f"  [{etiqueta}] step {epoch:5d}/{epochs-1} | "
                f"MSE={loss.item():.3e} | rel={rel_loss:.3e} | {time.time()-t0:.1f}s"
            )

        if epoch == epochs - 1:
            g_final = metric_mat.detach().cpu().numpy().astype(np.float64)
            s_final = s_pred.detach().cpu().numpy().astype(np.float64)
            last_rel = rel_loss
            np.savez_compressed(
                output_dir / f"campo_{etiqueta}.npz",
                g=g_final.astype(np.float32),
                log_g=s_final.astype(np.float32),
                mask=mask.detach().cpu().numpy().astype(bool),
                seed=seed,
                epochs=epochs,
                rel_residual=rel_loss,
            )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step(float(loss.item()))

    return g_final, last_rel


# ---------------------------------------------------------------------------
# 3. Figura de la matriz 4x4 de distancias (Log-euclídea y Ebin)
# ---------------------------------------------------------------------------
def dibujar_matrices_4x4(etiquetas, mat_le, mat_eb, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=160)
    datos = [
        (mat_le, "Log-euclídea sin escala ($M = M_A \\cap M_B$)"),
        (mat_eb, "Ebin normalizada ($M = M_A \\cap M_B$)"),
    ]
    for ax, (M, titulo) in zip(axes, datos):
        im = ax.imshow(M, cmap="YlGnBu", vmin=0.0)
        ax.set_xticks(range(len(etiquetas)))
        ax.set_yticks(range(len(etiquetas)))
        ax.set_xticklabels(etiquetas)
        ax.set_yticklabels(etiquetas)
        ax.set_title(titulo, fontsize=10)
        for i in range(len(etiquetas)):
            for j in range(len(etiquetas)):
                ax.text(
                    j, i, f"{M[i, j]:.3f}",
                    ha="center", va="center",
                    color="white" if M[i, j] > 0.6 * np.max(M) else "black",
                    fontsize=9,
                )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_dir / "figura_fase3_matriz4x4.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Programa principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fase 3 (2D): Matriz de distancias 4x4 (A0, A1, B0, B1)"
    )
    parser.add_argument(
        "--dai-repo",
        type=str,
        default=str(Path(__file__).resolve().parent / "dai_repo_2d"),
    )
    parser.add_argument(
        "--dai-pair",
        type=str,
        nargs=2,
        default=None,
        help="Dos muestras dentro de dai_repo_2d/Brains (ej: cos sin)",
    )
    parser.add_argument("--input-a", type=str, default=None, help="Archivo .npz del sujeto A")
    parser.add_argument("--input-b", type=str, default=None, help="Archivo .npz del sujeto B")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "fase3"),
    )
    parser.add_argument("--epochs", type=int, default=1001)
    parser.add_argument("--lr", type=float, default=1e-2)
    args = parser.parse_args()

    if not args.dai_pair and not (args.input_a and args.input_b):
        parser.error("Indica --dai-pair A B (ej: cos sin) o --input-a y --input-b (.npz).")

    dai_repo = Path(args.dai_repo).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(dai_repo / "Scripts"))
    sys.path.insert(0, str(dai_repo / "Packages"))

    dist_mod = import_module("01_distancias")
    mod02 = import_module("02_entrenar_semillas")
    from model import DenseED
    from util import riemann, tensors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo activo: {device}")
    if device.type == "cuda":
        if hasattr(torch, "set_default_device"):
            torch.set_default_device("cuda")
        else:
            torch.set_default_tensor_type("torch.cuda.FloatTensor")

    # 1. Cargamos A y B con la misma función
    if args.dai_pair:
        nombre_a, nombre_b = args.dai_pair
        vA, mA_t, mA = cargar_desde_dai(dai_repo, nombre_a, device)
        vB, mB_t, mB = cargar_desde_dai(dai_repo, nombre_b, device)
    else:
        nombre_a, nombre_b = Path(args.input_a).stem, Path(args.input_b).stem
        vA, mA_t, mA = cargar_desde_npz(Path(args.input_a), device)
        vB, mB_t, mB = cargar_desde_npz(Path(args.input_b), device)

    assert mA.shape == mB.shape, f"Rejillas distintas: A={mA.shape}, B={mB.shape}"
    M_comun = mA & mB
    cobertura_a = 100.0 * M_comun.sum() / max(mA.sum(), 1)
    cobertura_b = 100.0 * M_comun.sum() / max(mB.sum(), 1)
    print(
        f"A={nombre_a} ({mA.sum()} px) | B={nombre_b} ({mB.sum()} px) | "
        f"Intersección M={M_comun.sum()} px (cobertura A={cobertura_a:.1f}%, B={cobertura_b:.1f}%)"
    )
    assert M_comun.sum() > 0, "La intersección M = M_A ∩ M_B está vacía"

    # 2. Entrenamos los 4 ajustes: A0, A1, B0, B1
    especificaciones = [
        ("A0", 0, vA, mA_t),
        ("A1", 1, vA, mA_t),
        ("B0", 0, vB, mB_t),
        ("B1", 1, vB, mB_t),
    ]
    etiquetas = [e[0] for e in especificaciones]
    campos = {}
    residuos = {}
    for etq, seed, v_t, m_t in especificaciones:
        g_fin, rel_fin = entrenar_ajuste(
            etiqueta=etq,
            seed=seed,
            vector_lin=v_t,
            mask=m_t,
            epochs=args.epochs,
            lr=args.lr,
            output_dir=output_dir,
            DenseED_cls=DenseED,
            tensors_mod=tensors,
            riemann_mod=riemann,
            mod02=mod02,
            device=device,
        )
        campos[etq] = g_fin
        residuos[etq] = rel_fin

    # 3. Calculamos TODAS las distancias sobre la máscara común M = M_A ∩ M_B
    n = len(etiquetas)
    mat_le = np.zeros((n, n), dtype=np.float64)
    mat_eb = np.zeros((n, n), dtype=np.float64)
    filas = []

    for i in range(n):
        for j in range(i + 1, n):
            ea, eb = etiquetas[i], etiquetas[j]
            d_le, a_opt = dist_mod.dist_log_euclidea(
                campos[ea], campos[eb], M_comun, quitar_escala=True
            )
            d_eb = dist_mod.dist_ebin_2d(
                campos[ea], campos[eb], M_comun, area_pixel=1.0, normalizar_volumen=True
            )
            mat_le[i, j] = mat_le[j, i] = d_le
            mat_eb[i, j] = mat_eb[j, i] = d_eb
            tipo = "mismo_sujeto" if ea[0] == eb[0] else "sujetos_distintos"
            filas.append(
                {
                    "par": f"{ea}-{eb}",
                    "tipo": tipo,
                    "d_le_scale_free": d_le,
                    "a_opt": a_opt,
                    "d_ebin_norm": d_eb,
                }
            )

    # Guardamos CSV
    with open(output_dir / "matriz_4x4.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["par", "tipo", "d_le_scale_free", "a_opt", "d_ebin_norm"])
        w.writeheader()
        w.writerows(filas)

    # 4. Criterio de separación completa del Plan:
    #    max(D(A0,A1), D(B0,B1)) < min(D(Ai, Bj))
    def evaluar_separacion(nombre_dist, M):
        intra = max(M[0, 1], M[2, 3])
        inter = min(M[0, 2], M[0, 3], M[1, 2], M[1, 3])
        separado = bool(intra < inter)
        print(
            f"  [{nombre_dist}] max_intra={intra:.4f} | min_inter={inter:.4f} | "
            f"¿Separación completa? -> {'SÍ' if separado else 'NO'}"
        )
        return {"max_intra": float(intra), "min_inter": float(inter), "separacion_completa": separado}

    print("\n================ RESUMEN FASE 3 (sobre M = M_A ∩ M_B) ================")
    sep_le = evaluar_separacion("Log-euclídea sin escala", mat_le)
    sep_eb = evaluar_separacion("Ebin normalizada", mat_eb)

    resumen = {
        "sujeto_A": nombre_a,
        "sujeto_B": nombre_b,
        "mask_A_pixels": int(mA.sum()),
        "mask_B_pixels": int(mB.sum()),
        "mask_comun_pixels": int(M_comun.sum()),
        "cobertura_A_pct": cobertura_a,
        "cobertura_B_pct": cobertura_b,
        "residuos_relativos_finales": residuos,
        "separacion_log_euclidea": sep_le,
        "separacion_ebin": sep_eb,
    }
    with open(output_dir / "resumen_fase3.json", "w") as f:
        json.dump(resumen, f, indent=2)

    dibujar_matrices_4x4(etiquetas, mat_le, mat_eb, output_dir)
    print(f"\nTodo guardado en: {output_dir}")


if __name__ == "__main__":
    main()
