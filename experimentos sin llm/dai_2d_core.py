"""
dai_2d_core.py
--------------
Implementación limpia en PyTorch + NumPy puros de los componentes 2D oficiales de
Dai et al. (IPMI 2023, repositorio `aarentai/Metric-Cnn-2D-IPMI`):

  1. `DenseED`: arquitectura encoder-decoder convolucional densa 2D (copiada fielmente
     de `Scripts/model.py` sin importar matplotlib).
  2. `lin2mat_2d`: empaquetado de 3 canales (s00, s01, s11) en matriz simétrica 2x2
     (idéntico a `Packages/util/tensors.py:lin2mat`, respetando `u.device`).
  3. `matrix_exp_2d_safe`: exponencial matricial cerrada 2x2 `g = exp(s)` (idéntica a
     `Scripts/pde.py:matrix_exp_2d`, compatible con CPU/CUDA y estable en q -> 0).
  4. `covariant_derivative_2d`: derivada covariante de Levi-Civita por diferencias
     finitas centrales de orden 2 (idéntica a `Packages/util/riemann.py` + `diff.py`,
     respetando `device` sin necesitar `torch.set_default_device`).
  5. `cargar_muestra_dai` y `leer_nhdr_raw`: lectura directa en NumPy puro de los
     archivos `.nhdr`/`.raw` de `dai_repo_2d/Brains` y erosión de borde por laplaciano
     discreto (reproduce exactamente los 3.063 píxeles del corte HCP 100610 sin
     depender de `SimpleITK`, `scikit-image`, `lazy_import` ni `numba`).
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Lectura de archivos NRRD (.nhdr + .raw) en NumPy puro
# ---------------------------------------------------------------------------
_NRRD_DTYPES = {
    "float": "<f4",
    "double": "<f8",
    "short": "<i2",
    "int": "<i4",
    "uchar": "|u1",
    "unsigned char": "|u1",
}


def leer_nhdr_raw(nhdr_path: Path) -> np.ndarray:
    """
    Lee un par `.nhdr` + `.raw` (encoding: raw, endian: little) y devuelve un
    array con la misma convención de ejes que `SimpleITK.GetArrayFromImage`:
    invierte `sizes` (orden C equivalente al orden Fortran de NRRD).
    """
    nhdr_path = Path(nhdr_path)
    header = {}
    with open(nhdr_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" in line and not line.startswith("#"):
                k, v = line.split(":", 1)
                header[k.strip().lower()] = v.strip()

    sizes = [int(x) for x in header["sizes"].split()]
    endian = ">" if header.get("endian", "little").lower() == "big" else "<"
    base_dt = _NRRD_DTYPES[header["type"].lower()]
    dt = np.dtype(endian + base_dt[1:]) if base_dt[0] in "<>" else np.dtype(base_dt)

    raw_file = nhdr_path.parent / header["data file"]
    data = np.fromfile(raw_file, dtype=dt)
    return data.reshape(sizes[::-1])


def cargar_muestra_dai(dai_repo: Path, sample_name: str, device: torch.device):
    """
    Replica bit a bit `dai_repo_2d/Scripts/dataset.py:ImageDataset.__getitem__`:
      - vector_field: (H, W, 2) -> permute(2, 0, 1) * 1000.0 -> (2, H, W)
      - mask:         (W, H)    -> transpose(1, 0)           -> (H, W)
      - boundary_mask: laplaciano discreto de 4 vecinos > 0 (idéntico a
        `skimage.filters.laplace(mask) > 0`), que deja exactamente 3.063 píxeles
        en el corte HCP 100610.
    """
    dai_repo = Path(dai_repo)
    vf_path = dai_repo / "Brains" / str(sample_name) / f"{sample_name}_vector_field.nhdr"
    mk_path = dai_repo / "Brains" / str(sample_name) / f"{sample_name}_filt_mask.nhdr"

    vf_np = leer_nhdr_raw(vf_path).astype(np.float32)          # (H, W, 2)
    vector_field = torch.from_numpy(np.transpose(vf_np, (2, 0, 1)) * 1000.0).to(device)

    mk_np = leer_nhdr_raw(mk_path).T.astype(np.float64)        # (H, W)
    # Laplaciano discreto con condición de contorno 'edge' (idéntico a skimage.filters.laplace)
    mk_pad = np.pad(mk_np, 1, mode="edge")
    lap = (
        4.0 * mk_np
        - mk_pad[2:, 1:-1]
        - mk_pad[:-2, 1:-1]
        - mk_pad[1:-1, 2:]
        - mk_pad[1:-1, :-2]
    )
    boundary = (lap > 0.0).astype(np.float64)
    mask_clean = np.clip(mk_np - boundary, 0.0, 1.0).astype(np.float32)
    mask_t = torch.from_numpy(mask_clean).to(device)
    return vector_field, mask_t


# ---------------------------------------------------------------------------
# 2. Operadores geométricos 2D en PyTorch puro (idénticos a Dai et al.)
# ---------------------------------------------------------------------------
def lin2mat_2d(u: torch.Tensor) -> torch.Tensor:
    """
    Convierte `u` de forma (3, H, W) en un campo de matrices simétricas 2x2
    de forma (H, W, 2, 2): [[u0, u1], [u1, u2]].
    """
    assert u.ndim == 3 and u.shape[0] == 3, f"Se esperaba (3, H, W), recibido {u.shape}"
    row0 = torch.stack((u[0], u[1]), dim=-1)
    row1 = torch.stack((u[1], u[2]), dim=-1)
    return torch.stack((row0, row1), dim=-2)


def matrix_exp_2d_safe(A: torch.Tensor) -> torch.Tensor:
    """
    Exponencial matricial cerrada 2x2: g = exp(A) para A simétrica (..., 2, 2).
    Estable cuando q -> 0 y compatible con cualquier dispositivo (CPU o CUDA).
    """
    I = torch.zeros_like(A)
    I[..., 0, 0] = 1.0
    I[..., 1, 1] = 1.0

    s = 0.5 * (A[..., 0, 0] + A[..., 1, 1]).unsqueeze(-1).unsqueeze(-1)
    neg_det = torch.clamp(-torch.linalg.det(A - s * I), min=0.0)
    q = torch.sqrt(neg_det).unsqueeze(-1).unsqueeze(-1)

    eps = 1e-6
    q_safe = torch.where(q > eps, q, torch.ones_like(q))
    sinhc = torch.where(q > eps, torch.sinh(q_safe) / q_safe, 1.0 + (q ** 2) / 6.0)

    return torch.exp(s) * ((torch.cosh(q) - s * sinhc) * I + sinhc * A)


def _central_diff_2d(tensor: torch.Tensor, direction: int) -> torch.Tensor:
    """
    Diferencia finita central de orden 2 (idéntica a `diff.get_first_order_derivative`
    con `accuracy=2` en Dai et al.).
    """
    return 0.5 * (torch.roll(tensor, -1, dims=direction) - torch.roll(tensor, 1, dims=direction))


def covariant_derivative_2d(vector_lin: torch.Tensor, metric_mat: torch.Tensor) -> torch.Tensor:
    """
    Calcula nabla_v^g v para:
      - vector_lin: (2, H, W)
      - metric_mat: (H, W, 2, 2)
    Replica exactamente `Packages/util/riemann.py:covariant_derivative_2d` con accuracy=2.
    """
    tensor_mat = torch.linalg.inv(metric_mat)  # g^{-1}, (H, W, 2, 2)

    go11, go12 = metric_mat[..., 0, 0], metric_mat[..., 0, 1]
    go21, go22 = metric_mat[..., 1, 0], metric_mat[..., 1, 1]
    gi11, gi12 = tensor_mat[..., 0, 0], tensor_mat[..., 0, 1]
    gi21, gi22 = tensor_mat[..., 1, 0], tensor_mat[..., 1, 1]

    d1_go11 = _central_diff_2d(go11, 0)
    d1_go12 = _central_diff_2d(go12, 0)
    d1_go21 = _central_diff_2d(go21, 0)
    d1_go22 = _central_diff_2d(go22, 0)
    d2_go11 = _central_diff_2d(go11, 1)
    d2_go12 = _central_diff_2d(go12, 1)
    d2_go21 = _central_diff_2d(go21, 1)
    d2_go22 = _central_diff_2d(go22, 1)

    gamma1 = torch.zeros_like(metric_mat)
    gamma2 = torch.zeros_like(metric_mat)
    gamma1[..., 0, 0] = 0.5 * (gi11 * d1_go11 + gi12 * (2.0 * d1_go12 - d2_go11))
    gamma1[..., 0, 1] = 0.5 * (gi11 * (d1_go21 + d2_go11 - d1_go12) + gi12 * d1_go22)
    gamma1[..., 1, 0] = 0.5 * (gi11 * d2_go11 + gi12 * (d2_go12 + d1_go22 - d2_go21))
    gamma1[..., 1, 1] = 0.5 * (gi11 * (2.0 * d2_go21 - d1_go22) + gi12 * d2_go22)

    gamma2[..., 0, 0] = 0.5 * (gi21 * d1_go11 + gi22 * (2.0 * d1_go12 - d2_go11))
    gamma2[..., 0, 1] = 0.5 * (gi21 * (d1_go21 + d2_go11 - d1_go12) + gi22 * d1_go22)
    gamma2[..., 1, 0] = 0.5 * (gi21 * d2_go11 + gi22 * (d2_go12 + d1_go22 - d2_go21))
    gamma2[..., 1, 1] = 0.5 * (gi21 * (2.0 * d2_go21 - d1_go22) + gi22 * d2_go22)

    v1, v2 = vector_lin[0], vector_lin[1]
    dv = torch.zeros((*vector_lin.shape[1:], 2, 2), dtype=vector_lin.dtype, device=vector_lin.device)
    dv[..., 0, 0] = _central_diff_2d(v1, 0)
    dv[..., 0, 1] = _central_diff_2d(v1, 1)
    dv[..., 1, 0] = _central_diff_2d(v2, 0)
    dv[..., 1, 1] = _central_diff_2d(v2, 1)

    dvv = torch.einsum("...ij,j...->i...", dv, vector_lin)
    vg0 = torch.einsum("i...,i...->...", vector_lin, torch.einsum("...ij,j...->i...", gamma1, vector_lin))
    vg1 = torch.einsum("i...,i...->...", vector_lin, torch.einsum("...ij,j...->i...", gamma2, vector_lin))
    return dvv + torch.stack((vg0, vg1), dim=0)


# ---------------------------------------------------------------------------
# 3. Arquitectura DenseED 2D oficial de Dai et al. (`Scripts/model.py`)
# ---------------------------------------------------------------------------
class _UpsamplingNearest2d(nn.Module):
    def __init__(self, scale_factor=2.0):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")


class _UpsamplingBilinear2d(nn.Module):
    def __init__(self, scale_factor=2.0):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode="bilinear", align_corners=True)


class _DenseLayer(nn.Sequential):
    def __init__(self, in_features, growth_rate, drop_rate=0.0, bn_size=8, bottleneck=False):
        super().__init__()
        if bottleneck and in_features > bn_size * growth_rate:
            self.add_module("norm1", nn.BatchNorm2d(in_features))
            self.add_module("relu1", nn.ReLU(inplace=True))
            self.add_module("conv1", nn.Conv2d(in_features, bn_size * growth_rate, kernel_size=1, stride=1, bias=False))
            self.add_module("norm2", nn.BatchNorm2d(bn_size * growth_rate))
            self.add_module("relu2", nn.ReLU(inplace=True))
            self.add_module("conv2", nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False))
        else:
            self.add_module("norm1", nn.BatchNorm2d(in_features))
            self.add_module("relu1", nn.ReLU(inplace=True))
            self.add_module("conv1", nn.Conv2d(in_features, growth_rate, kernel_size=3, stride=1, padding=1, bias=False))
        if drop_rate > 0:
            self.add_module("dropout", nn.Dropout2d(p=drop_rate))

    def forward(self, x):
        y = super().forward(x)
        return torch.cat([x, y], 1)


class _DenseBlock(nn.Sequential):
    def __init__(self, num_layers, in_features, growth_rate, drop_rate, bn_size=4, bottleneck=False):
        super().__init__()
        for i in range(num_layers):
            layer = _DenseLayer(
                in_features + i * growth_rate,
                growth_rate,
                drop_rate=drop_rate,
                bn_size=bn_size,
                bottleneck=bottleneck,
            )
            self.add_module(f"denselayer{i + 1}", layer)


class _Transition(nn.Sequential):
    def __init__(self, in_features, out_features, down, bottleneck=True, drop_rate=0, upsample="nearest"):
        super().__init__()
        self.add_module("norm1", nn.BatchNorm2d(in_features))
        self.add_module("relu1", nn.ReLU(inplace=True))
        if down:
            if bottleneck:
                self.add_module("conv1", nn.Conv2d(in_features, out_features, kernel_size=1, stride=1, padding=0, bias=False))
                if drop_rate > 0:
                    self.add_module("dropout1", nn.Dropout2d(p=drop_rate))
                self.add_module("norm2", nn.BatchNorm2d(out_features))
                self.add_module("relu2", nn.ReLU(inplace=True))
                self.add_module("conv2", nn.Conv2d(out_features, out_features, kernel_size=3, stride=2, padding=1, bias=False))
                if drop_rate > 0:
                    self.add_module("dropout2", nn.Dropout2d(p=drop_rate))
            else:
                self.add_module("conv1", nn.Conv2d(in_features, out_features, kernel_size=3, stride=2, padding=1, bias=False))
                if drop_rate > 0:
                    self.add_module("dropout1", nn.Dropout2d(p=drop_rate))
        else:
            if bottleneck:
                self.add_module("conv1", nn.Conv2d(in_features, out_features, kernel_size=1, stride=1, padding=0, bias=False))
                if drop_rate > 0:
                    self.add_module("dropout1", nn.Dropout2d(p=drop_rate))
                self.add_module("norm2", nn.BatchNorm2d(out_features))
                self.add_module("relu2", nn.ReLU(inplace=True))
                if upsample is None:
                    self.add_module("convT2", nn.ConvTranspose2d(out_features, out_features, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False))
                elif upsample == "bilinear":
                    self.add_module("upsample", _UpsamplingBilinear2d(scale_factor=2))
                    self.add_module("conv2", nn.Conv2d(out_features, out_features, 3, 1, 1, bias=False))
                elif upsample == "nearest":
                    self.add_module("upsample", _UpsamplingNearest2d(scale_factor=2))
                    self.add_module("conv2", nn.Conv2d(out_features, out_features, 3, 1, 1, bias=False))
                if drop_rate > 0:
                    self.add_module("dropout2", nn.Dropout2d(p=drop_rate))
            else:
                self.add_module("convT1", nn.ConvTranspose2d(out_features, out_features, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False))
                if drop_rate > 0:
                    self.add_module("dropout1", nn.Dropout2d(p=drop_rate))


def _last_decoding(in_features, out_channels, bias=False, drop_rate=0.0, upsample="nearest"):
    last_up = nn.Sequential()
    last_up.add_module("norm1", nn.BatchNorm2d(in_features))
    last_up.add_module("relu1", nn.ReLU(True))
    last_up.add_module("conv1", nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1, bias=False))
    if drop_rate > 0.0:
        last_up.add_module("dropout1", nn.Dropout2d(p=drop_rate))
    last_up.add_module("norm2", nn.BatchNorm2d(in_features // 2))
    last_up.add_module("relu2", nn.ReLU(True))
    if upsample == "nearest":
        last_up.add_module("upsample", _UpsamplingNearest2d(scale_factor=2))
    elif upsample == "bilinear":
        last_up.add_module("upsample", _UpsamplingBilinear2d(scale_factor=2))
    last_up.add_module("conv2", nn.Conv2d(in_features // 2, in_features // 4, kernel_size=3, stride=1, padding=1, bias=bias))
    last_up.add_module("norm3", nn.BatchNorm2d(in_features // 4))
    last_up.add_module("relu3", nn.ReLU(True))
    last_up.add_module("conv3", nn.Conv2d(in_features // 4, out_channels, kernel_size=5, stride=1, padding=2, bias=bias))
    return last_up


class DenseED(nn.Module):
    """Arquitectura DenseED 2D exacta de Dai et al. (`Scripts/model.py`)."""

    def __init__(
        self,
        in_channels=2,
        out_channels=3,
        imsize=100,
        blocks=(6, 8, 6),
        growth_rate=16,
        init_features=48,
        drop_rate=0,
        bn_size=8,
        bottleneck=False,
        out_activation=None,
        upsample="nearest",
    ):
        super().__init__()
        blocks = list(blocks)
        if len(blocks) > 1 and len(blocks) % 2 == 0:
            raise ValueError(f"blocks debe tener longitud impar, recibido {blocks}")
        enc_block_layers = blocks[: len(blocks) // 2]
        dec_block_layers = blocks[len(blocks) // 2 :]

        self.features = nn.Sequential()
        pad = 3 if imsize % 2 == 0 else 2
        self.features.add_module(
            "In_conv",
            nn.Conv2d(in_channels, init_features, kernel_size=7, stride=2, padding=pad, bias=False),
        )
        num_features = init_features
        for i, num_layers in enumerate(enc_block_layers):
            block = _DenseBlock(
                num_layers=num_layers,
                in_features=num_features,
                bn_size=bn_size,
                growth_rate=growth_rate,
                drop_rate=drop_rate,
                bottleneck=bottleneck,
            )
            self.features.add_module(f"EncBlock{i + 1}", block)
            num_features += num_layers * growth_rate
            trans_down = _Transition(
                in_features=num_features,
                out_features=num_features // 2,
                down=True,
                drop_rate=drop_rate,
            )
            self.features.add_module(f"TransDown{i + 1}", trans_down)
            num_features //= 2

        for i, num_layers in enumerate(dec_block_layers):
            block = _DenseBlock(
                num_layers=num_layers,
                in_features=num_features,
                bn_size=bn_size,
                growth_rate=growth_rate,
                drop_rate=drop_rate,
                bottleneck=bottleneck,
            )
            self.features.add_module(f"DecBlock{i + 1}", block)
            num_features += num_layers * growth_rate
            if i < len(dec_block_layers) - 1:
                trans_up = _Transition(
                    in_features=num_features,
                    out_features=num_features // 2,
                    down=False,
                    drop_rate=drop_rate,
                    upsample=upsample,
                )
                self.features.add_module(f"TransUp{i + 1}", trans_up)
                num_features //= 2

        self.features.add_module(
            "LastTransUp",
            _last_decoding(num_features, out_channels, drop_rate=drop_rate, upsample=upsample),
        )

    def forward(self, x):
        return self.features(x)
