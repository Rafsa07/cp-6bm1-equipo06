"""Utilidades compartidas para las versiones V1, V2 y V3 del proyecto MLP.

Incluye:
- Definición de la arquitectura MLP configurable (small, medium, large).
- Carga determinista de Fashion-MNIST en modo DataLoader (PIL) o Tensor precargado en RAM.
- Evaluación en conjunto de prueba (loss y accuracy).
- Cálculo analítico de FLOPs e intensidad aritmética para análisis Roofline.
- Inspección de hardware y versiones de dependencias.
"""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torchvision import datasets, transforms

# Arquitecturas MLP disponibles para variar el tamaño del problema
ARCHITECTURES: Dict[str, Tuple[int, ...]] = {
    "small": (256, 128),          # 235,146 parámetros (línea base original del equipo)
    "medium": (512, 256),         # 535,818 parámetros
    "large": (1024, 512, 256),    # 1,462,538 parámetros
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_data_dir(data_dir: Optional[str] = None) -> Path:
    """Resuelve la carpeta donde se almacena Fashion-MNIST (Proyecto/data)."""
    if data_dir is not None:
        return Path(data_dir).resolve()
    default_dir = PROJECT_ROOT / "data"
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir


def enforce_single_thread() -> None:
    """Fuerza ejecución estrictamente monohilo en CPU para evitar paralelismo oculto."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Ya fue inicializado previamente en el proceso
        pass


def set_seed(seed: int = 42) -> None:
    """Fija semillas para reproducibilidad exacta entre V1, V2 y V3."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    """Perceptrón Multicapa (MLP) para clasificación de Fashion-MNIST (28x28 -> 10 clases)."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (256, 128),
        input_dim: int = 28 * 28,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.hidden_dims = tuple(hidden_dims)
        self.input_dim = input_dim
        self.num_classes = num_classes

        layers: List[nn.Module] = [nn.Flatten()]
        in_features = input_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            in_features = h
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(arch: str = "small", seed: int = 42) -> MLP:
    """Construye un MLP con pesos iniciales deterministas."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Arquitectura desconocida '{arch}'. Opciones: {list(ARCHITECTURES)}")
    set_seed(seed)
    return MLP(hidden_dims=ARCHITECTURES[arch])


def count_parameters(model: nn.Module) -> int:
    """Retorna el número total de parámetros entrenables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_fashion_mnist_datasets(
    data_dir: Optional[str] = None,
    num_samples: Optional[int] = None,
):
    """Carga Fashion-MNIST como objetos torchvision.datasets (transformación PIL bajo demanda)."""
    root = str(resolve_data_dir(data_dir))
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    train_ds = datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)
    if num_samples is not None and num_samples < len(train_ds):
        train_ds = Subset(train_ds, list(range(num_samples)))
    return train_ds, test_ds


def load_fashion_mnist_tensors(
    data_dir: Optional[str] = None,
    num_samples: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carga Fashion-MNIST normalizado en [-1, 1] como tensores contiguos en RAM.

    Matemáticamente equivalente a transforms.ToTensor() + transforms.Normalize((0.5,), (0.5,)),
    eliminando el cuello de botella de conversión PIL por muestra en cada época.
    """
    root = str(resolve_data_dir(data_dir))
    train_raw = datasets.FashionMNIST(root=root, train=True, download=True)
    test_raw = datasets.FashionMNIST(root=root, train=False, download=True)

    # Normalización idéntica: (x / 255.0 - 0.5) / 0.5
    x_train = (train_raw.data.float().div_(255.0).sub_(0.5).div_(0.5)).unsqueeze(1).contiguous()
    y_train = train_raw.targets.long().contiguous()

    x_test = (test_raw.data.float().div_(255.0).sub_(0.5).div_(0.5)).unsqueeze(1).contiguous()
    y_test = test_raw.targets.long().contiguous()

    if num_samples is not None and num_samples < x_train.shape[0]:
        x_train = x_train[:num_samples].contiguous()
        y_train = y_train[:num_samples].contiguous()

    return x_train, y_train, x_test, y_test


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 1024,
    device: torch.device | str = "cpu",
) -> Tuple[float, float]:
    """Evalúa pérdida promedio y exactitud (accuracy %) sobre el conjunto de prueba."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = x_test.shape[0]

    for start in range(0, total, batch_size):
        xb = x_test[start : start + batch_size].to(device)
        yb = y_test[start : start + batch_size].to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item()
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def compute_mlp_flops_per_sample(
    arch: str = "small",
    input_dim: int = 28 * 28,
    num_classes: int = 10,
) -> Dict[str, int]:
    """Calcula FLOPs analíticos exactos (forward y backward) por muestra para el MLP.

    En cada capa lineal (d_in -> d_out):
    - Forward GEMM: 2 * d_in * d_out FLOPs (+ d_out bias)
    - Backward gradiente de pesos dW: 2 * d_in * d_out FLOPs
    - Backward gradiente de entrada dX (excepto primera capa): 2 * d_in * d_out FLOPs
    """
    dims = [input_dim, *ARCHITECTURES[arch], num_classes]
    fwd_flops = 0
    bwd_flops = 0
    for idx in range(len(dims) - 1):
        d_in, d_out = dims[idx], dims[idx + 1]
        gemm = 2 * d_in * d_out
        fwd_flops += gemm + d_out
        # dW siempre se calcula; dX solo se propaga hacia capas anteriores (idx > 0)
        bwd_flops += gemm + (gemm if idx > 0 else 0)
    return {
        "forward_flops_per_sample": fwd_flops,
        "backward_flops_per_sample": bwd_flops,
        "total_flops_per_sample": fwd_flops + bwd_flops,
    }


def compute_arithmetic_intensity(
    arch: str,
    batch_size: int,
    input_dim: int = 28 * 28,
    num_classes: int = 10,
    bytes_per_elem: int = 4,
) -> Dict[str, float]:
    """Estima la intensidad aritmética I = FLOPs / Bytes (float32) para el modelo Roofline.

    Considera el tráfico de memoria por mini-lote de tamaño B:
    - Pesos y sesgos: leídos en forward, leídos en backward, escritura de gradientes,
      y lectura+escritura en paso SGD (~5 * N_params * 4 bytes).
    - Activaciones e inputs: lectura de entrada + escritura/lectura de activaciones y
      gradientes por capa (~3 * B * sum(dims) * 4 bytes).
    """
    dims = [input_dim, *ARCHITECTURES[arch], num_classes]
    n_params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
    flops_info = compute_mlp_flops_per_sample(arch, input_dim, num_classes)
    batch_flops = flops_info["total_flops_per_sample"] * batch_size

    weight_bytes = 5 * n_params * bytes_per_elem
    activation_bytes = 3 * batch_size * sum(dims) * bytes_per_elem
    total_bytes = weight_bytes + activation_bytes
    intensity = batch_flops / total_bytes
    return {
        "n_params": float(n_params),
        "batch_flops": float(batch_flops),
        "total_bytes": float(total_bytes),
        "arithmetic_intensity": float(intensity),
    }


def get_epoch_permutation(num_samples: int, seed: int, epoch: int) -> torch.Tensor:
    """Genera una permutación de índices determinista idéntica para V1, V2 y V3."""
    gen = torch.Generator()
    gen.manual_seed(seed + epoch * 1009)
    return torch.randperm(num_samples, generator=gen)


def get_hardware_info() -> Dict[str, object]:
    """Recopila metadatos de hardware y software para reproducibilidad."""
    cpu_name = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if "model name" in line:
                        cpu_name = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass

    info: Dict[str, object] = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": cpu_name,
        "logical_cores": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }
    return info
