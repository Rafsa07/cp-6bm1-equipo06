"""V1 — Entrenamiento secuencial (línea base) de MLP sobre Fashion-MNIST.

Características:
- Ejecución estrictamente monohilo en CPU (OMP/MKL/OPENBLAS/torch threads = 1).
- Reproducibilidad determinista (mismas semillas y permutaciones por época que V2 y V3).
- Instrumentación de tiempos de pared con time.perf_counter() y tiempo CPU con time.process_time().
- Desglose fino por fases: carga/slicing de datos, forward+loss, backward y optimizador SGD.
- Soporte para perfilado profundo con cProfile y torch.profiler.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Forzar entorno monohilo antes de inicializar los pools internos de PyTorch/BLAS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
import torch.optim as optim

# Permitir ejecución tanto desde Proyecto/ como desde Proyecto/src/
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    ARCHITECTURES,
    build_model,
    compute_mlp_flops_per_sample,
    count_parameters,
    enforce_single_thread,
    evaluate_model,
    get_epoch_permutation,
    get_hardware_info,
    load_fashion_mnist_datasets,
    load_fashion_mnist_tensors,
)


def run_v1_training(
    arch: str = "small",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 0.01,
    seed: int = 42,
    data_mode: str = "preloaded",
    num_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
    enable_torch_profiler: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Ejecuta entrenamiento secuencial V1 y devuelve métricas completas y perfilado."""
    enforce_single_thread()
    device = torch.device("cpu")

    # 1. Carga de datos (fuera de la ventana cronometrada de entrenamiento)
    t_load_start = time.perf_counter()
    x_train, y_train, x_test, y_test = load_fashion_mnist_tensors(
        data_dir=data_dir, num_samples=num_samples
    )
    n_train = int(x_train.shape[0])

    train_loader = None
    if data_mode == "dataloader":
        train_ds, _ = load_fashion_mnist_datasets(data_dir=data_dir, num_samples=num_samples)
        gen = torch.Generator()
        gen.manual_seed(seed)
        train_loader = torch.utils.data.DataLoader(
            dataset=train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=gen,
        )
    elif data_mode != "preloaded":
        raise ValueError(f"data_mode inválido: '{data_mode}'. Usa 'preloaded' o 'dataloader'.")
    dataset_load_time = time.perf_counter() - t_load_start

    # 2. Modelo, pérdida y optimizador
    model = build_model(arch=arch, seed=seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    if verbose:
        print(
            f"=== V1 Secuencial CPU | arch={arch} ({count_parameters(model):,} params) "
            f"| N={n_train} | B={batch_size} | epochs={epochs} | mode={data_mode} ==="
        )

    epoch_records: List[Dict[str, float]] = []
    torch_prof_summary: Optional[str] = None

    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    for epoch in range(epochs):
        model.train()
        ep_start = time.perf_counter()
        running_loss = 0.0
        n_batches = 0

        data_time = 0.0
        forward_time = 0.0
        backward_time = 0.0
        optim_time = 0.0

        use_prof = enable_torch_profiler and (epoch == 0)
        prof_ctx = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                schedule=torch.profiler.schedule(wait=2, warmup=2, active=15, repeat=1),
                record_shapes=True,
                profile_memory=False,
            )
            if use_prof
            else None
        )

        if prof_ctx is not None:
            prof_ctx.__enter__()

        try:
            if data_mode == "dataloader":
                t0 = time.perf_counter()
                for images, labels in train_loader:
                    t1 = time.perf_counter()
                    data_time += t1 - t0

                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    t2 = time.perf_counter()
                    forward_time += t2 - t1

                    optimizer.zero_grad()
                    loss.backward()
                    t3 = time.perf_counter()
                    backward_time += t3 - t2

                    optimizer.step()
                    t4 = time.perf_counter()
                    optim_time += t4 - t3

                    running_loss += loss.item()
                    n_batches += 1
                    if prof_ctx is not None:
                        prof_ctx.step()
                    t0 = time.perf_counter()
            else:
                perm = get_epoch_permutation(n_train, seed=seed, epoch=epoch)
                for start in range(0, n_train, batch_size):
                    t0 = time.perf_counter()
                    idx = perm[start : start + batch_size]
                    images = x_train[idx]
                    labels = y_train[idx]
                    t1 = time.perf_counter()
                    data_time += t1 - t0

                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    t2 = time.perf_counter()
                    forward_time += t2 - t1

                    optimizer.zero_grad()
                    loss.backward()
                    t3 = time.perf_counter()
                    backward_time += t3 - t2

                    optimizer.step()
                    t4 = time.perf_counter()
                    optim_time += t4 - t3

                    running_loss += loss.item()
                    n_batches += 1
                    if prof_ctx is not None:
                        prof_ctx.step()
        finally:
            if prof_ctx is not None:
                prof_ctx.__exit__(None, None, None)
                torch_prof_summary = prof_ctx.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=15
                )

        ep_time = time.perf_counter() - ep_start
        avg_loss = running_loss / max(n_batches, 1)
        epoch_records.append(
            {
                "epoch": epoch + 1,
                "loss": avg_loss,
                "epoch_time_s": ep_time,
                "data_time_s": data_time,
                "forward_time_s": forward_time,
                "backward_time_s": backward_time,
                "optim_time_s": optim_time,
            }
        )
        if verbose:
            print(
                f"Época [{epoch + 1}/{epochs}] - Loss: {avg_loss:.6f} - Total: {ep_time:.4f} s "
                f"(Datos: {data_time:.4f}s | Fwd: {forward_time:.4f}s | "
                f"Bwd: {backward_time:.4f}s | Opt: {optim_time:.4f}s)"
            )

    total_wall_time = time.perf_counter() - wall_start
    total_cpu_time = time.process_time() - cpu_start
    cpu_over_wall = total_cpu_time / total_wall_time if total_wall_time > 0 else 0.0

    # Evaluación en conjunto de prueba (fuera del tiempo de entrenamiento)
    test_loss, test_acc = evaluate_model(model, x_test, y_test, device=device)

    flops_info = compute_mlp_flops_per_sample(arch)
    total_flops = flops_info["total_flops_per_sample"] * n_train * epochs
    gflops_s = total_flops / (total_wall_time * 1e9) if total_wall_time > 0 else 0.0

    # Suma de fases y porcentajes
    sum_data = sum(r["data_time_s"] for r in epoch_records)
    sum_fwd = sum(r["forward_time_s"] for r in epoch_records)
    sum_bwd = sum(r["backward_time_s"] for r in epoch_records)
    sum_opt = sum(r["optim_time_s"] for r in epoch_records)
    sum_other = max(0.0, total_wall_time - (sum_data + sum_fwd + sum_bwd + sum_opt))

    # Checksum de pesos para verificación exacta de equivalencia con V2/V3
    weight_checksum = sum(p.detach().double().sum().item() for p in model.parameters())

    if verbose:
        print(
            f"=== V1 Completado: {total_wall_time:.4f} s | CPU/Wall={cpu_over_wall:.2f} | "
            f"GFLOP/s={gflops_s:.2f} | Test Loss={test_loss:.4f} | Test Acc={test_acc:.2f}% ==="
        )
        if torch_prof_summary:
            print("\n--- PyTorch Profiler (Top 15 operadores CPU, Época 1) ---")
            print(torch_prof_summary)

    return {
        "version": "V1_sequential",
        "arch": arch,
        "hidden_dims": list(ARCHITECTURES[arch]),
        "n_params": count_parameters(model),
        "data_mode": data_mode,
        "num_samples": n_train,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "num_workers": 1,
        "dataset_load_time_s": dataset_load_time,
        "total_wall_time_s": total_wall_time,
        "total_cpu_time_s": total_cpu_time,
        "cpu_over_wall": cpu_over_wall,
        "mean_epoch_time_s": total_wall_time / epochs,
        "throughput_samples_s": (n_train * epochs) / total_wall_time,
        "gflops_s": gflops_s,
        "final_train_loss": epoch_records[-1]["loss"],
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "weight_checksum": weight_checksum,
        "phase_totals_s": {
            "data": sum_data,
            "forward": sum_fwd,
            "backward": sum_bwd,
            "optimizer": sum_opt,
            "other": sum_other,
        },
        "phase_pct": {
            "data": 100.0 * sum_data / total_wall_time,
            "forward": 100.0 * sum_fwd / total_wall_time,
            "backward": 100.0 * sum_bwd / total_wall_time,
            "optimizer": 100.0 * sum_opt / total_wall_time,
            "other": 100.0 * sum_other / total_wall_time,
        },
        "epoch_records": epoch_records,
        "torch_profiler_table": torch_prof_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V1 — Entrenamiento secuencial MLP (Fashion-MNIST)")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), default="small")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-mode", choices=["preloaded", "dataloader"], default="preloaded")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--cprofile", action="store_true", help="Ejecuta cProfile y muestra top 20 funciones")
    parser.add_argument("--torch-profiler", action="store_true", help="Ejecuta torch.profiler en época 1")
    parser.add_argument("--save-json", type=str, default=None, help="Ruta para guardar métricas en JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cprofile_text = None
    if args.cprofile:
        pr = cProfile.Profile()
        pr.enable()
        result = run_v1_training(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            data_mode=args.data_mode,
            num_samples=args.num_samples,
            data_dir=args.data_dir,
            enable_torch_profiler=args.torch_profiler,
            verbose=True,
        )
        pr.disable()
        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
        ps.print_stats(20)
        cprofile_text = s.getvalue()
        print("\n--- cProfile (Top 20 por tiempo acumulado) ---")
        print(cprofile_text)
        result["cprofile_top20"] = cprofile_text
    else:
        result = run_v1_training(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            data_mode=args.data_mode,
            num_samples=args.num_samples,
            data_dir=args.data_dir,
            enable_torch_profiler=args.torch_profiler,
            verbose=True,
        )

    result["hardware"] = get_hardware_info()

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Resultados guardados en: {out_path}")


if __name__ == "__main__":
    main()
