"""V2 — Paralelismo de datos en memoria compartida (CPU) con torch.multiprocessing.

Diseño (Método de Foster aplicado a memoria compartida):
- Particionamiento: cada mini-lote global de tamaño B se divide en P sub-lotes disjuntos
  de tamaño B/P (paralelismo de datos). El dataset completo y las permutaciones por época
  residen en memoria compartida (share_memory_()) sin duplicación entre procesos.
- Comunicación (All-Reduce síncrono BSP en memoria compartida):
  Cada proceso r calcula su gradiente local (usando CrossEntropyLoss(reduction='sum') / B_global,
  garantizando equivalencia matemática exacta con V1 incluso en lotes parciales), lo empaqueta
  en su fila dedicada de un búfer plano compartido `shared_grads[r]` (sin contención de locks),
  sincroniza en Barrera 1, ejecuta una reducción paralela por bloques (Reduce-Scatter) hacia
  `shared_reduced`, sincroniza en Barrera 2 y actualiza su copia local del modelo con SGD.
- Mapeo: cada proceso fija estrictamente 1 hilo de cómputo (torch.set_num_threads(1)) para
  evitar sobre-suscripción (oversubscription) de núcleos en CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim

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
    load_fashion_mnist_tensors,
)


def _pack_grads(params: List[nn.Parameter], dst: torch.Tensor) -> None:
    """Empaqueta los gradientes de todos los parámetros en un vector 1D contiguo."""
    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is not None:
            dst[offset : offset + n].copy_(p.grad.view(-1))
        else:
            dst[offset : offset + n].zero_()
        offset += n


def _unpack_grads(src: torch.Tensor, params: List[nn.Parameter]) -> None:
    """Desempaqueta el vector 1D reducido en los atributos .grad de cada parámetro."""
    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = torch.empty_like(p)
        p.grad.view(-1).copy_(src[offset : offset + n])
        offset += n


def _worker_fn(
    rank: int,
    world_size: int,
    arch: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    perms: torch.Tensor,
    shared_grads: torch.Tensor,
    shared_reduced: torch.Tensor,
    shared_losses: torch.Tensor,
    shared_final_weights: torch.Tensor,
    barrier: Any,
    result_queue: Any,
) -> None:
    """Rutina ejecutada por cada proceso trabajador (rank 0 .. P-1)."""
    enforce_single_thread()

    model = build_model(arch=arch, seed=seed)
    params = list(model.parameters())
    total_params = sum(p.numel() for p in params)

    # Rangos para reducción paralela (Reduce-Scatter en memoria compartida)
    chunk = (total_params + world_size - 1) // world_size
    c0 = min(rank * chunk, total_params)
    c1 = min(c0 + chunk, total_params)

    criterion = nn.CrossEntropyLoss(reduction="sum")
    optimizer = optim.SGD(params, lr=lr)
    n_train = int(x_train.shape[0])

    # Sincronización inicial: excluye el costo de spawn/import del tiempo estacionario
    barrier.wait()
    train_start = time.perf_counter()

    epoch_records: List[Dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        ep_start = time.perf_counter()
        perm = perms[epoch]

        data_time = 0.0
        forward_time = 0.0
        backward_time = 0.0
        comm_time = 0.0
        optim_time = 0.0

        running_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            t0 = time.perf_counter()
            end = min(start + batch_size, n_train)
            global_b = end - start
            batch_idx = perm[start:end]

            # Particionamiento equilibrado del mini-lote global entre P procesos
            base = global_b // world_size
            rem = global_b % world_size
            local_start = rank * base + min(rank, rem)
            local_end = local_start + base + (1 if rank < rem else 0)
            local_n = local_end - local_start

            if local_n > 0:
                sub_idx = batch_idx[local_start:local_end]
                xb = x_train[sub_idx]
                yb = y_train[sub_idx]
            else:
                xb = None
                yb = None
            t1 = time.perf_counter()
            data_time += t1 - t0

            # Forward pass local
            optimizer.zero_grad(set_to_none=False)
            if local_n > 0:
                outputs = model(xb)
                # Dividir entre global_b hace que la suma de gradientes sea exactamente el promedio global
                loss = criterion(outputs, yb) / float(global_b)
                local_loss_val = loss.item()
            else:
                loss = None
                local_loss_val = 0.0
            t2 = time.perf_counter()
            forward_time += t2 - t1

            # Backward pass local
            if loss is not None:
                loss.backward()
            else:
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
            t3 = time.perf_counter()
            backward_time += t3 - t2

            # Comunicación síncrona (All-Reduce en memoria compartida con 2 barreras)
            _pack_grads(params, shared_grads[rank])
            shared_losses[rank] = local_loss_val

            # Barrera 1: todos los trabajadores escribieron sus gradientes locales
            barrier.wait()

            # Reducción paralela por bloques de parámetros
            if c0 < c1:
                torch.sum(shared_grads[:, c0:c1], dim=0, out=shared_reduced[c0:c1])

            # Barrera 2: el gradiente global reducido está listo para lectura
            barrier.wait()

            _unpack_grads(shared_reduced, params)
            if rank == 0:
                running_loss += float(shared_losses.sum().item())
            t4 = time.perf_counter()
            comm_time += t4 - t3

            # Actualización síncrona de pesos (idéntica en todos los procesos)
            optimizer.step()
            t5 = time.perf_counter()
            optim_time += t5 - t4
            n_batches += 1

        # Sincronizar fin de época para medición consistente
        barrier.wait()
        ep_time = time.perf_counter() - ep_start

        if rank == 0:
            epoch_records.append(
                {
                    "epoch": epoch + 1,
                    "loss": running_loss / max(n_batches, 1),
                    "epoch_time_s": ep_time,
                    "data_time_s": data_time,
                    "forward_time_s": forward_time,
                    "backward_time_s": backward_time,
                    "comm_time_s": comm_time,
                    "optim_time_s": optim_time,
                }
            )

    train_wall_time = time.perf_counter() - train_start

    if rank == 0:
        # Exportar pesos finales al proceso principal vía memoria compartida
        offset = 0
        for p in params:
            n = p.numel()
            shared_final_weights[offset : offset + n].copy_(p.detach().view(-1))
            offset += n

        result_queue.put(
            {
                "train_wall_time_s": train_wall_time,
                "epoch_records": epoch_records,
            }
        )


def _worker_reps_fn(
    rank: int,
    world_size: int,
    arch: str,
    epochs: int,
    reps: int,
    batch_size: int,
    lr: float,
    seed: int,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    perms: torch.Tensor,
    shared_grads: torch.Tensor,
    shared_reduced: torch.Tensor,
    shared_losses: torch.Tensor,
    shared_final_weights: torch.Tensor,
    barrier: Any,
    result_queue: Any,
) -> None:
    """Ejecuta 1 calentamiento (1 época) + R repeticiones independientes en el mismo pool."""
    enforce_single_thread()
    n_train = int(x_train.shape[0])

    # Sincronización inicial tras spawn
    barrier.wait()

    # Corrida r=0: calentamiento (1 época descartada) + R repeticiones válidas
    rep_outputs: List[Dict[str, Any]] = []
    for rep_idx in range(0, reps + 1):
        n_ep = 1 if rep_idx == 0 else epochs
        model = build_model(arch=arch, seed=seed)
        params = list(model.parameters())
        total_params = sum(p.numel() for p in params)
        chunk = (total_params + world_size - 1) // world_size
        c0 = min(rank * chunk, total_params)
        c1 = min(c0 + chunk, total_params)

        criterion = nn.CrossEntropyLoss(reduction="sum")
        optimizer = optim.SGD(params, lr=lr)

        barrier.wait()
        train_start = time.perf_counter()
        epoch_records: List[Dict[str, float]] = []

        for epoch in range(n_ep):
            model.train()
            ep_start = time.perf_counter()
            perm = perms[epoch]

            data_time = forward_time = backward_time = comm_time = optim_time = 0.0
            running_loss = 0.0
            n_batches = 0

            for start in range(0, n_train, batch_size):
                t0 = time.perf_counter()
                end = min(start + batch_size, n_train)
                global_b = end - start
                batch_idx = perm[start:end]

                base = global_b // world_size
                rem = global_b % world_size
                local_start = rank * base + min(rank, rem)
                local_end = local_start + base + (1 if rank < rem else 0)
                local_n = local_end - local_start

                if local_n > 0:
                    sub_idx = batch_idx[local_start:local_end]
                    xb = x_train[sub_idx]
                    yb = y_train[sub_idx]
                else:
                    xb = yb = None
                t1 = time.perf_counter()
                data_time += t1 - t0

                optimizer.zero_grad(set_to_none=False)
                if local_n > 0:
                    outputs = model(xb)
                    loss = criterion(outputs, yb) / float(global_b)
                    local_loss_val = loss.item()
                else:
                    loss = None
                    local_loss_val = 0.0
                t2 = time.perf_counter()
                forward_time += t2 - t1

                if loss is not None:
                    loss.backward()
                else:
                    for p in params:
                        if p.grad is not None:
                            p.grad.zero_()
                t3 = time.perf_counter()
                backward_time += t3 - t2

                _pack_grads(params, shared_grads[rank])
                shared_losses[rank] = local_loss_val
                barrier.wait()

                if c0 < c1:
                    torch.sum(shared_grads[:, c0:c1], dim=0, out=shared_reduced[c0:c1])
                barrier.wait()

                _unpack_grads(shared_reduced, params)
                if rank == 0:
                    running_loss += float(shared_losses.sum().item())
                t4 = time.perf_counter()
                comm_time += t4 - t3

                optimizer.step()
                t5 = time.perf_counter()
                optim_time += t5 - t4
                n_batches += 1

            barrier.wait()
            ep_time = time.perf_counter() - ep_start
            if rank == 0:
                epoch_records.append(
                    {
                        "epoch": epoch + 1,
                        "loss": running_loss / max(n_batches, 1),
                        "epoch_time_s": ep_time,
                        "data_time_s": data_time,
                        "forward_time_s": forward_time,
                        "backward_time_s": backward_time,
                        "comm_time_s": comm_time,
                        "optim_time_s": optim_time,
                    }
                )

        train_wall_time = time.perf_counter() - train_start
        if rank == 0 and rep_idx >= 1:
            rep_outputs.append(
                {
                    "rep": rep_idx,
                    "train_wall_time_s": train_wall_time,
                    "epoch_records": epoch_records,
                }
            )
            if rep_idx == reps:
                offset = 0
                for p in params:
                    n = p.numel()
                    shared_final_weights[offset : offset + n].copy_(p.detach().view(-1))
                    offset += n

    if rank == 0:
        result_queue.put(rep_outputs)


def run_v2_benchmark_reps(
    arch: str = "small",
    epochs: int = 5,
    reps: int = 5,
    batch_size: int = 512,
    lr: float = 0.01,
    seed: int = 42,
    num_workers: int = 4,
    num_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Ejecuta warm-up + R repeticiones reutilizando el mismo pool de P procesos."""
    enforce_single_thread()
    x_train, y_train, x_test, y_test = load_fashion_mnist_tensors(
        data_dir=data_dir, num_samples=num_samples
    )
    n_train = int(x_train.shape[0])
    x_train.share_memory_()
    y_train.share_memory_()

    perms = torch.stack([get_epoch_permutation(n_train, seed=seed, epoch=e) for e in range(epochs)])
    perms.share_memory_()

    ref_model = build_model(arch=arch, seed=seed)
    n_params = count_parameters(ref_model)

    shared_grads = torch.zeros((num_workers, n_params), dtype=torch.float32).share_memory_()
    shared_reduced = torch.zeros(n_params, dtype=torch.float32).share_memory_()
    shared_losses = torch.zeros(num_workers, dtype=torch.float32).share_memory_()
    shared_final_weights = torch.zeros(n_params, dtype=torch.float32).share_memory_()

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    result_queue = ctx.Queue()

    t_all_start = time.perf_counter()
    procs = []
    for rank in range(num_workers):
        p = ctx.Process(
            target=_worker_reps_fn,
            args=(
                rank,
                num_workers,
                arch,
                epochs,
                reps,
                batch_size,
                lr,
                seed,
                x_train,
                y_train,
                perms,
                shared_grads,
                shared_reduced,
                shared_losses,
                shared_final_weights,
                barrier,
                result_queue,
            ),
        )
        p.start()
        procs.append(p)

    rep_outputs = result_queue.get()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Proceso trabajador terminó con código de error {p.exitcode}")

    total_pool_time = time.perf_counter() - t_all_start
    sum_reps_time = sum(r["train_wall_time_s"] for r in rep_outputs)
    # Estimación conservadora del overhead único de spawn + warmup
    est_spawn = max(0.0, total_pool_time - sum_reps_time)

    # Reconstruir pesos finales y evaluar
    offset = 0
    with torch.no_grad():
        for p in ref_model.parameters():
            n = p.numel()
            p.copy_(shared_final_weights[offset : offset + n].view_as(p))
            offset += n
    test_loss, test_acc = evaluate_model(ref_model, x_test, y_test, device="cpu")

    flops_info = compute_mlp_flops_per_sample(arch)
    total_flops = flops_info["total_flops_per_sample"] * n_train * epochs

    results: List[Dict[str, Any]] = []
    for rep_data in rep_outputs:
        t_train = float(rep_data["train_wall_time_s"])
        ep_recs = rep_data["epoch_records"]
        sum_comm = sum(r["comm_time_s"] for r in ep_recs)
        results.append(
            {
                "rep": int(rep_data["rep"]),
                "arch": arch,
                "n_params": n_params,
                "num_samples": n_train,
                "batch_size": batch_size,
                "epochs": epochs,
                "num_workers": num_workers,
                "train_wall_time_s": t_train,
                "spawn_overhead_s": est_spawn,
                "total_wall_time_s": t_train + est_spawn,
                "mean_epoch_time_s": t_train / epochs,
                "throughput_samples_s": (n_train * epochs) / t_train,
                "gflops_s": total_flops / (t_train * 1e9),
                "comm_sync_pct": 100.0 * sum_comm / t_train,
                "final_train_loss": ep_recs[-1]["loss"],
                "test_loss": test_loss,
                "test_accuracy": test_acc,
            }
        )
    return results


def run_v2_training(
    arch: str = "small",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 0.01,
    seed: int = 42,
    num_workers: int = 4,
    num_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Lanza P procesos trabajadores en memoria compartida y retorna métricas de V2."""
    enforce_single_thread()

    # 1. Carga del dataset y colocación en memoria compartida (cero copias entre procesos)
    t_load_start = time.perf_counter()
    x_train, y_train, x_test, y_test = load_fashion_mnist_tensors(
        data_dir=data_dir, num_samples=num_samples
    )
    n_train = int(x_train.shape[0])
    x_train.share_memory_()
    y_train.share_memory_()

    # Permutaciones deterministas idénticas a V1
    perms = torch.stack([get_epoch_permutation(n_train, seed=seed, epoch=e) for e in range(epochs)])
    perms.share_memory_()
    dataset_load_time = time.perf_counter() - t_load_start

    # 2. Búferes planos en memoria compartida
    ref_model = build_model(arch=arch, seed=seed)
    n_params = count_parameters(ref_model)

    shared_grads = torch.zeros((num_workers, n_params), dtype=torch.float32).share_memory_()
    shared_reduced = torch.zeros(n_params, dtype=torch.float32).share_memory_()
    shared_losses = torch.zeros(num_workers, dtype=torch.float32).share_memory_()
    shared_final_weights = torch.zeros(n_params, dtype=torch.float32).share_memory_()

    if verbose:
        print(
            f"=== V2 Multiprocessing CPU | P={num_workers} procesos | arch={arch} "
            f"({n_params:,} params) | N={n_train} | B={batch_size} | epochs={epochs} ==="
        )

    # 3. Creación y ejecución de procesos (contexto 'spawn' portable Windows/Linux)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    result_queue = ctx.Queue()

    total_start = time.perf_counter()
    procs = []
    for rank in range(num_workers):
        p = ctx.Process(
            target=_worker_fn,
            args=(
                rank,
                num_workers,
                arch,
                epochs,
                batch_size,
                lr,
                seed,
                x_train,
                y_train,
                perms,
                shared_grads,
                shared_reduced,
                shared_losses,
                shared_final_weights,
                barrier,
                result_queue,
            ),
        )
        p.start()
        procs.append(p)

    worker_res = result_queue.get()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Proceso trabajador terminó con código de error {p.exitcode}")

    total_wall_time = time.perf_counter() - total_start
    train_wall_time = float(worker_res["train_wall_time_s"])
    spawn_overhead = max(0.0, total_wall_time - train_wall_time)
    epoch_records = worker_res["epoch_records"]

    # 4. Reconstruir modelo final para evaluación en conjunto de prueba
    offset = 0
    with torch.no_grad():
        for p in ref_model.parameters():
            n = p.numel()
            p.copy_(shared_final_weights[offset : offset + n].view_as(p))
            offset += n

    test_loss, test_acc = evaluate_model(ref_model, x_test, y_test, device="cpu")
    weight_checksum = sum(p.detach().double().sum().item() for p in ref_model.parameters())

    flops_info = compute_mlp_flops_per_sample(arch)
    total_flops = flops_info["total_flops_per_sample"] * n_train * epochs
    gflops_s = total_flops / (train_wall_time * 1e9) if train_wall_time > 0 else 0.0

    sum_data = sum(r["data_time_s"] for r in epoch_records)
    sum_fwd = sum(r["forward_time_s"] for r in epoch_records)
    sum_bwd = sum(r["backward_time_s"] for r in epoch_records)
    sum_comm = sum(r["comm_time_s"] for r in epoch_records)
    sum_opt = sum(r["optim_time_s"] for r in epoch_records)
    sum_other = max(0.0, train_wall_time - (sum_data + sum_fwd + sum_bwd + sum_comm + sum_opt))

    if verbose:
        for r in epoch_records:
            print(
                f"Época [{r['epoch']}/{epochs}] - Loss: {r['loss']:.6f} - Total: {r['epoch_time_s']:.4f} s "
                f"(Datos: {r['data_time_s']:.4f}s | Fwd: {r['forward_time_s']:.4f}s | "
                f"Bwd: {r['backward_time_s']:.4f}s | Comm/Sync: {r['comm_time_s']:.4f}s | "
                f"Opt: {r['optim_time_s']:.4f}s)"
            )
        print(
            f"=== V2 Completado (P={num_workers}): Train={train_wall_time:.4f} s "
            f"(+Spawn={spawn_overhead:.2f} s, Total={total_wall_time:.4f} s) | "
            f"GFLOP/s={gflops_s:.2f} | Test Loss={test_loss:.4f} | Test Acc={test_acc:.2f}% ==="
        )

    return {
        "version": "V2_multiprocessing",
        "arch": arch,
        "hidden_dims": list(ARCHITECTURES[arch]),
        "n_params": n_params,
        "data_mode": "preloaded_shared",
        "num_samples": n_train,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "num_workers": num_workers,
        "dataset_load_time_s": dataset_load_time,
        "train_wall_time_s": train_wall_time,
        "spawn_overhead_s": spawn_overhead,
        "total_wall_time_s": total_wall_time,
        "mean_epoch_time_s": train_wall_time / epochs,
        "throughput_samples_s": (n_train * epochs) / train_wall_time,
        "gflops_s": gflops_s,
        "final_train_loss": epoch_records[-1]["loss"],
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "weight_checksum": weight_checksum,
        "phase_totals_s": {
            "data": sum_data,
            "forward": sum_fwd,
            "backward": sum_bwd,
            "comm_sync": sum_comm,
            "optimizer": sum_opt,
            "other": sum_other,
        },
        "phase_pct": {
            "data": 100.0 * sum_data / train_wall_time,
            "forward": 100.0 * sum_fwd / train_wall_time,
            "backward": 100.0 * sum_bwd / train_wall_time,
            "comm_sync": 100.0 * sum_comm / train_wall_time,
            "optimizer": 100.0 * sum_opt / train_wall_time,
            "other": 100.0 * sum_other / train_wall_time,
        },
        "epoch_records": epoch_records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V2 — Entrenamiento paralelo de datos en CPU (torch.multiprocessing + memoria compartida)"
    )
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), default="small")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4, help="Número de procesos P")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_v2_training(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.workers,
        num_samples=args.num_samples,
        data_dir=args.data_dir,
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
