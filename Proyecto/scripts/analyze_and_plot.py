"""Análisis estadístico, leyes de rendimiento y generación de gráficas para H1 y H2.

Calcula:
- Tiempo promedio (μ), desviación estándar (σ) y coeficiente de variación (CV%).
- Speedup S(p) = T_1 / T_p y Eficiencia E(p) = S(p) / p.
- Ley de Amdahl: ajuste por mínimos cuadrados de la fracción serial f_s tal que
  S_Amdahl(p) = 1 / (f_s + (1 - f_s) / p).
- Ley de Gustafson-Barsis: S_Gustafson(p) = p - α(p - 1) y escalamiento débil medido.
- Métrica de Karp-Flatt: e(p) = (1/S(p) - 1/p) / (1 - 1/p) para p >= 2.
- Modelo Roofline simplificado (puntos extra): intensidad aritmética I [FLOP/Byte]
  contra rendimiento medido [GFLOP/s] y techos de memoria/cómputo del CPU.

Uso:
    python scripts/analyze_and_plot.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import compute_arithmetic_intensity  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.2,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)

COLORS = {
    "small": "#1f77b4",
    "medium": "#ff7f0e",
    "large": "#2ca02c",
    "ideal": "#555555",
    "amdahl": "#d62728",
    "gustafson": "#9467bd",
}


def amdahl_speedup(p: np.ndarray, f_s: float) -> np.ndarray:
    return 1.0 / (f_s + (1.0 - f_s) / p)


def karp_flatt(speedup: float, p: int) -> float:
    if p <= 1 or speedup <= 0:
        return np.nan
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def analyze_h1(h1_dir: Path) -> None:
    summary_path = h1_dir / "h1_summary.csv"
    if not summary_path.exists():
        print(f"[AVISO] No se encontró {summary_path}; omitiendo gráficas H1.")
        return

    df = pd.read_csv(summary_path)

    # ------------------------------------------------------------------
    # Figura H1-1: Desglose porcentual de tiempo por fase (DataLoader vs Preloaded)
    # ------------------------------------------------------------------
    labels = [
        f"{row['arch'].capitalize()}\n({row['data_mode']})"
        for _, row in df.iterrows()
    ]
    x = np.arange(len(labels))
    data_pct = df["data_pct_mean"].to_numpy()
    fwd_pct = df["forward_pct_mean"].to_numpy()
    bwd_pct = df["backward_pct_mean"].to_numpy()
    opt_pct = df["optimizer_pct_mean"].to_numpy()
    other_pct = np.clip(100.0 - (data_pct + fwd_pct + bwd_pct + opt_pct), 0.0, 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Subplot izquierdo: barras apiladas (%)
    b1 = ax1.bar(x, data_pct, label="Carga / Slicing datos", color="#e15759")
    b2 = ax1.bar(x, fwd_pct, bottom=data_pct, label="Forward + Loss", color="#4e79a7")
    b3 = ax1.bar(x, bwd_pct, bottom=data_pct + fwd_pct, label="Backward (Gradientes)", color="#59a14f")
    b4 = ax1.bar(x, opt_pct, bottom=data_pct + fwd_pct + bwd_pct, label="Optimizador (SGD)", color="#f28e2b")
    ax1.bar(x, other_pct, bottom=data_pct + fwd_pct + bwd_pct + opt_pct, label="Otros / Overhead", color="#bab0ac")

    for i in range(len(labels)):
        if data_pct[i] >= 8:
            ax1.text(x[i], data_pct[i] / 2, f"{data_pct[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if fwd_pct[i] >= 8:
            ax1.text(x[i], data_pct[i] + fwd_pct[i] / 2, f"{fwd_pct[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if bwd_pct[i] >= 8:
            ax1.text(x[i], data_pct[i] + fwd_pct[i] + bwd_pct[i] / 2, f"{bwd_pct[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Porcentaje del tiempo total (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Perfilado V1: Distribución del tiempo por fase")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)

    # Subplot derecho: tiempo total por corrida (5 épocas) con barras de error μ ± σ
    bars = ax2.bar(
        x,
        df["wall_mean_s"],
        yerr=df["wall_std_s"],
        capsize=5,
        color=["#e15759", "#4e79a7", "#f28e2b", "#59a14f"],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, mean_v, std_v in zip(bars, df["wall_mean_s"], df["wall_std_s"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean_v + std_v + max(df["wall_mean_s"]) * 0.02,
            f"{mean_v:.2f}±{std_v:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Tiempo de pared total [s] (5 épocas)")
    ax2.set_ylim(0, max(df["wall_mean_s"] + df["wall_std_s"]) * 1.18)
    ax2.set_title("Tiempo total V1 (1 hilo CPU, R=5 corridas)")

    fig.tight_layout()
    fig.savefig(h1_dir / "fig_h1_profiling.png", dpi=200, bbox_inches="tight")
    fig.savefig(h1_dir / "fig_h1_profiling.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figura H1-2: Escalamiento con tamaño del modelo (preloaded) — Tiempo y GFLOP/s
    # ------------------------------------------------------------------
    df_pre = df[df["data_mode"] == "preloaded"].copy()
    if len(df_pre) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
        params_k = df_pre["n_params"] / 1e3

        ax1.errorbar(
            params_k,
            df_pre["epoch_mean_s"],
            yerr=df_pre["epoch_std_s"],
            marker="o",
            linewidth=2,
            capsize=4,
            color="#1f77b4",
        )
        for pk, em, name in zip(params_k, df_pre["epoch_mean_s"], df_pre["arch"]):
            ax1.annotate(
                f"{name}\n({em:.2f}s/ép)",
                (pk, em),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
            )
        ax1.set_xlabel("Tamaño del modelo (miles de parámetros)")
        ax1.set_ylabel("Tiempo por época [s]")
        ax1.set_title("V1 (1 hilo): Tiempo por época vs. Parámetros")

        ax2.errorbar(
            params_k,
            df_pre["gflops_mean"],
            yerr=df_pre["gflops_std"],
            marker="s",
            linewidth=2,
            capsize=4,
            color="#2ca02c",
        )
        for pk, gf, name in zip(params_k, df_pre["gflops_mean"], df_pre["arch"]):
            ax2.annotate(
                f"{name}\n({gf:.1f} GFLOP/s)",
                (pk, gf),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
            )
        ax2.set_xlabel("Tamaño del modelo (miles de parámetros)")
        ax2.set_ylabel("Rendimiento sostenido [GFLOP/s]")
        ax2.set_title("V1 (1 hilo): Rendimiento computacional (float32)")

        fig.tight_layout()
        fig.savefig(h1_dir / "fig_h1_problem_size.png", dpi=200, bbox_inches="tight")
        fig.savefig(h1_dir / "fig_h1_problem_size.pdf", bbox_inches="tight")
        plt.close(fig)

    print(f"[OK] Gráficas H1 generadas en: {h1_dir}")


def analyze_h2(h2_dir: Path) -> None:
    strong_path = h2_dir / "h2_strong_raw.csv"
    if not strong_path.exists():
        print(f"[AVISO] No se encontró {strong_path}; omitiendo análisis H2.")
        return

    df_raw = pd.read_csv(strong_path)

    # Resumen por (arch, version, workers)
    summary = (
        df_raw.groupby(["arch", "version", "workers", "n_params", "batch_size"], sort=False)
        .agg(
            train_mean_s=("train_time_s", "mean"),
            train_std_s=("train_time_s", "std"),
            total_mean_s=("total_wall_time_s", "mean"),
            total_std_s=("total_wall_time_s", "std"),
            spawn_mean_s=("spawn_overhead_s", "mean"),
            gflops_mean=("gflops_s", "mean"),
            gflops_std=("gflops_s", "std"),
            throughput_mean=("throughput_samples_s", "mean"),
            comm_sync_pct=("comm_sync_pct", "mean"),
            test_acc=("test_accuracy", "mean"),
        )
        .reset_index()
    )
    summary["cv_pct"] = 100.0 * summary["train_std_s"] / summary["train_mean_s"]

    # Calcular Speedup S(p), Eficiencia E(p) y Karp-Flatt e(p) tomando T1 de V1_sequential
    v1_ref = (
        summary[summary["version"] == "V1_sequential"]
        .set_index("arch")["train_mean_s"]
        .to_dict()
    )

    speedups = []
    efficiencies = []
    karp_flatts = []
    for _, row in summary.iterrows():
        t1 = v1_ref[row["arch"]]
        tp = row["train_mean_s"]
        p = int(row["workers"])
        sp = t1 / tp
        eff = sp / p
        kf = karp_flatt(sp, p) if row["version"] == "V2_multiprocessing" and p >= 2 else np.nan
        speedups.append(sp)
        efficiencies.append(eff)
        karp_flatts.append(kf)

    summary["speedup"] = speedups
    summary["efficiency"] = efficiencies
    summary["karp_flatt_e"] = karp_flatts
    summary.to_csv(h2_dir / "h2_strong_summary.csv", index=False)

    # Ajuste de Ley de Amdahl por arquitectura
    laws_summary = {}
    archs = list(summary["arch"].unique())
    v2_df = summary[summary["version"] == "V2_multiprocessing"].copy()

    for arch in archs:
        sub = v2_df[v2_df["arch"] == arch].sort_values("workers")
        ps = sub["workers"].to_numpy(dtype=float)
        sps = sub["speedup"].to_numpy(dtype=float)

        # Ajuste de Ley de Amdahl en régimen de escalamiento positivo (P <= mejor P)
        best_idx = int(np.argmax(sps))
        best_p = float(ps[best_idx])
        mask_scale = ps <= best_p
        popt_scale, _ = curve_fit(
            amdahl_speedup, ps[mask_scale], sps[mask_scale], p0=[0.25], bounds=(0.0, 1.0)
        )
        f_s = float(popt_scale[0])
        s_max = 1.0 / f_s if f_s > 1e-6 else np.inf

        # También registrar ajuste global (P=1..8) para referencia
        popt_all, _ = curve_fit(amdahl_speedup, ps, sps, p0=[0.3], bounds=(0.0, 1.0))
        f_s_all = float(popt_all[0])

        kf_valid = sub.dropna(subset=["karp_flatt_e"])
        laws_summary[arch] = {
            "t1_v1_s": float(v1_ref[arch]),
            "amdahl_serial_fraction_fs": f_s,
            "amdahl_parallel_fraction_fp": 1.0 - f_s,
            "amdahl_max_speedup": float(s_max),
            "amdahl_global_fs": f_s_all,
            "max_measured_speedup": float(sps.max()),
            "best_workers": int(best_p),
            "karp_flatt_by_p": {
                int(r["workers"]): float(r["karp_flatt_e"])
                for _, r in kf_valid.iterrows()
            },
        }

    # ------------------------------------------------------------------
    # Figura H2-1: Speedup y Eficiencia variando P y tamaño del problema
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    p_vals = sorted(v2_df["workers"].unique())
    p_line = np.linspace(1, max(p_vals), 100)

    ax1.plot(p_line, p_line, "--", color=COLORS["ideal"], linewidth=1.4, label="Speedup ideal (S=P)")
    ax2.axhline(1.0, linestyle="--", color=COLORS["ideal"], linewidth=1.4, label="Eficiencia ideal (E=1.0)")

    # Desplazamientos verticales por arquitectura para evitar solapamiento
    y_offsets_sp = {"small": (0, -14), "medium": (0, 8), "large": (14, -4)}
    y_offsets_ef = {"small": (0, -14), "medium": (0, 8), "large": (14, -2)}

    for arch in archs:
        sub = v2_df[v2_df["arch"] == arch].sort_values("workers")
        c = COLORS.get(arch, "#333333")
        n_p = int(sub["n_params"].iloc[0])
        lbl = f"{arch.capitalize()} ({n_p/1e3:.0f}k params)"
        ax1.plot(sub["workers"], sub["speedup"], marker="o", linewidth=2, color=c, label=lbl)
        ax2.plot(sub["workers"], sub["efficiency"], marker="s", linewidth=2, color=c, label=lbl)

    # Anotar solo el mejor punto (P=4) y extremos de 'small' y 'large' sin solapar
    for arch, dy in [("small", 10), ("large", -15)]:
        sub = v2_df[v2_df["arch"] == arch].sort_values("workers")
        c = COLORS.get(arch, "#333333")
        for w, sp, ef in zip(sub["workers"], sub["speedup"], sub["efficiency"]):
            if w in (2, 4, 8):
                ax1.annotate(f"{sp:.2f}x", (w, sp), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.2, fontweight="bold", color=c)
                ax2.annotate(f"{ef*100:.0f}%", (w, ef), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.2, fontweight="bold", color=c)

    ax1.set_xticks(p_vals)
    ax1.set_ylim(0.4, 8.3)
    ax1.set_xlabel("Número de procesos (P)")
    ax1.set_ylabel("Speedup $S(P) = T_{V1} / T_{V2}(P)$")
    ax1.set_title("Escalamiento Fuerte: Speedup vs. Procesos")
    ax1.legend(loc="upper left")

    ax2.set_xticks(p_vals)
    ax2.set_ylim(0, 1.15)
    ax2.set_xlabel("Número de procesos (P)")
    ax2.set_ylabel("Eficiencia paralela $E(P) = S(P)/P$")
    ax2.set_title("Eficiencia Paralela vs. Procesos")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(h2_dir / "fig_h2_speedup_efficiency.png", dpi=200, bbox_inches="tight")
    fig.savefig(h2_dir / "fig_h2_speedup_efficiency.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figura H2-2: Ajuste de Ley de Amdahl + Métrica de Karp-Flatt e(P)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    p_cont = np.linspace(1, max(p_vals), 100)

    kf_offsets = {"small": (0, 8), "medium": (0, -14), "large": (14, 0)}

    for arch in archs:
        sub = v2_df[v2_df["arch"] == arch].sort_values("workers")
        c = COLORS.get(arch, "#333333")
        f_s = laws_summary[arch]["amdahl_serial_fraction_fs"]
        ax1.plot(sub["workers"], sub["speedup"], "o", markersize=7, color=c, label=f"{arch.capitalize()} (medido)")
        ax1.plot(
            p_cont,
            amdahl_speedup(p_cont, f_s),
            "-",
            linewidth=1.8,
            color=c,
            alpha=0.85,
            label=f"Amdahl {arch} ($f_s={f_s:.3f}$, $S_{{max}}={1/f_s:.1f}\\times$)",
        )

        kf_sub = sub.dropna(subset=["karp_flatt_e"])
        ax2.plot(
            kf_sub["workers"],
            kf_sub["karp_flatt_e"],
            marker="D",
            linewidth=2,
            color=c,
            label=f"{arch.capitalize()}",
        )
        dx, dy = kf_offsets.get(arch, (0, 7))
        for w, e_val in zip(kf_sub["workers"], kf_sub["karp_flatt_e"]):
            if arch in ("small", "large") or w == 6:
                ax2.annotate(f"{e_val:.3f}", (w, e_val), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8.0, color=c)

    ax1.axvline(4, color="#888888", linestyle=":", linewidth=1.2)
    ax1.text(4.1, 3.6, "Inicio saturación\n(P > 4, E-cores + barreras)", fontsize=8, color="#555555")
    ax1.plot(p_cont, p_cont, "--", color=COLORS["ideal"], linewidth=1.2, label="Lineal ideal")
    ax1.set_xticks(p_vals)
    ax1.set_ylim(0.5, 4.5)
    ax1.set_xlabel("Número de procesos (P)")
    ax1.set_ylabel("Speedup $S(P)$")
    ax1.set_title("Ley de Amdahl (ajuste en $P \\leq 4$) vs. Mediciones")
    ax1.legend(loc="upper left", fontsize=7.8)

    ax2.set_xticks([p for p in p_vals if p >= 2])
    ax2.set_ylim(0.24, 0.85)
    ax2.set_xlabel("Número de procesos (P)")
    ax2.set_ylabel("Fracción serial experimental $e(P)$")
    ax2.set_title("Métrica de Karp-Flatt $e(P)$ (crecimiento = overhead)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(h2_dir / "fig_h2_amdahl_karpflatt.png", dpi=200, bbox_inches="tight")
    fig.savefig(h2_dir / "fig_h2_amdahl_karpflatt.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figura H2-3: Overhead de Comunicación/Sincronización vs P
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for arch in archs:
        sub = v2_df[v2_df["arch"] == arch].sort_values("workers")
        c = COLORS.get(arch, "#333333")
        ax.plot(sub["workers"], sub["comm_sync_pct"], marker="^", linewidth=2, color=c, label=f"{arch.capitalize()}")
        for w, cp in zip(sub["workers"], sub["comm_sync_pct"]):
            ax.annotate(f"{cp:.1f}%", (w, cp), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.2, color=c)
    ax.set_xticks(p_vals)
    ax.set_xlabel("Número de procesos (P)")
    ax.set_ylabel("Tiempo en comunicación y barreras (%)")
    ax.set_title("Fracción de tiempo en All-Reduce (memoria compartida) vs. P")
    ax.legend()
    fig.tight_layout()
    fig.savefig(h2_dir / "fig_h2_comm_overhead.png", dpi=200, bbox_inches="tight")
    fig.savefig(h2_dir / "fig_h2_comm_overhead.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figura H2-4: Escalamiento Débil y Ley de Gustafson-Barsis
    # ------------------------------------------------------------------
    weak_path = h2_dir / "h2_weak_raw.csv"
    if weak_path.exists():
        df_w = pd.read_csv(weak_path)
        w_sum = (
            df_w.groupby(["workers", "num_samples"], sort=False)
            .agg(
                train_mean_s=("train_time_s", "mean"),
                train_std_s=("train_time_s", "std"),
                throughput_mean=("throughput_samples_s", "mean"),
                gflops_mean=("gflops_s", "mean"),
                comm_sync_pct=("comm_sync_pct", "mean"),
            )
            .reset_index()
        )
        t1_weak = float(w_sum.loc[w_sum["workers"] == 1, "train_mean_s"].iloc[0])
        # Speedup escalado (Gustafson experimental): S_scaled(P) = P * (T_weak(1) / T_weak(P))
        w_sum["scaled_speedup"] = w_sum["workers"] * (t1_weak / w_sum["train_mean_s"])
        w_sum["weak_efficiency"] = t1_weak / w_sum["train_mean_s"]
        w_sum.to_csv(h2_dir / "h2_weak_summary.csv", index=False)

        # Fracción serial efectiva estimada para Gustafson a partir del ajuste de 'large'
        alpha_g = laws_summary.get("large", {}).get("amdahl_serial_fraction_fs", 0.08)
        laws_summary["gustafson_weak_scaling"] = {
            "t1_weak_s": t1_weak,
            "alpha_used": alpha_g,
            "records": w_sum.to_dict(orient="records"),
        }

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
        wps = w_sum["workers"].to_numpy()
        p_cont_w = np.linspace(1, max(wps), 100)
        gustafson_curve = p_cont_w - alpha_g * (p_cont_w - 1.0)

        ax1.plot(p_cont_w, p_cont_w, "--", color=COLORS["ideal"], label="Ideal ($S_{esc}=P$)")
        ax1.plot(p_cont_w, gustafson_curve, "-", color=COLORS["gustafson"], linewidth=1.8, label=f"Gustafson-Barsis ($\\alpha={alpha_g:.3f}$)")
        ax1.plot(wps, w_sum["scaled_speedup"], "o-", color="#2ca02c", linewidth=2, markersize=7, label="Medido (V2 escalamiento débil)")
        for w, ss in zip(wps, w_sum["scaled_speedup"]):
            ax1.annotate(f"{ss:.2f}x", (w, ss), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        ax1.set_xticks(wps)
        ax1.set_xlabel("Procesos $P$ (carga $N_P = 7500 \\cdot P$)")
        ax1.set_ylabel("Speedup escalado $S_{esc}(P)$")
        ax1.set_title("Escalamiento Débil: Ley de Gustafson-Barsis")
        ax1.legend(loc="upper left")

        ax2.errorbar(
            wps,
            w_sum["train_mean_s"],
            yerr=w_sum["train_std_s"],
            marker="s",
            capsize=4,
            linewidth=2,
            color="#1f77b4",
            label="Tiempo de pared (5 épocas)",
        )
        ax2.axhline(t1_weak, linestyle="--", color="#e15759", label=f"Ideal constante ($T_1={t1_weak:.2f}$ s)")
        ax2.set_xticks(wps)
        ax2.set_xlabel("Procesos $P$ (carga $N_P = 7500 \\cdot P$)")
        ax2.set_ylabel("Tiempo de entrenamiento [s]")
        ax2.set_title("Tiempo de ejecución bajo carga proporcional por proceso")
        ax2.legend()

        fig.tight_layout()
        fig.savefig(h2_dir / "fig_h2_weak_gustafson.png", dpi=200, bbox_inches="tight")
        fig.savefig(h2_dir / "fig_h2_weak_gustafson.pdf", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figura H2-5: Modelo Roofline (Puntos Extra)
    # ------------------------------------------------------------------
    # Hardware referencia: Intel Core i7-12700H (AVX2+FMA float32 = 16 FLOPs/ciclo/core
    # por 2 unidades FMA de 256-bit -> 32 FLOPs/ciclo/P-core en SP; a ~4.0 GHz sostenidos:
    # 1 P-core ~ 128 GFLOP/s SP; 6 P-cores ~ 768 GFLOP/s SP; ancho de banda DRAM DDR4/5 ~ 55 GB/s)
    bw_dram_gbs = 55.0
    peak_1core_gflops = 128.0
    peak_multicore_gflops = 768.0

    ai_grid = np.logspace(-1, 2.5, 300)
    roof_1 = np.minimum(bw_dram_gbs * ai_grid, peak_1core_gflops)
    roof_p = np.minimum(bw_dram_gbs * ai_grid, peak_multicore_gflops)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.loglog(ai_grid, roof_p, "-", color="#222222", linewidth=2.2, label=f"Techo Multi-Core ({peak_multicore_gflops:.0f} GFLOP/s, BW={bw_dram_gbs:.0f} GB/s)")
    ax.loglog(ai_grid, roof_1, "--", color="#777777", linewidth=1.6, label=f"Techo 1 P-Core ({peak_1core_gflops:.0f} GFLOP/s SP AVX2/FMA)")

    # Puntos medidos (V1 y mejor V2 para cada arquitectura) con posiciones limpias
    bs_val = int(summary["batch_size"].iloc[0])
    roofline_records = []
    v1_ann_pos = {"small": (-48, -18), "medium": (-12, -22), "large": (10, -8)}
    v2_ann_pos = {"small": (-60, 12), "medium": (-18, 16), "large": (12, 6)}

    for arch in archs:
        ai_info = compute_arithmetic_intensity(arch=arch, batch_size=bs_val)
        ai = ai_info["arithmetic_intensity"]
        c = COLORS.get(arch, "#333333")

        v1_row = summary[(summary["arch"] == arch) & (summary["version"] == "V1_sequential")].iloc[0]
        v2_best = (
            summary[(summary["arch"] == arch) & (summary["version"] == "V2_multiprocessing")]
            .sort_values("gflops_mean", ascending=False)
            .iloc[0]
        )
        ax.scatter([ai], [v1_row["gflops_mean"]], marker="o", s=85, color=c, edgecolor="black", zorder=5)
        ax.scatter([ai], [v2_best["gflops_mean"]], marker="*", s=165, color=c, edgecolor="black", zorder=6)

        ax.annotate(
            f"V1 {arch}\n({v1_row['gflops_mean']:.1f} GF/s)",
            (ai, v1_row["gflops_mean"]),
            textcoords="offset points",
            xytext=v1_ann_pos.get(arch, (8, -12)),
            fontsize=8.0,
            color=c,
            arrowprops=dict(arrowstyle="-", color=c, alpha=0.5, lw=0.8),
        )
        ax.annotate(
            f"V2 {arch} (P={int(v2_best['workers'])})\n{v2_best['gflops_mean']:.1f} GF/s",
            (ai, v2_best["gflops_mean"]),
            textcoords="offset points",
            xytext=v2_ann_pos.get(arch, (8, 10)),
            fontsize=8.0,
            fontweight="bold",
            color=c,
            arrowprops=dict(arrowstyle="-", color=c, alpha=0.6, lw=0.8),
        )
        roofline_records.append(
            {
                "arch": arch,
                "batch_size": bs_val,
                "arithmetic_intensity_flop_per_byte": ai,
                "v1_gflops_s": float(v1_row["gflops_mean"]),
                "v2_best_workers": int(v2_best["workers"]),
                "v2_best_gflops_s": float(v2_best["gflops_mean"]),
                "ridge_point_1core": peak_1core_gflops / bw_dram_gbs,
                "ridge_point_multicore": peak_multicore_gflops / bw_dram_gbs,
            }
        )

    # Leyenda de marcadores
    ax.scatter([], [], marker="o", s=70, color="gray", edgecolor="black", label="V1 Secuencial (1 hilo)")
    ax.scatter([], [], marker="*", s=130, color="gray", edgecolor="black", label="V2 Multiprocessing (mejor P)")

    ax.axvline(peak_multicore_gflops / bw_dram_gbs, color="#d62728", linestyle=":", linewidth=1.2, label=f"Ridge point ({peak_multicore_gflops/bw_dram_gbs:.1f} FLOP/B)")
    ax.set_xlabel("Intensidad Aritmética $I$ [FLOP / Byte] (float32)")
    ax.set_ylabel("Rendimiento Alcanzado [GFLOP/s]")
    ax.set_title(f"Modelo Roofline (CPU i7-12700H, float32, B={bs_val})")
    ax.set_xlim(0.2, 250)
    ax.set_ylim(2, 1500)
    ax.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(h2_dir / "fig_h2_roofline.png", dpi=200, bbox_inches="tight")
    fig.savefig(h2_dir / "fig_h2_roofline.pdf", bbox_inches="tight")
    plt.close(fig)

    laws_summary["roofline"] = roofline_records
    with open(h2_dir / "h2_laws_analysis.json", "w", encoding="utf-8") as f:
        json.dump(laws_summary, f, indent=2, ensure_ascii=False)

    print(f"[OK] Análisis y gráficas H2 generadas en: {h2_dir}")
    print("\n--- Resumen H2 (Escalamiento Fuerte) ---")
    cols = ["arch", "version", "workers", "train_mean_s", "train_std_s", "speedup", "efficiency", "karp_flatt_e", "comm_sync_pct", "gflops_mean"]
    print(summary[cols].to_string(index=False))


def main() -> None:
    analyze_h1(PROJECT_ROOT / "results" / "h1")
    analyze_h2(PROJECT_ROOT / "results" / "h2")


if __name__ == "__main__":
    main()
