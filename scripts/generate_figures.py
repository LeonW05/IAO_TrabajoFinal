"""Genera las figuras de análisis interno, comparación A x B y validación externa
para la memoria del proyecto (modelos/<dataset>/figuras/*.png).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("2k", "4k")

# Estilo limpio y homogéneo para memoria académica
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = [
    "#2b5c8f", "#d95f02", "#2ca02c", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#1f77b4",
]
ALGO_NAMES = {"kmeans": "K-Means", "agglomerative": "Ward"}


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_top_list(raw: str) -> list[tuple[str, float]]:
    """Convierte 'Indie (67%); Action (38%)' o 'boss (0.019); ...' en lista de tuplas."""
    if not raw:
        return []
    items = []
    for part in raw.split(";"):
        part = part.strip()
        if not part or "(" not in part or not part.endswith(")"):
            continue
        label, val_str = part.rsplit("(", 1)
        val_str = val_str[:-1].strip()
        try:
            if val_str.endswith("%"):
                val = float(val_str[:-1]) / 100.0
            else:
                val = float(val_str)
            items.append((label.strip(), val))
        except ValueError:
            continue
    return items


def load_game_level_data(processed_dir: Path, models_dir: Path):
    """Reconstruye precio en EUR, antigüedad en años y asignaciones de A y B por appid."""
    prep_a = read_json(processed_dir / "modelo_A/preprocessing.json")
    p_mean = prep_a["numeric_scaling"]["price_log1p"]["mean"]
    p_scale = prep_a["numeric_scaling"]["price_log1p"]["scale"]
    a_mean = prep_a["numeric_scaling"]["age_years"]["mean"]
    a_scale = prep_a["numeric_scaling"]["age_years"]["scale"]

    meta_by_id = {}
    for row in read_csv_rows(processed_dir / "modelo_A/features.csv"):
        aid = row["appid"]
        p_log = float(row["price_log1p_scaled"]) * p_scale + p_mean
        age = float(row["age_years_scaled"]) * a_scale + a_mean
        meta_by_id[aid] = {"price_eur": math.expm1(p_log), "age_years": age}

    assign_a = {r["appid"]: int(r["cluster"]) for r in read_csv_rows(models_dir / "modelo_A/cluster_assignments.csv")}
    assign_b = {r["appid"]: int(r["cluster"]) for r in read_csv_rows(models_dir / "modelo_B/cluster_assignments.csv")}
    return meta_by_id, assign_a, assign_b


# ---------------------------------------------------------------------------
# FIGURA 1: Selección de k y algoritmo (Silhouette y Davies-Bouldin)
# ---------------------------------------------------------------------------
def plot_model_selection(models_dir: Path, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    configs = [
        ("Modelo A (Metadatos)", models_dir / "modelo_A/clustering_metrics.csv", 0),
        ("Modelo B (Metadatos + Texto)", models_dir / "modelo_B/clustering_metrics.csv", 1),
    ]
    algo_style = {
        "kmeans": ("K-Means", "o-", "#2b5c8f"),
        "agglomerative": ("Ward (aglomerativo)", "s--", "#d95f02"),
    }

    for title, path, col in configs:
        rows = read_csv_rows(path)
        for algo, (label, style, color) in algo_style.items():
            sub = sorted([r for r in rows if r["algorithm"] == algo], key=lambda x: int(x["k"]))
            ks = [int(r["k"]) for r in sub]
            sil = [float(r["silhouette"]) for r in sub]
            db = [float(r["davies_bouldin"]) for r in sub]
            axes[0, col].plot(ks, sil, style, color=color, label=label, linewidth=1.8, markersize=5)
            axes[1, col].plot(ks, db, style, color=color, label=label, linewidth=1.8, markersize=5)

            for r in sub:
                if r.get("selected") == "1":
                    k_sel = int(r["k"])
                    axes[0, col].scatter([k_sel], [float(r["silhouette"])], s=130, facecolors="none", edgecolors="crimson", linewidths=2, zorder=5)
                    axes[1, col].scatter([k_sel], [float(r["davies_bouldin"])], s=130, facecolors="none", edgecolors="crimson", linewidths=2, zorder=5)

        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Número de grupos (k)")
        axes[1, col].set_xticks(range(2, 11))

    axes[0, 0].set_ylabel("Coeficiente Silhouette (mayor = mejor)")
    axes[1, 0].set_ylabel("Índice Davies-Bouldin (menor = mejor)")
    axes[0, 1].legend(loc="upper right", frameon=True)

    fig.suptitle("Evolución de métricas internas según k y algoritmo (círculo rojo = seleccionado)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "01_seleccion_k_metricas.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURA 2: Heatmap de perfiles de clusters (Modelo A y Modelo B)
# ---------------------------------------------------------------------------
def plot_profiles_heatmap(processed_dir: Path, models_dir: Path, out_dir: Path):
    prof_a = sorted(read_csv_rows(models_dir / "modelo_A/cluster_profiles.csv"), key=lambda r: int(r["cluster"]))
    prof_b = sorted(read_csv_rows(models_dir / "modelo_B/cluster_profiles.csv"), key=lambda r: int(r["cluster"]))
    k_a, k_b = len(prof_a), len(prof_b)

    def get_genre_rates(features_path, prep_path, assignments, prefix, n_clusters):
        prep = read_json(prep_path)
        vocab = prep["metadata"]["vocabularies"]["genres"] if "metadata" in prep else prep["vocabularies"]["genres"]
        rows = read_csv_rows(features_path)
        by_c = {c: [] for c in range(n_clusters)}
        for r in rows:
            by_c[assignments[r["appid"]]].append(r)
        rates = {}
        for gid, gname in vocab.items():
            col = f"{prefix}{gid}"
            if rows and col in rows[0]:
                rates[gname] = [
                    float(np.mean([float(x[col]) for x in by_c[c]])) if by_c[c] else 0.0
                    for c in range(n_clusters)
                ]
        return rates

    assign_a = {r["appid"]: int(r["cluster"]) for r in read_csv_rows(models_dir / "modelo_A/cluster_assignments.csv")}
    assign_b = {r["appid"]: int(r["cluster"]) for r in read_csv_rows(models_dir / "modelo_B/cluster_assignments.csv")}

    g_a = get_genre_rates(processed_dir / "modelo_A/features.csv", processed_dir / "modelo_A/preprocessing.json", assign_a, "genres_", k_a)
    g_b = get_genre_rates(processed_dir / "modelo_B/features.csv", processed_dir / "modelo_B/preprocessing.json", assign_b, "meta_genres_", k_b)

    key_genres = ["Indie", "Action", "Adventure", "Casual", "Simulation", "RPG", "Strategy"]
    row_labels = [
        "Precio medio (€)",
        "Antigüedad media (años)",
        "Soporte macOS (%)",
        "Soporte Linux (%)",
        "% Reseñas positivas",
        "Palabras / reseña",
        *[f"Género: {g} (%)" for g in key_genres],
    ]

    total_cols = k_a + k_b
    raw_matrix = np.full((len(row_labels), total_cols), np.nan)
    for c in range(k_a):
        raw_matrix[0, c] = float(prof_a[c]["mean_price_eur"])
        raw_matrix[1, c] = float(prof_a[c]["mean_age_years"])
        raw_matrix[2, c] = float(prof_a[c]["rate_platform_mac"]) * 100
        raw_matrix[3, c] = float(prof_a[c]["rate_platform_linux"]) * 100
        for idx, g in enumerate(key_genres):
            raw_matrix[6 + idx, c] = g_a.get(g, [0.0] * k_a)[c] * 100

    for c in range(k_b):
        col = k_a + c
        raw_matrix[0, col] = float(prof_b[c]["mean_price_eur"])
        raw_matrix[1, col] = float(prof_b[c]["mean_age_years"])
        raw_matrix[2, col] = float(prof_b[c]["rate_platform_mac"]) * 100
        raw_matrix[3, col] = float(prof_b[c]["rate_platform_linux"]) * 100
        raw_matrix[4, col] = float(prof_b[c]["mean_pct_positive"])
        raw_matrix[5, col] = float(prof_b[c]["mean_review_words"])
        for idx, g in enumerate(key_genres):
            raw_matrix[6 + idx, col] = g_b.get(g, [0.0] * k_b)[c] * 100

    norm_matrix = np.zeros_like(raw_matrix)
    for i in range(raw_matrix.shape[0]):
        row = raw_matrix[i]
        valid = row[~np.isnan(row)]
        vmin, vmax = valid.min(), valid.max()
        if vmax > vmin:
            norm_matrix[i] = (row - vmin) / (vmax - vmin)
        else:
            norm_matrix[i] = 0.5

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#eeeeee")

    fig_w = max(9.2, 2.2 * total_cols)
    fig, ax = plt.subplots(figsize=(fig_w, 6.8))
    im = ax.imshow(np.ma.masked_invalid(norm_matrix), aspect="auto", cmap=cmap, vmin=0, vmax=1)

    col_labels = [
        *[f"Modelo A · C{c}\n(n={prof_a[c]['size']})" for c in range(k_a)],
        *[f"Modelo B · C{c}\n(n={prof_b[c]['size']})" for c in range(k_b)],
    ]
    ax.set_xticks(range(total_cols))
    ax.set_xticklabels(col_labels, fontweight="bold")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.grid(False)
    ax.axvline(k_a - 0.5, color="black", linewidth=2)

    for i in range(raw_matrix.shape[0]):
        for j in range(total_cols):
            val = raw_matrix[i, j]
            if np.isnan(val):
                txt = "N/A"
                color = "#666666"
            else:
                txt = f"{val:.1f} €" if i == 0 else (f"{val:.1f}" if i in (1, 5) else f"{val:.1f}%")
                color = "white" if norm_matrix[i, j] > 0.62 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9, fontweight="medium")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.set_label("Intensidad relativa por fila (mín -> máx)")
    ax.set_title("Perfil comparado de los clusters: Modelo A (metadatos) vs. Modelo B (+ texto)", pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "02_heatmap_perfiles.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURA 3: Distribución de precio y antigüedad por cluster (A y B)
# ---------------------------------------------------------------------------
def plot_price_age_distributions(processed_dir: Path, models_dir: Path, out_dir: Path):
    meta_by_id, assign_a, assign_b = load_game_level_data(processed_dir, models_dir)
    sum_a = read_json(models_dir / "modelo_A/clustering.json")["selected"]
    sum_b = read_json(models_dir / "modelo_B/clustering.json")["selected"]
    title_a = f"Modelo A ({ALGO_NAMES.get(sum_a['algorithm'], sum_a['algorithm'])}, k={sum_a['k']})"
    title_b = f"Modelo B ({ALGO_NAMES.get(sum_b['algorithm'], sum_b['algorithm'])}, k={sum_b['k']})"

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2))
    models = [(title_a, assign_a, 0), (title_b, assign_b, 1)]

    for title, assigns, col in models:
        clusters = sorted(set(assigns.values()))
        prices = [[meta_by_id[a]["price_eur"] for a, c in assigns.items() if c == cl] for cl in clusters]
        ages = [[meta_by_id[a]["age_years"] for a, c in assigns.items() if c == cl] for cl in clusters]
        labels = [f"Cluster {cl}\n(n={len(prices[idx])})" for idx, cl in enumerate(clusters)]
        colors = [PALETTE[idx % len(PALETTE)] for idx in range(len(clusters))]

        bp_p = axes[0, col].boxplot(
            prices,
            tick_labels=labels,
            patch_artist=True,
            showfliers=False,
            widths=0.45,
            medianprops={"color": "black", "linewidth": 2},
        )
        for patch, color in zip(bp_p["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        axes[0, col].set_title(title)

        bp_a = axes[1, col].boxplot(
            ages,
            tick_labels=labels,
            patch_artist=True,
            showfliers=False,
            widths=0.45,
            medianprops={"color": "black", "linewidth": 2},
        )
        for patch, color in zip(bp_a["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

    axes[0, 0].set_ylabel("Precio original (EUR, sin outliers extremos)")
    axes[1, 0].set_ylabel("Antigüedad desde lanzamiento (años)")
    fig.suptitle("Distribución de precio y antigüedad por cluster", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "03_precio_antiguedad_clusters.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURA 4: Términos TF-IDF más representativos del Modelo B
# ---------------------------------------------------------------------------
def plot_tfidf_terms(models_dir: Path, out_dir: Path):
    prof_b = sorted(read_csv_rows(models_dir / "modelo_B/cluster_profiles.csv"), key=lambda r: int(r["cluster"]))
    k_b = len(prof_b)
    fig, axes = plt.subplots(2, k_b, figsize=(max(11.5, 5.5 * k_b), 7.5), squeeze=False)

    for c_idx, prof in enumerate(prof_b):
        color = PALETTE[c_idx % len(PALETTE)]
        n_c = prof["size"]
        for r_idx, (field, kind) in enumerate([("top_review_terms", "Reseñas"), ("top_description_terms", "Descripción")]):
            terms = parse_top_list(prof[field])[::-1]
            words = [t[0] for t in terms]
            weights = [t[1] for t in terms]
            ax = axes[r_idx, c_idx]
            ax.barh(words, weights, color=color, alpha=0.85, height=0.68)
            ax.set_title(f"Cluster {c_idx} (n={n_c}) — {kind}")
            ax.set_xlabel("Peso TF-IDF medio en el grupo")
            max_w = max(weights) if weights else 0.03
            ax.set_xlim(0, max_w * 1.18)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            for idx, w in enumerate(weights):
                ax.text(w + max_w * 0.02, idx, f"{w:.3f}", va="center", fontsize=8.5)

    fig.suptitle("Top 10 términos TF-IDF por grupo en el Modelo B", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "04_tfidf_terminos_modelo_B.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURA 5: Comparación A_sub vs B (matriz de contingencia y ARI)
# ---------------------------------------------------------------------------
def plot_comparison_a_vs_b(models_dir: Path, out_dir: Path):
    rows = read_csv_rows(models_dir / "comparacion_A_B/crosstab_A_vs_B.csv")
    comp = read_json(models_dir / "comparacion_A_B/comparison.json")

    data_rows = [r for r in rows if r["cluster_A_sub"] != "total"]
    b_cols = sorted([k for k in data_rows[0] if k.startswith("B_")], key=lambda x: int(x.split("_")[1]))
    mat = np.array([[int(r[col]) for col in b_cols] for r in data_rows], dtype=float)
    row_pct = mat / mat.sum(axis=1, keepdims=True) * 100.0

    n_a, n_b = mat.shape
    fig, ax = plt.subplots(figsize=(max(6.8, 2.8 * n_b), max(4.8, 2.0 * n_a)))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)

    ax.set_xticks(range(n_b))
    ax.set_xticklabels([f"Modelo B\nCluster {col.split('_')[1]}" for col in b_cols], fontweight="bold")
    ax.set_yticks(range(n_a))
    ax.set_yticklabels([f"Modelo A_sub\nCluster {r['cluster_A_sub']}" for r in data_rows], fontweight="bold")
    ax.grid(False)

    for i in range(n_a):
        for j in range(n_b):
            cnt = int(mat[i, j])
            pct = row_pct[i, j]
            color = "white" if pct > 55 else "black"
            ax.text(j, i, f"{cnt} juegos\n({pct:.1f}% fila)", ha="center", va="center", color=color, fontsize=10.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% dentro de cada grupo de A_sub")
    ari = comp["adjusted_rand_index"]
    ax.set_title(f"Cruce de asignaciones A_sub × B (n={comp['rows_compared']}, ARI = {ari:.4f})", pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "05_comparacion_A_vs_B.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURA 6: Validación externa (SteamSpy + Metacritic)
# ---------------------------------------------------------------------------
def plot_external_validation(models_dir: Path, out_dir: Path):
    ext_rows = read_csv_rows(models_dir / "validacion_externa/external_dataset.csv")
    ss_dist = read_csv_rows(models_dir / "validacion_externa/steamspy_distribution.csv")
    mc_sum = read_csv_rows(models_dir / "validacion_externa/metacritic_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # Fila superior: distribución de rangos SteamSpy (todos) para A y B
    for col, (model_key, title) in enumerate([
        ("modelo_A", "Modelo A — Propietarios SteamSpy (todos)"),
        ("modelo_B", "Modelo B — Propietarios SteamSpy (todos)"),
    ]):
        sub = [r for r in ss_dist if r["model"] == model_key and r["scope"] == "all"]
        tiers = sorted({(int(r["tier_rank"]), r["owners_range"]) for r in sub})
        clusters = sorted({int(r["cluster"]) for r in sub})
        x = np.arange(len(tiers))
        width = min(0.38, 0.78 / max(1, len(clusters)))

        for idx, c_idx in enumerate(clusters):
            c_map = {r["owners_range"]: float(r["pct_within_cluster"]) for r in sub if int(r["cluster"]) == c_idx}
            vals = [c_map.get(lbl, 0.0) for _, lbl in tiers]
            offset = (idx - (len(clusters) - 1) / 2.0) * width
            axes[0, col].bar(x + offset, vals, width=width, color=PALETTE[c_idx % len(PALETTE)], alpha=0.85, label=f"Cluster {c_idx}")

        short_labels = [lbl.replace(",000,000", "M").replace(",000", "k").replace(" .. ", "-") for _, lbl in tiers]
        axes[0, col].set_xticks(x)
        axes[0, col].set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
        axes[0, col].set_title(title)
        axes[0, col].set_ylabel("% juegos dentro del cluster")
        axes[0, col].legend(frameon=True)

    # Fila inferior izquierda: Cobertura Metacritic (%) en A y B
    mc_a = sorted([r for r in mc_sum if r["model"] == "modelo_A"], key=lambda r: int(r["cluster"]))
    mc_b = sorted([r for r in mc_sum if r["model"] == "modelo_B"], key=lambda r: int(r["cluster"]))
    labels_cov = [
        *[f"Mod. A\nC{r['cluster']}" for r in mc_a],
        *[f"Mod. B\nC{r['cluster']}" for r in mc_b],
    ]
    cov_vals = [float(r["coverage_pct"]) for r in (*mc_a, *mc_b)]
    cov_colors = [
        *[PALETTE[int(r["cluster"]) % len(PALETTE)] for r in mc_a],
        *[PALETTE[int(r["cluster"]) % len(PALETTE)] for r in mc_b],
    ]

    bars = axes[1, 0].bar(labels_cov, cov_vals, color=cov_colors, alpha=0.85, width=0.52)
    axes[1, 0].axvline(len(mc_a) - 0.5, color="gray", linestyle=":", linewidth=1.2)
    axes[1, 0].set_ylabel("% juegos con nota en Metacritic")
    axes[1, 0].set_title("Cobertura de crítica (Metacritic) por cluster")
    axes[1, 0].set_ylim(0, max(cov_vals) * 1.22 if cov_vals else 100)
    for bar, v in zip(bars, cov_vals):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)

    # Fila inferior derecha: Boxplot puntuaciones Metacritic
    mc_groups, bp_labels, bp_colors = [], [], []
    for r in mc_a:
        c_str = str(r["cluster"])
        vals = [float(x["metacritic"]) for x in ext_rows if str(x["cluster_A"]) == c_str and x["metacritic"]]
        mc_groups.append(vals)
        bp_labels.append(f"Mod. A · C{c_str}\n(n={len(vals)})")
        bp_colors.append(PALETTE[int(c_str) % len(PALETTE)])
    for r in mc_b:
        c_str = str(r["cluster"])
        vals = [float(x["metacritic"]) for x in ext_rows if str(x["cluster_B"]) == c_str and x["metacritic"]]
        mc_groups.append(vals)
        bp_labels.append(f"Mod. B · C{c_str}\n(n={len(vals)})")
        bp_colors.append(PALETTE[int(c_str) % len(PALETTE)])

    bp = axes[1, 1].boxplot(
        mc_groups,
        tick_labels=bp_labels,
        patch_artist=True,
        widths=0.48,
        medianprops={"color": "black", "linewidth": 2},
    )
    for patch, color in zip(bp["boxes"], bp_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[1, 1].axvline(len(mc_a) + 0.5, color="gray", linestyle=":", linewidth=1.2)
    axes[1, 1].set_ylabel("Puntuación Metacritic (0–100)")
    axes[1, 1].set_title("Distribución de notas de Metacritic (subconjunto con nota)")

    fig.suptitle("Validación externa: popularidad comercial (SteamSpy) y crítica (Metacritic)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "06_validacion_externa.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURA 7: Experimento controlado 4K (ablaciones, pesos, estabilidad y delta)
# ---------------------------------------------------------------------------
def plot_controlled_experiment(models_dir: Path, out_dir: Path):
    exp_dir = models_dir / "experimento_controlado"
    metrics_path = exp_dir / "metricas.csv"
    assign_path = exp_dir / "asignaciones.csv"
    assoc_path = exp_dir / "asociaciones.csv"
    if not (metrics_path.exists() and assign_path.exists() and assoc_path.exists()):
        return

    m_rows = read_csv_rows(metrics_path)
    a_rows = read_csv_rows(assign_path)
    s_rows = read_csv_rows(assoc_path)

    model_names = [r["modelo"] for r in m_rows]
    labels_by_model = {m: [int(r[m]) for r in a_rows] for m in model_names}
    ari_vs_b = [adjusted_rand_score(labels_by_model["B"], labels_by_model[m]) for m in model_names]
    ari_vs_a = [float(r["ari_A"]) for r in m_rows]
    sil_vals = [float(r["silhouette"]) for r in m_rows]
    stab_mean = [float(r["estabilidad_media"]) for r in m_rows]
    stab_min = [float(r["estabilidad_min"]) for r in m_rows]

    pretty_names = {
        "A": "A\n(meta)",
        "A_stats": "A_stats\n(+stats)",
        "A_texto": "A_texto\n(+SVD)",
        "B_mitad": "B_mitad\n(texto 0.5×)",
        "B": "B\n(texto 1×)",
        "B_doble": "B_doble\n(texto 2×)",
    }
    x_labels = [pretty_names.get(m, m) for m in model_names]
    x = np.arange(len(model_names))

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))

    # Panel (0, 0): Concordancia ARI vs A y vs B
    w = 0.36
    b1 = axes[0, 0].bar(x - w / 2, ari_vs_a, width=w, color=PALETTE[0], alpha=0.88, label="ARI vs. A (metadatos)")
    b2 = axes[0, 0].bar(x + w / 2, ari_vs_b, width=w, color=PALETTE[1], alpha=0.88, label="ARI vs. B (completo)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(x_labels, fontsize=8.8)
    axes[0, 0].set_ylim(0, 1.25)
    axes[0, 0].set_ylabel("Adjusted Rand Index (ARI)")
    axes[0, 0].set_title("Ablaciones y pesos: concordancia con A y B")
    axes[0, 0].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.8)
    for bar, v in (*zip(b1, ari_vs_a), *zip(b2, ari_vs_b)):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.8)

    # Panel (0, 1): Estabilidad en 5 submuestras del 80 %
    b_mean = axes[0, 1].bar(x - w / 2, stab_mean, width=w, color=PALETTE[2], alpha=0.85, label="ARI medio (5×80%)")
    b_min = axes[0, 1].bar(x + w / 2, stab_min, width=w, color=PALETTE[3], alpha=0.85, label="ARI mínimo")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(x_labels, fontsize=8.8)
    axes[0, 1].set_ylim(0, 1.16)
    axes[0, 1].set_ylabel("ARI frente al ajuste completo")
    axes[0, 1].set_title("Estabilidad al remuestreo (5 submuestras del 80 %)")
    axes[0, 1].legend(loc="lower right", frameon=True, fontsize=8.8)
    for bar, v in (*zip(b_mean, stab_mean), *zip(b_min, stab_min)):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.8)

    # Panel (1, 0): Silhouette en la geometría propia de cada variante
    sil_colors = [PALETTE[0] if m in ("A", "A_stats") else PALETTE[1] for m in model_names]
    b_sil = axes[1, 0].bar(x, sil_vals, width=0.52, color=sil_colors, alpha=0.85)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(x_labels, fontsize=8.8)
    axes[1, 0].set_ylim(0, max(sil_vals) * 1.24)
    axes[1, 0].set_ylabel("Coeficiente Silhouette")
    axes[1, 0].set_title("Separación interna (geometría propia de cada bloque)")
    for bar, v in zip(b_sil, sil_vals):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel (1, 1): Magnitud de efecto externo |delta de Cliff| y significación
    indicators = [
        ("owners_tier_rank", "SteamSpy\n(rango propietarios)"),
        ("has_metacritic", "Metacritic\n(cobertura %)"),
        ("metacritic", "Metacritic\n(nota en puntuados)"),
    ]
    assoc_map = {(r["modelo"], r["indicador"]): r for r in s_rows}
    xi = np.arange(len(indicators))
    w_ext = 0.34
    for idx, (m_key, m_lbl, col) in enumerate([
        ("A", "Modelo A (reajustado)", PALETTE[0]),
        ("B", "Modelo B (meta + texto)", PALETTE[1]),
    ]):
        vals = [abs(float(assoc_map[(m_key, ind)]["delta_0_1"])) for ind, _ in indicators]
        pvals = [float(assoc_map[(m_key, ind)]["p_bonferroni"]) for ind, _ in indicators]
        offset = (idx - 0.5) * w_ext
        bars = axes[1, 1].bar(xi + offset, vals, width=w_ext, color=col, alpha=0.88, label=m_lbl)
        for bar, v, p in zip(bars, vals, pvals):
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else " (n.s.)"))
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}{sig}",
                            ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    axes[1, 1].set_xticks(xi)
    axes[1, 1].set_xticklabels([lbl for _, lbl in indicators], fontsize=9)
    axes[1, 1].set_ylim(0, 0.50)
    axes[1, 1].set_ylabel("|Delta de Cliff| entre segmentos")
    axes[1, 1].set_title("Tamaño de efecto externo (*** p_Bonferroni < 0.001)")
    axes[1, 1].legend(loc="upper right", frameon=True, fontsize=8.8)

    fig.suptitle("Experimento controlado 4K (n = 4.236 juegos comunes, K-Means k = 2)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "07_experimento_controlado.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="4k",
                        help="Dataset para el que generar las figuras (2k o 4k; por defecto: 4k).")
    parser.add_argument("--processed-dir", type=Path, default=None,
                        help="Directorio procesado base (por defecto: data/processed/<dataset>).")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="Directorio de modelos base (por defecto: modelos/<dataset>).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directorio de figuras (por defecto: modelos/<dataset>/figuras).")
    args = parser.parse_args()

    processed_dir = args.processed_dir or (PROJECT_ROOT / "data" / "processed" / args.dataset)
    models_dir = args.models_dir or (PROJECT_ROOT / "modelos" / args.dataset)
    out_dir = args.output_dir or (models_dir / "figuras")

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_model_selection(models_dir, out_dir)
    plot_profiles_heatmap(processed_dir, models_dir, out_dir)
    plot_price_age_distributions(processed_dir, models_dir, out_dir)
    plot_tfidf_terms(models_dir, out_dir)
    plot_comparison_a_vs_b(models_dir, out_dir)
    plot_external_validation(models_dir, out_dir)
    plot_controlled_experiment(models_dir, out_dir)
    print(f"Figuras ({args.dataset}) generadas en {out_dir.resolve()}:")
    for path in sorted(out_dir.glob("*.png")):
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
