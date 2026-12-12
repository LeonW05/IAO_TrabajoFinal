"""Reproduce el experimento controlado desde las características 4K congeladas."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "modelos/4k/experimento_controlado"


def read_rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def fit(x, seed):
    return KMeans(n_clusters=2, n_init=10, random_state=seed).fit(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    games = read_rows("data/processed/4k/modelo_B/features.csv")
    ids = [r["appid"] for r in games]
    assert len(set(ids)) == len(ids) == 4236
    cols = [c for c in games[0] if c != "appid"]
    data = np.array([[float(r[c]) for c in cols] for r in games])
    meta = data[:, [c.startswith("meta_") for c in cols]]
    stats = data[:, [c.startswith("stats_") for c in cols]]
    words = data[:, [c.startswith(("rev_svd_", "desc_svd_")) for c in cols]]
    assert (meta.shape[1], stats.shape[1], words.shape[1]) == (86, 2, 100)
    external = {r["appid"]: r for r in read_rows("modelos/4k/validacion_externa/external_dataset.csv")}
    rng = np.random.default_rng(42)
    subsets = [rng.choice(len(ids), int(.8 * len(ids)), replace=False) for _ in range(5)]
    metrics, tests, labels, neighbors = [], [], {}, []
    for name, weight, use_stats in [
        ("A", 0, False), ("A_stats", 0, True), ("A_texto", 1, False),
        ("B_mitad", .5, True), ("B", 1, True), ("B_doble", 2, True)
    ]:
        blocks = [meta]
        if use_stats:
            blocks.append(stats)
        if weight:
            blocks.append(weight * words)
        x = np.column_stack(blocks)
        model = fit(x, 42)
        y = labels[name] = model.labels_
        stability = [adjusted_rand_score(y[s], fit(x[s], 42).labels_) for s in subsets]
        metrics.append([name, sum(y == 0), sum(y == 1), silhouette_score(x, y),
                        adjusted_rand_score(labels["A"], y), min(stability), np.mean(stability)])
        if name not in ("A", "B"):
            continue
        target = ids.index("550")
        distance = np.linalg.norm(x - x[target], axis=1)
        for i in np.argsort(distance, kind="stable"):
            if i != target and y[i] == y[target]:
                neighbors.append([name, ids[i], external[ids[i]]["name"], distance[i]])
                if sum(row[0] == name for row in neighbors) == 5:
                    break
        for key in ("owners_tier_rank", "has_metacritic", "metacritic"):
            groups = [[float(external[id_][key]) for id_, label in zip(ids, y)
                       if label == group and external[id_][key] != ""] for group in (0, 1)]
            a, b = groups
            u, p = mannwhitneyu(a, b, method="asymptotic", alternative="two-sided")
            tests.append([name, key, len(a), len(b), np.mean(a), np.mean(b),
                          np.median(a), np.median(b), 2*u/(len(a)*len(b))-1, p, min(1, 6*p)])
        if name == "B":
            density = HDBSCAN(min_cluster_size=50, min_samples=10).fit_predict(x)
            save("hdbscan.csv", ["grupo", "n"], zip(*np.unique(density, return_counts=True)))
    save("metricas.csv", ["modelo","n0","n1","silhouette","ari_A","estabilidad_min","estabilidad_media"], metrics)
    save("asociaciones.csv", ["modelo","indicador","n0","n1","media0","media1","mediana0","mediana1","delta_0_1","p","p_bonferroni"], tests)
    save("competidores.csv", ["modelo","appid","nombre","distancia"], neighbors)
    save("asignaciones.csv", ["appid", *labels], zip(ids, *labels.values()))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
