"""Selecciona o fija la muestra final a partir de los juegos elegibles."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data" / "interim" / "eligible_candidates.csv"
DATASETS = ("2k", "4k")
SEED = 20261109


def default_output(dataset: str) -> Path:
    return PROJECT_ROOT / "data" / "interim" / dataset / "final_sample.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=DATASETS, default="4k",
        help="Subcarpeta de destino (2k o 4k; por defecto: 4k).",
    )
    parser.add_argument(
        "--size", type=int, default=None,
        help="Número de juegos a muestrear (por defecto: 2000 en 2k, todos los elegibles en 4k).",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Usar todos los juegos elegibles disponibles sin recortar.",
    )
    parser.add_argument(
        "--source", type=Path, default=SOURCE,
        help=f"CSV de candidatos elegibles (por defecto: {SOURCE}).",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Ruta de salida para final_sample.csv (por defecto: data/interim/<dataset>/final_sample.csv).",
    )
    args = parser.parse_args()

    if args.all and args.size is not None:
        parser.error("No puedes combinar --all con --size.")

    use_all = args.all or (args.size is None and args.dataset == "4k")
    target_size = None if use_all else (args.size if args.size is not None else 2000)
    if target_size is not None and target_size < 1:
        parser.error("--size debe ser un entero positivo.")

    output = args.output or default_output(args.dataset)
    if output.exists():
        raise SystemExit(
            f"La muestra ya existe: {output}. No se sobrescribe una muestra fijada."
        )
    if not args.source.is_file():
        raise SystemExit(
            f"No existe {args.source}. Ejecuta primero scripts/analyze_candidates.py."
        )

    with args.source.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        required = {"appid", "stratum", "metacritic"}
        if not required.issubset(fieldnames or []):
            raise SystemExit("El CSV de elegibles debe incluir appid, stratum y metacritic.")
        rows = list(reader)

    appids = [row["appid"] for row in rows]
    if any(not appid or not appid.isdecimal() for appid in appids):
        raise SystemExit("El CSV contiene identificadores appid vacíos o inválidos.")
    if len(set(appids)) != len(appids):
        raise SystemExit("El CSV contiene appids duplicados; regenera los candidatos.")
    if not rows:
        raise SystemExit("El CSV de elegibles está vacío.")

    # Orden estable para que reorganizar el CSV no altere la selección.
    rows.sort(key=lambda row: int(row["appid"]))
    if use_all:
        sample = rows
    else:
        if len(rows) < target_size:
            raise SystemExit(
                f"Solo hay {len(rows)} elegibles; faltan {target_size - len(rows)} "
                f"para seleccionar {target_size}. Continúa descargando y regenera los candidatos."
            )
        sample = random.Random(SEED).sample(rows, target_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sample)
    except FileExistsError:
        raise SystemExit(f"La muestra ya existe: {output}. No se ha sobrescrito.")

    metacritic_count = sum(bool(row["metacritic"].strip()) for row in sample)
    mode_note = "todos los elegibles" if use_all else f"semilla: {SEED}"
    print(f"Elegibles disponibles: {len(rows)} | muestra ({args.dataset}): {len(sample)} | {mode_note}")
    print(f"Con Metacritic: {metacritic_count} ({metacritic_count / len(sample):.1%})")
    print("Por estrato (sin cuotas):")
    for stratum, count in sorted(Counter(row["stratum"] for row in sample).items()):
        print(f"  {stratum}: {count}")
    print(f"Muestra guardada en: {output}")


if __name__ == "__main__":
    main()
