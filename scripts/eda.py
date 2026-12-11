"""Genera un informe exploratorio HTML (skrub TableReport) sobre la muestra final."""

import argparse
from pathlib import Path

import pandas as pd
from skrub import TableReport

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("2k", "4k")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="4k",
                        help="Dataset a inspeccionar (2k o 4k; por defecto: 4k).")
    parser.add_argument("--sample", type=Path, default=None,
                        help="Ruta a final_sample.csv (por defecto: data/interim/<dataset>/final_sample.csv).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Ruta del HTML de salida (por defecto: data/processed/<dataset>/EDA.html).")
    args = parser.parse_args()

    sample_path = args.sample or (PROJECT_ROOT / "data" / "interim" / args.dataset / "final_sample.csv")
    output_path = args.output or (PROJECT_ROOT / "data" / "processed" / args.dataset / "EDA.html")

    df = pd.read_csv(sample_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = TableReport(df)
    report.write_html(output_path)
    print(f"EDA ({len(df)} filas) guardado en: {output_path}")


if __name__ == "__main__":
    main()
