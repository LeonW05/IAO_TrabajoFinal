"""Descarga reseñas en inglés de la muestra final desde la API de Steam.

Usa IUserReviewsService/GetAppReviews, el método que sustituyó al antiguo
endpoint store.steampowered.com/appreviews desde el 22 de octubre de 2026.
Envía day_range=0 para no limitar la búsqueda a la ventana reciente de 30/90
días que aplica Steam por defecto. Guarda la respuesta original en JSONL y es
reanudable: al relanzarlo salta los appids ya descargados con los mismos
parámetros.
"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("2k", "4k")
DEFAULT_RAW = PROJECT_ROOT / "data" / "raw"
API_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
DEFAULT_LANGUAGE = "english"
DEFAULT_FILTER = "all"
DEFAULT_REVIEWS = 100
DEFAULT_PAUSE = 1.5
MAX_PER_PAGE = 100
TIMEOUT = 30
RETRIES = 3
RATE_LIMIT_WAIT = 60
ERROR_WAIT = 10


def read_sample(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "appid" not in (reader.fieldnames or []):
            raise ValueError("La muestra debe contener appid.")
        appids = [row["appid"] for row in reader]
    if not appids or any(not appid.isdecimal() for appid in appids):
        raise ValueError("La muestra está vacía o contiene appids inválidos.")
    appids = [int(appid) for appid in appids]
    if len(set(appids)) != len(appids):
        raise ValueError("La muestra contiene appids duplicados.")
    return sorted(appids)


def load_done(raw_dir, language, filter_name, requested, day_range):
    done = set()
    for path in sorted(raw_dir.glob("reviews*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    print(f"Aviso: JSON inválido en {path}:{line_number}; se ignora.")
                    continue
                if not isinstance(record, dict):
                    continue
                appid = str(record.get("appid", ""))
                payload = record.get("payload")
                response = payload.get("response") if isinstance(payload, dict) else None
                if (
                    appid.isdecimal()
                    and record.get("status") == 200
                    and record.get("language") == language
                    and record.get("filter") == filter_name
                    and record.get("requested", 0) >= requested
                    and record.get("day_range") == day_range
                    and isinstance(response, dict)
                    and isinstance(response.get("reviews"), list)
                ):
                    done.add(int(appid))
    return done


def build_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "IAO-TrabajoFinal/1.0 (practica academica)",
        "Accept": "application/json",
    })
    return session


def fetch_reviews(session, appid, language, filter_name, requested, day_range):
    params = {
        "appid": appid,
        "language": language,
        "filter": filter_name,
        "review_type": "all",
        "purchase_type": "all",
        "day_range": day_range,
        "num_per_page": min(requested, MAX_PER_PAGE),
        "cursor": "*",
    }
    status_code = 0
    error = ""
    for attempt in range(RETRIES):
        try:
            response = session.get(
                API_URL,
                params={"input_json": json.dumps(params)},
                timeout=TIMEOUT,
            )
            status_code = response.status_code
            if status_code == 200:
                try:
                    payload = response.json()
                except ValueError:
                    return 999, {}, "La respuesta no es un JSON válido."
                if not isinstance(payload.get("response"), dict):
                    return 999, {}, "La respuesta no contiene el objeto response."
                return status_code, payload, ""
            if status_code == 429:
                print(f"[{appid}] Límite de peticiones (429). Esperando {RATE_LIMIT_WAIT}s...")
                time.sleep(RATE_LIMIT_WAIT)
                continue
            error = f"HTTP {status_code}"
            if 400 <= status_code < 500:
                return status_code, {}, error
            time.sleep(ERROR_WAIT)
        except requests.RequestException as exc:
            status_code = 0
            error = f"Error de red: {exc}"
            print(f"[{appid}] {error} (intento {attempt + 1}/{RETRIES})", flush=True)
            time.sleep(ERROR_WAIT)
    return status_code, {}, error or "Falló tras varios intentos."


def parse_shard(value):
    try:
        index_text, total_text = value.split("/")
        index, total = int(index_text), int(total_text)
    except (ValueError, AttributeError):
        raise ValueError("Shard inválido: usa el formato 1/3, 2/3, ...") from None
    if not 1 <= index <= total:
        raise ValueError("Shard inválido: el índice debe estar entre 1 y el total.")
    return index, total


def output_path(raw_dir, shard_index, shards):
    tag = f"_shard{shard_index}of{shards}" if shards > 1 else ""
    return raw_dir / f"reviews{tag}.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="4k",
                        help="Dataset de referencia (2k o 4k; por defecto: 4k).")
    parser.add_argument("--sample", type=Path, default=None,
                        help="Ruta a final_sample.csv (por defecto: data/interim/<dataset>/final_sample.csv).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument(
        "--reviews-per-game", type=int, default=DEFAULT_REVIEWS,
        help=f"Reseñas por juego (1-{MAX_PER_PAGE}; por defecto: {DEFAULT_REVIEWS}).",
    )
    parser.add_argument("--language", default=DEFAULT_LANGUAGE,
                        help=f"Idioma de las reseñas (por defecto: {DEFAULT_LANGUAGE}).")
    parser.add_argument(
        "--filter", default=DEFAULT_FILTER, choices=("all", "recent", "updated", "top", "funny"),
        help=f"Orden de Steam (por defecto: {DEFAULT_FILTER}).",
    )
    parser.add_argument(
        "--day-range", type=int, default=0,
        help="Días hacia atrás para el filtro Helpful; 0 = sin límite (por defecto: 0).",
    )
    parser.add_argument("--limit", type=int, default=0,
                        help="Máximo de juegos en esta tanda (0 = todos).")
    parser.add_argument("--shard", default="1/1", help="Shard actual/total, ej. 1/3.")
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE,
                        help=f"Pausa entre peticiones en segundos (por defecto: {DEFAULT_PAUSE}).")
    parser.add_argument("--max-consecutive-errors", type=int, default=10,
                        help="Aborta tras este número de fallos seguidos (por defecto: 10).")
    args = parser.parse_args()
    sample_path = args.sample or (PROJECT_ROOT / "data" / "interim" / args.dataset / "final_sample.csv")

    try:
        if not 1 <= args.reviews_per_game <= MAX_PER_PAGE:
            raise ValueError(
                f"--reviews-per-game debe estar entre 1 y {MAX_PER_PAGE}."
            )
        if args.limit < 0:
            raise ValueError("--limit no puede ser negativo.")
        if args.pause < 0:
            raise ValueError("--pause no puede ser negativo.")
        if args.max_consecutive_errors < 1:
            raise ValueError("--max-consecutive-errors debe ser al menos 1.")
        if not (args.day_range == 0 or 1 <= args.day_range <= 365):
            raise ValueError("--day-range debe ser 0 (sin límite) o estar entre 1 y 365.")
        shard_index, shards = parse_shard(args.shard)
        appids = read_sample(sample_path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    shard_appids = appids[shard_index - 1 :: shards]
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    done = load_done(
        args.raw_dir, args.language, args.filter, args.reviews_per_game, args.day_range
    )
    pending = [appid for appid in shard_appids if appid not in done]
    batch = pending[: args.limit] if args.limit else pending
    path = output_path(args.raw_dir, shard_index, shards)

    print(
        f"shard {shard_index}/{shards} | muestra ({args.dataset}): {len(appids)} | "
        f"ya hechos: {len(shard_appids) - len(pending)} | pendientes: {len(pending)} | esta tanda: {len(batch)}"
    )
    print(f"salida: {path}", flush=True)
    if not batch:
        return

    session = build_session()
    consecutive_errors = 0
    with path.open("a", encoding="utf-8") as out:
        for i, appid in enumerate(batch, start=1):
            status_code, payload, error = fetch_reviews(
                session, appid, args.language, args.filter, args.reviews_per_game,
                args.day_range,
            )
            record = {
                "appid": str(appid),
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "status": status_code,
                "language": args.language,
                "filter": args.filter,
                "requested": args.reviews_per_game,
                "day_range": args.day_range,
                "payload": payload,
            }
            if error:
                record["error"] = error
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()

            if status_code == 200:
                consecutive_errors = 0
                count = len(payload["response"].get("reviews") or [])
                if count < args.reviews_per_game:
                    print(f"[{appid}] solo {count} reseñas disponibles.", flush=True)
            else:
                consecutive_errors += 1
                print(f"[{appid}] Falló: {error or status_code}", flush=True)
                if consecutive_errors >= args.max_consecutive_errors:
                    print(
                        f"Abortando tras {consecutive_errors} fallos seguidos. "
                        "Revisa la conexión o el estado de la API.",
                        flush=True,
                    )
                    break

            if i % 25 == 0 or i == len(batch):
                print(f"{i}/{len(batch)}", flush=True)

            if status_code != 429:
                time.sleep(args.pause)


if __name__ == "__main__":
    main()
