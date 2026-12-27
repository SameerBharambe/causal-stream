#!/usr/bin/env python3
"""Prepare compact, reproducible working arrays from the raw dataset cache.

Raw archives are never modified. Each loader streams directly from the archive
or JSONL/Parquet file and writes a compact ``.npz`` plus a JSON metadata file in
``research/cache/processed/``. Nothing in this directory is committed; the
dataset manifests record raw-file checksums and processed-file checksums.

Usage:
    .venv/bin/python research/datasets/scripts/prepare_datasets.py
    .venv/bin/python research/datasets/scripts/prepare_datasets.py --only ml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "research" / "cache" / "raw"
OUT = ROOT / "research" / "cache" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def _log(message: str) -> None:
    print(f"[prepare] {message}", flush=True)


def _save_npz(path: Path, **arrays: Any) -> str:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _md5_zip_member(zf: zipfile.ZipFile, member: str) -> str:
    digest = hashlib.md5()
    with zf.open(member) as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_movielens() -> dict[str, Any]:
    started = time.time()
    zpath = RAW / "ml-32m.zip"
    zf = zipfile.ZipFile(zpath)
    expected_md5 = "cf12b74f9ad4b94a011f079e26d4270a"
    md5 = _md5_zip_member(zf, "ml-32m/ratings.csv")
    if md5 != expected_md5:
        raise RuntimeError(f"MovieLens ratings.csv MD5 mismatch: {md5} != {expected_md5}")

    movies: list[dict[str, str]] = []
    with zf.open("ml-32m/movies.csv") as handle:
        reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"))
        movies = list(reader)
    movie_ids = np.asarray(sorted(int(row["movieId"]) for row in movies), dtype=np.int64)
    movie_index = {int(mid): index for index, mid in enumerate(movie_ids)}
    all_genres: set[str] = set()
    genre_by_movie: dict[int, list[str]] = {}
    for row in movies:
        genres = [g for g in (row.get("genres") or "").split("|") if g and g != "(no genres listed)"]
        genre_by_movie[int(row["movieId"])] = genres
        all_genres.update(genres)
    genre_names = sorted(all_genres)
    item_genres = np.zeros((len(movie_ids), len(genre_names)), dtype=np.float32)
    item_primary = np.empty(len(movie_ids), dtype="<U32")
    for index, mid in enumerate(movie_ids):
        genres = genre_by_movie.get(int(mid), [])
        for genre in genres:
            item_genres[index, genre_names.index(genre)] = 1.0
        item_primary[index] = genres[0] if genres else "unknown"
    _log(f"MovieLens movies parsed: {len(movie_ids)} items, {len(genre_names)} genres")

    import pyarrow.csv as pacsv

    column_types = {
        "userId": "int32",
        "movieId": "int32",
        "rating": "float32",
        "timestamp": "int64",
    }
    users_set: set[int] = set()
    n_rows = 0
    with zf.open("ml-32m/ratings.csv") as handle:
        reader = pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024),
            convert_options=pacsv.ConvertOptions(column_types=column_types),
        )
        for batch in reader:
            arr = batch.column("userId").to_numpy(zero_copy_only=False)
            users_set.update(np.unique(arr).tolist())
            n_rows += batch.num_rows
    user_ids = np.asarray(sorted(users_set), dtype=np.int64)
    _log(f"MovieLens pass 1: {n_rows} ratings, {len(user_ids)} users")

    user_idx = np.empty(n_rows, dtype=np.int32)
    item_idx = np.empty(n_rows, dtype=np.int32)
    ts_offset = np.empty(n_rows, dtype=np.int32)
    rating = np.empty(n_rows, dtype=np.uint8)
    min_ts: int | None = None
    max_ts = 0
    cursor = 0
    with zf.open("ml-32m/ratings.csv") as handle:
        reader = pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024),
            convert_options=pacsv.ConvertOptions(column_types=column_types),
        )
        for batch in reader:
            stop = cursor + batch.num_rows
            u_raw = batch.column("userId").to_numpy(zero_copy_only=False).astype(np.int64)
            i_raw = batch.column("movieId").to_numpy(zero_copy_only=False).astype(np.int64)
            ts = batch.column("timestamp").to_numpy(zero_copy_only=False).astype(np.int64)
            r = np.rint(batch.column("rating").to_numpy(zero_copy_only=False)).astype(np.uint8)
            if min_ts is None:
                min_ts = int(ts.min())
            max_ts = max(max_ts, int(ts.max()))
            user_idx[cursor:stop] = np.searchsorted(user_ids, u_raw).astype(np.int32)
            positions = np.searchsorted(movie_ids, i_raw)
            if np.any(positions >= len(movie_ids)) or np.any(movie_ids[np.minimum(positions, len(movie_ids) - 1)] != i_raw):
                raise RuntimeError("MovieLens rating references a movieId missing from movies.csv")
            item_idx[cursor:stop] = positions.astype(np.int32)
            # Two-pass offset: store relative to 1995 origin later; use absolute seconds
            # minus a fixed origin (first timestamp) to fit int32.
            ts_offset[cursor:stop] = (ts - 788918400).astype(np.int32)
            rating[cursor:stop] = r
            cursor = stop
    assert min_ts is not None and cursor == n_rows
    processed = OUT / "movielens32m.npz"
    sha = _save_npz(
        processed,
        user_idx=user_idx,
        item_idx=item_idx,
        ts_offset=ts_offset,
        rating=rating,
        user_ids=user_ids,
        item_ids=movie_ids,
        rating_md5=np.asarray(md5),
    )
    _save_npz(
        OUT / "movielens32m_content.npz",
        item_genres=item_genres,
        item_primary=item_primary,
        genre_names=np.asarray(genre_names),
    )
    meta = {
        "dataset_id": "movielens-32m",
        "raw_file": "ml-32m.zip",
        "raw_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(),
        "ratings_md5": md5,
        "processed_file": str(processed.relative_to(ROOT)),
        "processed_sha256": sha,
        "n_users": int(len(user_ids)),
        "n_items": int(len(movie_ids)),
        "n_interactions": int(n_rows),
        "timestamp_origin": 788918400,
        "timestamp_min_offset": int(ts_offset.min()),
        "timestamp_max_offset": int(ts_offset.max()),
        "item_content_file": "research/cache/processed/movielens32m_content.npz",
        "item_content_sha256": hashlib.sha256((OUT / "movielens32m_content.npz").read_bytes()).hexdigest(),
        "runtime_s": round(time.time() - started, 1),
    }
    _save_json(OUT / "movielens32m_meta.json", meta)
    _log(f"MovieLens prepared in {meta['runtime_s']} s")
    return meta


def prepare_lastfm() -> dict[str, Any]:
    started = time.time()
    zpath = RAW / "hetrec2011-lastfm-2k.zip"
    zf = zipfile.ZipFile(zpath)
    rows: list[tuple[int, int, float]] = []
    with zf.open("user_artists.dat") as handle:
        reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"), delimiter="\t")
        for row in reader:
            rows.append((int(row["userID"]), int(row["artistID"]), float(row["weight"])))
    user_ids = np.asarray(sorted({row[0] for row in rows}), dtype=np.int64)
    item_ids = np.asarray(sorted({row[1] for row in rows}), dtype=np.int64)
    user_map = {int(value): index for index, value in enumerate(user_ids)}
    item_map = {int(value): index for index, value in enumerate(item_ids)}
    user_idx = np.asarray([user_map[row[0]] for row in rows], dtype=np.int32)
    item_idx = np.asarray([item_map[row[1]] for row in rows], dtype=np.int32)
    weight = np.asarray([row[2] for row in rows], dtype=np.float32)
    artist_names = np.empty(len(item_ids), dtype="<U64")
    with zf.open("artists.dat") as handle:
        reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"), delimiter="\t")
        names = {int(row["id"]): row.get("name", "") for row in reader}
    for index, raw_id in enumerate(item_ids):
        artist_names[index] = str(names.get(int(raw_id), ""))[:64]
    out = OUT / "lastfm2k.npz"
    sha = _save_npz(
        out,
        user_idx=user_idx,
        item_idx=item_idx,
        weight=weight,
        user_ids=user_ids,
        item_ids=item_ids,
        artist_names=artist_names,
    )
    meta = {
        "dataset_id": "hetrec2011-lastfm-2k",
        "raw_file": zpath.name,
        "raw_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(),
        "processed_file": str(out.relative_to(ROOT)),
        "processed_sha256": sha,
        "n_users": int(len(user_ids)),
        "n_items": int(len(item_ids)),
        "n_interactions": int(len(rows)),
        "timestamp_quality": "none in user_artists.dat (listening counts only)",
        "runtime_s": round(time.time() - started, 1),
    }
    _save_json(OUT / "lastfm2k_meta.json", meta)
    _log(f"Last.fm prepared in {meta['runtime_s']} s")
    return meta


_AMAZON_CATEGORIES = {
    "Digital_Music": "amazon-digital-music-2023",
    "Gift_Cards": "amazon-gift-cards-2023",
    "Magazine_Subscriptions": "amazon-magazine-subscriptions-2023",
    "Subscription_Boxes": "amazon-subscription-boxes-2023",
}


def _parse_price(raw: Any) -> float:
    if raw is None:
        return math.nan
    if isinstance(raw, (int, float)):
        value = float(raw)
        return value if math.isfinite(value) else math.nan
    text = str(raw).replace(",", "")
    values = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
    if not values:
        return math.nan
    return float(sum(values[:2]) / len(values[:2]))


def prepare_amazon() -> dict[str, Any]:
    started = time.time()
    results: dict[str, Any] = {}
    for category, dataset_id in _AMAZON_CATEGORIES.items():
        path = RAW / f"Amazon_{category}.jsonl"
        users: list[str] = []
        items: list[str] = []
        user_map: dict[str, int] = {}
        item_map: dict[str, int] = {}
        u_list: list[int] = []
        i_list: list[int] = []
        ts_list: list[int] = []
        rating_list: list[int] = []
        verified_list: list[int] = []
        skipped = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                user = row.get("user_id")
                item = row.get("parent_asin") or row.get("asin")
                ts = row.get("timestamp")
                if not user or not item or ts is None:
                    skipped += 1
                    continue
                if user not in user_map:
                    user_map[user] = len(users)
                    users.append(user)
                if item not in item_map:
                    item_map[item] = len(items)
                    items.append(item)
                u_list.append(user_map[user])
                i_list.append(item_map[item])
                ts_list.append(int(round(float(ts) / 1000.0)))
                rating_list.append(int(round(float(row.get("rating", 0.0) or 0.0))))
                verified_list.append(1 if row.get("verified_purchase") else 0)
        arrays = {
            "user_idx": np.asarray(u_list, dtype=np.int32),
            "item_idx": np.asarray(i_list, dtype=np.int32),
            "timestamp": np.asarray(ts_list, dtype=np.int64),
            "rating": np.asarray(rating_list, dtype=np.uint8),
            "verified": np.asarray(verified_list, dtype=np.uint8),
            "user_ids": np.asarray(users, dtype=object).astype("U32"),
            "item_ids": np.asarray(items, dtype=object).astype("U32"),
        }
        out = OUT / f"{dataset_id}.npz"
        sha = _save_npz(out, **arrays)

        # Metadata for the item universe only.
        meta_path = RAW / f"Amazon_meta_{category}.jsonl"
        n_items = len(items)
        has_meta = np.zeros(n_items, dtype=np.uint8)
        avg_rating = np.full(n_items, np.nan, dtype=np.float32)
        rating_number = np.zeros(n_items, dtype=np.int32)
        price = np.full(n_items, np.nan, dtype=np.float32)
        main_category = np.full(n_items, "unknown", dtype="<U32")
        title_len = np.zeros(n_items, dtype=np.int32)
        with meta_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                asin = row.get("parent_asin")
                if asin not in item_map:
                    continue
                index = item_map[asin]
                has_meta[index] = 1
                avg_rating[index] = float(row.get("average_rating") or math.nan)
                rating_number[index] = int(row.get("rating_number") or 0)
                price[index] = _parse_price(row.get("price"))
                main_category[index] = str(row.get("main_category") or "unknown")[:32]
                title_len[index] = len(str(row.get("title") or ""))
        content_path = OUT / f"{dataset_id}_content.npz"
        content_sha = _save_npz(
            content_path,
            has_meta=has_meta,
            avg_rating=avg_rating,
            rating_number=rating_number,
            price=price,
            main_category=main_category,
            title_len=title_len,
        )
        meta = {
            "dataset_id": dataset_id,
            "category": category,
            "raw_file": path.name,
            "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "raw_meta_file": meta_path.name,
            "raw_meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            "processed_file": str(out.relative_to(ROOT)),
            "processed_sha256": sha,
            "content_file": str(content_path.relative_to(ROOT)),
            "content_sha256": content_sha,
            "n_users": len(users),
            "n_items": n_items,
            "n_interactions": len(u_list),
            "skipped_rows": skipped,
            "items_with_metadata": int(has_meta.sum()),
            "runtime_s": round(time.time() - started, 1),
        }
        _save_json(OUT / f"{dataset_id}_meta.json", meta)
        results[dataset_id] = meta
        _log(f"Amazon {category}: {meta['n_interactions']} reviews, {meta['n_users']} users, {meta['n_items']} items")
    return results


def prepare_kuairec() -> dict[str, Any]:
    started = time.time()
    import pyarrow.csv as pacsv

    zpath = RAW / "KuaiRec.zip"
    zf = zipfile.ZipFile(zpath)
    convert = pacsv.ConvertOptions(
        column_types={
            "user_id": "int32",
            "video_id": "int32",
            "timestamp": "float64",
            "watch_ratio": "float32",
            "play_duration": "int32",
            "video_duration": "int32",
        },
        include_columns=[
            "user_id",
            "video_id",
            "timestamp",
            "watch_ratio",
            "play_duration",
            "video_duration",
        ],
    )

    def read_matrix(member: str) -> dict[str, np.ndarray]:
        chunks: dict[str, list[np.ndarray]] = {
            key: [] for key in ("user_id", "video_id", "timestamp", "watch_ratio", "play_duration", "video_duration")
        }
        with zf.open(member) as handle:
            reader = pacsv.open_csv(
                handle,
                read_options=pacsv.ReadOptions(block_size=32 * 1024 * 1024),
                convert_options=convert,
            )
            for batch in reader:
                for key in chunks:
                    chunks[key].append(batch.column(key).to_numpy(zero_copy_only=False))
        return {key: np.concatenate(values) for key, values in chunks.items()}

    small = read_matrix("KuaiRec 2.0/data/small_matrix.csv")
    _log(f"KuaiRec small matrix rows: {len(small['user_id'])}")
    all_users = np.asarray(sorted(set(np.unique(small["user_id"]).tolist())), dtype=np.int64)
    all_items = np.asarray(sorted(set(np.unique(small["video_id"]).tolist())), dtype=np.int64)

    def encode(matrix: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "user_idx": np.searchsorted(all_users, matrix["user_id"]).astype(np.int32),
            "item_idx": np.searchsorted(all_items, matrix["video_id"]).astype(np.int32),
            "timestamp": matrix["timestamp"].astype(np.float64),
            "watch_ratio": np.clip(matrix["watch_ratio"], 0.0, 5.0).astype(np.float32),
            "play_duration": matrix["play_duration"].astype(np.int32),
            "video_duration": matrix["video_duration"].astype(np.int32),
        }

    small_encoded = encode(small)
    small_out = OUT / "kuairec_small.npz"
    small_sha = _save_npz(small_out, user_ids=all_users, item_ids=all_items, **small_encoded)
    del small, small_encoded
    _log(f"KuaiRec small saved in {round(time.time() - started, 1)} s")

    big = read_matrix("KuaiRec 2.0/data/big_matrix.csv")
    _log(f"KuaiRec big matrix rows: {len(big['user_id'])}")
    big_users = np.asarray(sorted(set(np.unique(big["user_id"]).tolist())), dtype=np.int64)
    big_items = np.asarray(sorted(set(np.unique(big["video_id"]).tolist())), dtype=np.int64)
    # big matrix ids are a superset check; map onto the same id universe when identical.
    if not np.array_equal(big_users, all_users) or not np.array_equal(big_items, all_items):
        _log(
            f"KuaiRec big id sets differ: users {len(big_users)} vs {len(all_users)}, "
            f"items {len(big_items)} vs {len(all_items)}; remapping to union"
        )
        union_users = np.asarray(sorted(set(all_users.tolist()) | set(big_users.tolist())), dtype=np.int64)
        union_items = np.asarray(sorted(set(all_items.tolist()) | set(big_items.tolist())), dtype=np.int64)
    else:
        union_users, union_items = all_users, all_items
    big_encoded = {
        "user_idx": np.searchsorted(union_users, big["user_id"]).astype(np.int32),
        "item_idx": np.searchsorted(union_items, big["video_id"]).astype(np.int32),
        "timestamp": big["timestamp"].astype(np.float64),
        "watch_ratio": np.clip(big["watch_ratio"], 0.0, 5.0).astype(np.float32),
    }
    big_out = OUT / "kuairec_big.npz"
    big_sha = _save_npz(big_out, user_ids=union_users, item_ids=union_items, **big_encoded)
    del big, big_encoded

    # Item category multi-hot content features.
    raw_categories: dict[int, list[int]] = {}
    with zf.open("KuaiRec 2.0/data/item_categories.csv") as handle:
        for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")):
            try:
                values = json.loads(row["feat"])
            except Exception:  # noqa: BLE001 - malformed category row
                values = []
            raw_categories[int(row["video_id"])] = [int(v) for v in values if isinstance(v, (int, float))]
    cat_ids = sorted({c for values in raw_categories.values() for c in values})
    cat_index = {c: idx for idx, c in enumerate(cat_ids)}
    item_cat = np.zeros((len(union_items), len(cat_ids) + 1), dtype=np.float32)
    item_primary = np.full(len(union_items), "unknown", dtype="U16")
    for position, raw_id in enumerate(union_items):
        cats = raw_categories.get(int(raw_id), [])
        for c in cats:
            item_cat[position, cat_index[c]] = 1.0
        if cats:
            item_primary[position] = f"cat_{cats[0]}"
    content_out = OUT / "kuairec_content.npz"
    content_sha = _save_npz(
        content_out,
        item_categories=item_cat,
        item_primary=item_primary,
        category_names=np.asarray([f"cat_{c}" for c in cat_ids]),
    )
    meta = {
        "dataset_id": "kuairec-v2",
        "raw_file": zpath.name,
        "raw_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(),
        "small_file": str(small_out.relative_to(ROOT)),
        "small_sha256": small_sha,
        "big_file": str(big_out.relative_to(ROOT)),
        "big_sha256": big_sha,
        "content_file": str(content_out.relative_to(ROOT)),
        "content_sha256": content_sha,
        "n_users_union": int(len(union_users)),
        "n_items_union": int(len(union_items)),
        "small_rows": int(len(np.load(small_out)["user_idx"])),
        "big_rows": int(len(np.load(big_out)["user_idx"])),
        "runtime_s": round(time.time() - started, 1),
    }
    _save_json(OUT / "kuairec_meta.json", meta)
    _log(f"KuaiRec prepared in {meta['runtime_s']} s")
    return meta


def _read_obd(zf: zipfile.ZipFile, member: str) -> dict[str, np.ndarray]:
    import pyarrow as pa
    import pyarrow.csv as pacsv

    columns = ["timestamp", "item_id", "position", "click", "propensity_score"]
    with zf.open(member) as handle:
        reader = pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(block_size=32 * 1024 * 1024),
            convert_options=pacsv.ConvertOptions(
                include_columns=columns,
                column_types={"item_id": "int64", "position": "int64", "click": "int64", "propensity_score": "float64"},
            ),
        )
        parts: dict[str, list[np.ndarray]] = {key: [] for key in columns}
        for batch in reader:
            for key in columns:
                column = batch.column(key)
                if key == "timestamp":
                    arr = column.cast(pa.int64()).to_numpy(zero_copy_only=False)
                    parts[key].append((arr // 1_000_000_000).astype(np.int64))
                elif key in ("item_id", "position", "click"):
                    parts[key].append(column.to_numpy(zero_copy_only=False).astype(np.int8 if key != "item_id" else np.int16))
                else:
                    parts[key].append(column.to_numpy(zero_copy_only=False).astype(np.float32))
    return {key: np.concatenate(values) for key, values in parts.items()}


def prepare_open_bandit() -> dict[str, Any]:
    started = time.time()
    zpath = RAW / "open_bandit_dataset.zip"
    zf = zipfile.ZipFile(zpath)
    results: dict[str, Any] = {}
    for policy, member in (
        ("random", "open_bandit_dataset/random/men/men.csv"),
        ("bts", "open_bandit_dataset/bts/men/men.csv"),
    ):
        arrays = _read_obd(zf, member)
        out = OUT / f"obd_{policy}_men.npz"
        sha = _save_npz(out, **arrays)
        results[policy] = {
            "file": str(out.relative_to(ROOT)),
            "sha256": sha,
            "rows": int(len(arrays["click"])),
            "clicks": int(arrays["click"].sum()),
            "unique_items": sorted(int(v) for v in np.unique(arrays["item_id"])),
            "unique_positions": sorted(int(v) for v in np.unique(arrays["position"])),
            "unique_propensities": sorted(float(v) for v in np.unique(arrays["propensity_score"]))[:10],
            "timestamp_min": int(arrays["timestamp"].min()),
            "timestamp_max": int(arrays["timestamp"].max()),
            "runtime_s": round(time.time() - started, 1),
        }
        _log(f"OBD {policy}/men rows {results[policy]['rows']} clicks {results[policy]['clicks']}")
    with zf.open("open_bandit_dataset/random/men/item_context.csv") as handle:
        context_rows = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")))
    item_ids = np.asarray([int(row["item_id"]) for row in context_rows], dtype=np.int16)
    numeric = np.asarray([float(row["item_feature_0"]) for row in context_rows], dtype=np.float32)
    categorical = np.empty((len(item_ids), 3), dtype="<U64")
    for position, row in enumerate(context_rows):
        categorical[position, 0] = row.get("item_feature_1", "")[:64]
        categorical[position, 1] = row.get("item_feature_2", "")[:64]
        categorical[position, 2] = row.get("item_feature_3", "")[:64]
    context_path = OUT / "obd_item_context.npz"
    context_sha = _save_npz(context_path, item_ids=item_ids, numeric=numeric, categorical=categorical)
    meta = {
        "dataset_id": "open-bandit-dataset-v1",
        "campaign": "men",
        "raw_file": zpath.name,
        "raw_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(),
        "item_context_file": str(context_path.relative_to(ROOT)),
        "item_context_sha256": context_sha,
        "policies": results,
        "runtime_s": round(time.time() - started, 1),
    }
    _save_json(OUT / "open_bandit_meta.json", meta)
    _log(f"Open Bandit prepared in {meta['runtime_s']} s")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        default="ml,lastfm,amazon,kuairec,obd",
        help="comma-separated subset: ml,lastfm,amazon,kuairec,obd",
    )
    args = parser.parse_args()
    selected = {part.strip() for part in args.only.split(",") if part.strip()}
    outputs: dict[str, Any] = {}
    if "ml" in selected:
        outputs["movielens32m"] = prepare_movielens()
    if "lastfm" in selected:
        outputs["lastfm2k"] = prepare_lastfm()
    if "amazon" in selected:
        outputs["amazon"] = prepare_amazon()
    if "kuairec" in selected:
        outputs["kuairec"] = prepare_kuairec()
    if "obd" in selected:
        outputs["open_bandit"] = prepare_open_bandit()
    _save_json(OUT / "preprocess_summary.json", outputs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
