"""
Scalable dataset downloader.
Downloads Kepler light curves from NASA via Lightkurve, preprocesses them,
and saves as a single .npz file ready for both Track 1 (DL) and Track 2 (LightGBM).
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import lightkurve as lk

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bah_pipeline.preprocessing import preprocess_lightcurve
from src.catalog import download_catalog, load_catalog


def download_single_star(kepid, label, target_length=2048):
    """Download and preprocess one star. Returns (resampled, clean_time, clean_flux, label, kepid)."""
    search_target = f"KIC {int(kepid)}"
    try:
        search = lk.search_lightcurve(search_target, mission="Kepler", cadence="long")
        if len(search) == 0:
            return None, None, None, label, kepid

        # Download all quarters and stitch for maximum data coverage
        lc_collection = search.download_all()
        if lc_collection is None or len(lc_collection) == 0:
            return None, None, None, label, kepid

        lc = lc_collection.stitch()
        time_raw = lc.time.value
        flux_raw = lc.flux.value

        resampled, t_clean, f_clean = preprocess_lightcurve(
            time_raw, flux_raw, target_length=target_length
        )
        if resampled is None:
            return None, None, None, label, kepid

        return resampled, t_clean, f_clean, label, kepid
    except Exception:
        return None, None, None, label, kepid


def build_dataset(num_stars=50, target_length=2048, max_workers=4,
                  output_npz="data/bah_dataset_2048.npz",
                  output_clean_dir="data/bah_clean"):
    """
    Download a balanced dataset of confirmed planets (label=1) and
    false positives (label=0), preprocess, and save.
    """
    catalog_path = os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        "data", "catalogs", "koi_catalog.csv"
    )
    if not os.path.exists(catalog_path):
        print("[INFO] Downloading NASA KOI Catalog...")
        catalog_df = download_catalog(catalog_path)
    else:
        catalog_df = load_catalog(catalog_path)

    confirmed = catalog_df[catalog_df["koi_disposition"] == "CONFIRMED"].dropna(subset=["kepid"])
    false_pos = catalog_df[catalog_df["koi_disposition"] == "FALSE POSITIVE"].dropna(subset=["kepid"])

    # Deduplicate by kepid (one entry per star)
    confirmed = confirmed.drop_duplicates(subset=["kepid"])
    false_pos = false_pos.drop_duplicates(subset=["kepid"])

    n_per_class = num_stars // 2
    confirmed_sample = confirmed.sample(n=min(n_per_class, len(confirmed)), random_state=42)
    false_pos_sample = false_pos.sample(n=min(n_per_class, len(false_pos)), random_state=42)

    targets = []
    for _, row in confirmed_sample.iterrows():
        targets.append((row["kepid"], 1))
    for _, row in false_pos_sample.iterrows():
        targets.append((row["kepid"], 0))

    print(f"\n{'='*60}")
    print(f"BAH PIPELINE - DATASET BUILDER")
    print(f"{'='*60}")
    print(f"Total targets     : {len(targets)}")
    print(f"Confirmed planets : {min(n_per_class, len(confirmed))}")
    print(f"False positives   : {min(n_per_class, len(false_pos))}")
    print(f"Sequence length   : {target_length}")
    print(f"Workers           : {max_workers}")
    print(f"{'='*60}\n")

    X_list, y_list, kepids_list = [], [], []
    clean_data = {}  # kepid -> (time, flux) for feature extraction

    os.makedirs(output_clean_dir, exist_ok=True)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_single_star, kepid, label, target_length): kepid
            for kepid, label in targets
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            resampled, t_clean, f_clean, label, kepid = future.result()
            if resampled is not None:
                X_list.append(resampled)
                y_list.append(label)
                kepids_list.append(kepid)

                # Save clean time series for Track 2 feature extraction
                np.savez_compressed(
                    os.path.join(output_clean_dir, f"KIC_{int(kepid)}.npz"),
                    time=t_clean, flux=f_clean
                )

    if len(X_list) == 0:
        print("[ERROR] No light curves downloaded. Check network / catalog.")
        return

    X = np.array(X_list, dtype=np.float32)[..., np.newaxis]  # (N, 2048, 1)
    y = np.array(y_list, dtype=np.int64)
    kepids = np.array(kepids_list, dtype=np.int64)

    os.makedirs(os.path.dirname(output_npz), exist_ok=True)
    np.savez_compressed(output_npz, X=X, y=y, kepids=kepids)

    print(f"\n{'='*60}")
    print(f"DATASET SAVED")
    print(f"{'='*60}")
    print(f"NPZ file         : {output_npz}")
    print(f"Clean curves dir  : {output_clean_dir}")
    print(f"X shape           : {X.shape}")
    print(f"y shape           : {y.shape}")
    print(f"Planets (1)       : {np.sum(y == 1)}")
    print(f"Non-Planets (0)   : {np.sum(y == 0)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAH Pipeline - Dataset Builder")
    parser.add_argument("--num_stars", type=int, default=50,
                        help="Total stars to download (5 to 10000)")
    parser.add_argument("--target_length", type=int, default=2048,
                        help="Resampled sequence length")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel download threads")
    parser.add_argument("--output_npz", type=str, default="data/bah_dataset_2048.npz",
                        help="Output .npz for Track 1 (DL)")
    parser.add_argument("--output_clean", type=str, default="data/bah_clean",
                        help="Output dir for clean curves (Track 2)")
    args = parser.parse_args()

    build_dataset(
        num_stars=args.num_stars,
        target_length=args.target_length,
        max_workers=args.workers,
        output_npz=args.output_npz,
        output_clean_dir=args.output_clean
    )
