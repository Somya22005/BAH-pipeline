import os
import sys
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import lightkurve as lk
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d

# Add parent directory to path to access src if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.catalog import download_catalog, load_catalog

def preprocess_and_resample(time, flux, target_length=2048):
    """
    Cleans, normalizes, and resamples a light curve to a fixed length of target_length (e.g. 2048).
    """
    mask = np.isfinite(time) & np.isfinite(flux)
    t, f = time[mask], flux[mask]
    
    if len(t) < 100:
        return None
        
    med = np.median(f)
    if med != 0:
        f = f / med
        
    try:
        window = min(101, len(f) if len(f) % 2 != 0 else len(f) - 1)
        if window > 5:
            trend = savgol_filter(f, window_length=window, polyorder=3)
            f = f / trend
    except Exception:
        pass
        
    std = np.std(f)
    if std > 0:
        f = (f - np.mean(f)) / std
    else:
        f = f - np.mean(f)
        
    t_uniform = np.linspace(t.min(), t.max(), target_length)
    interp_func = interp1d(t, f, kind='linear', fill_value="extrapolate")
    f_resampled = interp_func(t_uniform)
    
    return f_resampled.astype(np.float32)

def process_single_star(kepid, label, target_length=2048):
    search_target = f"KIC {int(kepid)}"
    try:
        search = lk.search_lightcurve(search_target, mission="Kepler", cadence="long")
        if len(search) == 0:
            return None, label, kepid
        
        lc = search[0].download()
        if lc is None:
            return None, label, kepid
            
        resampled_flux = preprocess_and_resample(lc.time.value, lc.flux.value, target_length)
        if resampled_flux is None:
            return None, label, kepid
            
        return resampled_flux, label, kepid
    except Exception:
        return None, label, kepid

def download_and_build_dataset(num_stars=50, target_length=2048, max_workers=4, output_file="data/dataset_2048.npz"):
    catalog_path = "data/catalogs/koi_catalog.csv"
    if not os.path.exists(catalog_path):
        print("[INFO] Downloading NASA KOI Catalog...")
        catalog_df = download_catalog(catalog_path)
    else:
        catalog_df = load_catalog(catalog_path)
        
    confirmed = catalog_df[catalog_df["koi_disposition"] == "CONFIRMED"].dropna(subset=["kepid"])
    false_pos = catalog_df[catalog_df["koi_disposition"] == "FALSE POSITIVE"].dropna(subset=["kepid"])
    
    n_per_class = num_stars // 2
    confirmed_sample = confirmed.sample(n=min(n_per_class, len(confirmed)), random_state=42)
    false_pos_sample = false_pos.sample(n=min(n_per_class, len(false_pos)), random_state=42)
    
    targets = []
    for _, row in confirmed_sample.iterrows():
        targets.append((row["kepid"], 1))
    for _, row in false_pos_sample.iterrows():
        targets.append((row["kepid"], 0))
        
    print(f"\n[INFO] Starting download and preprocessing for {len(targets)} stars...")
    print(f"[INFO] Target sequence shape: ({target_length}, 1)")
    
    X_list, y_list, kepids_list = [], [], []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_star, kepid, label, target_length) for kepid, label in targets]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing Light Curves"):
            flux, label, kepid = future.result()
            if flux is not None:
                X_list.append(flux)
                y_list.append(label)
                kepids_list.append(kepid)
                
    if len(X_list) == 0:
        print("[ERROR] No light curves downloaded successfully.")
        return
        
    X = np.array(X_list, dtype=np.float32)[..., np.newaxis] # (N, 2048, 1)
    y = np.array(y_list, dtype=np.int64)
    kepids = np.array(kepids_list, dtype=np.int64)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    np.savez_compressed(output_file, X=X, y=y, kepids=kepids)
    print(f"\n[SUCCESS] Dataset successfully built and saved to: {output_file}")
    print(f"Dataset summary: X shape = {X.shape}, y shape = {y.shape}")
    print(f"Class distribution -> Planets (1): {np.sum(y == 1)}, Non-Planets (0): {np.sum(y == 0)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scalable Exoplanet Light Curve Dataset Downloader")
    parser.add_argument("--num_stars", type=int, default=20, help="Total number of stars to download (5 to 10000)")
    parser.add_argument("--target_length", type=int, default=2048, help="Target sequence length (default: 2048)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel download threads")
    parser.add_argument("--output", type=str, default="data/dataset_2048.npz", help="Output .npz file path")
    
    args = parser.parse_args()
    download_and_build_dataset(num_stars=args.num_stars, target_length=args.target_length, max_workers=args.workers, output_file=args.output)
