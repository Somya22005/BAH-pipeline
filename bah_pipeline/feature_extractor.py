"""
Lomb-Scargle based fast feature extraction.
Replaces BLS (6 sec/star) with Lomb-Scargle (~0.05 sec/star) = 120x faster.
Extracts ~30 domain features per star for LightGBM classification.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from astropy.timeseries import LombScargle
from tqdm import tqdm


def lomb_scargle_periodogram(time, flux, min_period=0.5, max_period=30.0,
                             samples_per_peak=5):
    """
    Compute Lomb-Scargle periodogram.
    Returns (periods, power, best_period, best_power).
    """
    ls = LombScargle(time, flux)
    frequency, power = ls.autopower(
        minimum_frequency=1.0 / max_period,
        maximum_frequency=1.0 / min_period,
        samples_per_peak=samples_per_peak
    )
    periods = 1.0 / frequency
    best_idx = np.argmax(power)
    return periods, power, periods[best_idx], power[best_idx]


def phase_fold(time, flux, period, epoch=None):
    """Phase-fold a light curve at a given period."""
    if epoch is None:
        epoch = time[0]
    phase = np.mod(time - epoch, period) / period
    sort_idx = np.argsort(phase)
    return phase[sort_idx], flux[sort_idx]


def estimate_transit_params(phase, flux, n_bins=200):
    """
    Estimate transit depth, duration, epoch from phase-folded light curve
    using a simple binned minimum search (fast box approximation).
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_flux = np.zeros(n_bins)
    bin_count = np.zeros(n_bins)

    indices = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    np.add.at(bin_flux, indices, flux)
    np.add.at(bin_count, indices, 1)

    valid = bin_count > 0
    bin_flux[valid] /= bin_count[valid]
    bin_flux[~valid] = np.median(flux)

    # Find the deepest contiguous dip
    median_flux = np.median(bin_flux)
    below = bin_flux < (median_flux - 0.5 * np.std(bin_flux))

    if np.sum(below) == 0:
        min_idx = np.argmin(bin_flux)
        depth = median_flux - bin_flux[min_idx]
        epoch_phase = bin_centers[min_idx]
        duration_phase = 1.0 / n_bins
    else:
        # Find contiguous region of dip
        dip_indices = np.where(below)[0]
        min_idx = dip_indices[np.argmin(bin_flux[dip_indices])]
        depth = median_flux - bin_flux[min_idx]
        epoch_phase = bin_centers[min_idx]
        duration_phase = np.sum(below) / n_bins

    return depth, duration_phase, epoch_phase


def extract_features_single(time, flux, kepid, min_period=0.5, max_period=30.0):
    """
    Extract ~30 features from a single star's cleaned light curve.
    Uses Lomb-Scargle instead of BLS for speed.
    """
    features = {"kepid": int(kepid)}

    if time is None or flux is None or len(time) < 100:
        return None

    # ---- 1. Lomb-Scargle Periodogram ----
    try:
        periods, power, best_period, best_power = lomb_scargle_periodogram(
            time, flux, min_period, max_period
        )
    except Exception:
        return None

    features["ls_best_period"] = best_period
    features["ls_best_power"] = best_power

    # Top 3 peaks
    sorted_idx = np.argsort(power)[::-1]
    for rank in range(3):
        if rank < len(sorted_idx):
            features[f"ls_peak_{rank+1}_period"] = periods[sorted_idx[rank]]
            features[f"ls_peak_{rank+1}_power"] = power[sorted_idx[rank]]
        else:
            features[f"ls_peak_{rank+1}_period"] = 0.0
            features[f"ls_peak_{rank+1}_power"] = 0.0

    # Period ratios (harmonic check)
    if features["ls_peak_1_period"] > 0:
        features["period_ratio_2_1"] = features["ls_peak_2_period"] / features["ls_peak_1_period"]
        features["period_ratio_3_1"] = features["ls_peak_3_period"] / features["ls_peak_1_period"]
    else:
        features["period_ratio_2_1"] = 0.0
        features["period_ratio_3_1"] = 0.0

    # Mean and max power
    features["ls_mean_power"] = float(np.mean(power))
    features["ls_power_snr"] = best_power / (np.mean(power) + 1e-10)

    # ---- 2. Phase Fold at Best Period ----
    phase, folded_flux = phase_fold(time, flux, best_period)

    # ---- 3. Transit Parameters from Phase-Folded Curve ----
    depth, duration_phase, epoch_phase = estimate_transit_params(phase, folded_flux)

    features["transit_depth"] = depth
    features["transit_duration_phase"] = duration_phase
    features["transit_duration_hours"] = duration_phase * best_period * 24.0
    features["transit_epoch_phase"] = epoch_phase

    # ---- 4. In-Transit vs Out-of-Transit Statistics ----
    half_dur = duration_phase / 2.0
    in_mask = np.abs(phase - epoch_phase) < half_dur
    # Handle wrap-around
    in_mask |= np.abs(phase - epoch_phase - 1.0) < half_dur
    in_mask |= np.abs(phase - epoch_phase + 1.0) < half_dur

    in_transit = folded_flux[in_mask]
    out_transit = folded_flux[~in_mask]

    if len(in_transit) > 0 and len(out_transit) > 0:
        features["in_transit_mean"] = float(np.mean(in_transit))
        features["out_transit_mean"] = float(np.mean(out_transit))
        features["in_transit_std"] = float(np.std(in_transit))
        features["out_transit_std"] = float(np.std(out_transit))

        baseline_rms = float(np.std(out_transit))
        n_in = len(in_transit)
        depth_uncertainty = baseline_rms / np.sqrt(n_in) if n_in > 0 else 1.0
        features["transit_snr"] = depth / (depth_uncertainty + 1e-10)
        features["n_in_transit_points"] = n_in
    else:
        features["in_transit_mean"] = 0.0
        features["out_transit_mean"] = 0.0
        features["in_transit_std"] = 0.0
        features["out_transit_std"] = 0.0
        features["transit_snr"] = 0.0
        features["n_in_transit_points"] = 0

    # ---- 5. Odd-Even Transit Depth Ratio (eclipsing binary detector) ----
    n_transits = int(np.floor((time[-1] - time[0]) / best_period))
    if n_transits >= 2:
        odd_depths, even_depths = [], []
        for i in range(n_transits):
            t_center = time[0] + (i + epoch_phase) * best_period
            t_start = t_center - (duration_phase * best_period / 2.0)
            t_end = t_center + (duration_phase * best_period / 2.0)
            transit_mask = (time >= t_start) & (time <= t_end)
            if np.sum(transit_mask) > 0:
                transit_depth_i = np.median(flux[~transit_mask]) - np.median(flux[transit_mask])
                if i % 2 == 0:
                    even_depths.append(transit_depth_i)
                else:
                    odd_depths.append(transit_depth_i)

        odd_mean = np.mean(odd_depths) if len(odd_depths) > 0 else 0.0
        even_mean = np.mean(even_depths) if len(even_depths) > 0 else 0.0
        features["odd_even_ratio"] = odd_mean / (even_mean + 1e-10) if even_mean != 0 else 1.0
    else:
        features["odd_even_ratio"] = 1.0

    # ---- 6. Global Flux Statistics ----
    features["flux_mean"] = float(np.mean(flux))
    features["flux_std"] = float(np.std(flux))
    features["flux_skew"] = float(skew(flux))
    features["flux_kurtosis"] = float(kurtosis(flux))
    features["flux_median"] = float(np.median(flux))
    features["flux_range"] = float(np.ptp(flux))
    features["n_data_points"] = len(flux)
    features["time_baseline_days"] = float(time[-1] - time[0])

    return features


def extract_features_batch(clean_dir, kepids, labels, min_period=0.5, max_period=30.0,
                           output_csv=None):
    """
    Extract features for all stars in batch.
    Loads cleaned light curves from clean_dir and runs Lomb-Scargle + feature engineering.
    """
    all_features = []
    for kepid, label in tqdm(zip(kepids, labels), total=len(kepids), desc="Extracting Features"):
        filepath = os.path.join(clean_dir, f"KIC_{int(kepid)}.npz")
        if not os.path.exists(filepath):
            continue
        data = np.load(filepath)
        time, flux = data["time"], data["flux"]

        feats = extract_features_single(time, flux, kepid, min_period, max_period)
        if feats is not None:
            feats["label"] = label
            all_features.append(feats)

    df = pd.DataFrame(all_features)

    if output_csv is not None:
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"[SAVED] Features -> {output_csv}  ({len(df)} stars, {len(df.columns)-2} features)")

    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BAH Pipeline - Feature Extraction (Lomb-Scargle)")
    parser.add_argument("--clean_dir", type=str, default="data/bah_clean",
                        help="Dir with cleaned .npz light curves")
    parser.add_argument("--dataset_npz", type=str, default="data/bah_dataset_2048.npz",
                        help="Dataset .npz (for kepid/label mapping)")
    parser.add_argument("--output_csv", type=str, default="data/bah_features.csv",
                        help="Output features CSV")
    args = parser.parse_args()

    data = np.load(args.dataset_npz)
    kepids = data["kepids"]
    labels = data["y"]

    extract_features_batch(args.clean_dir, kepids, labels, output_csv=args.output_csv)
