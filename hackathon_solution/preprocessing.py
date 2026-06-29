"""
Fast preprocessing utilities for exoplanet light curves.
Handles cleaning, normalization, resampling, and data augmentation.
"""
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d


def sigma_clip(flux, threshold=5.0, max_iter=3):
    """Iterative sigma clipping to remove extreme outliers."""
    mask = np.ones(len(flux), dtype=bool)
    for _ in range(max_iter):
        med = np.median(flux[mask])
        std = np.std(flux[mask])
        if std == 0:
            break
        new_mask = np.abs(flux - med) < threshold * std
        if np.sum(new_mask) == np.sum(mask):
            break
        mask = new_mask
    return mask


def detrend_savgol(flux, window=101, poly=3):
    """Remove long-term stellar variability using Savitzky-Golay filter."""
    if len(flux) < window:
        window = len(flux) if len(flux) % 2 != 0 else len(flux) - 1
    if window < 5:
        return flux
    try:
        trend = savgol_filter(flux, window_length=window, polyorder=poly)
        # Avoid division by zero
        trend[trend == 0] = 1.0
        return flux / trend
    except Exception:
        return flux


def clean_and_normalize(time, flux, sigma_thresh=5.0, savgol_window=101, savgol_poly=3):
    """
    Full cleaning pipeline:
    1. Remove NaN/Inf
    2. Sigma clip outliers
    3. Savitzky-Golay detrending
    4. Zero-mean, unit-variance standardization
    """
    # Step 1: Remove NaN/Inf
    mask = np.isfinite(time) & np.isfinite(flux)
    t, f = time[mask], flux[mask]

    if len(t) < 100:
        return None, None

    # Step 2: Median normalize before sigma clip
    med = np.median(f)
    if med != 0:
        f = f / med

    # Step 3: Sigma clip
    clip_mask = sigma_clip(f, threshold=sigma_thresh)
    t, f = t[clip_mask], f[clip_mask]

    if len(t) < 100:
        return None, None

    # Step 4: Detrend
    f = detrend_savgol(f, window=savgol_window, poly=savgol_poly)

    # Step 5: Standardize
    std = np.std(f)
    if std > 0:
        f = (f - np.mean(f)) / std
    else:
        f = f - np.mean(f)

    return t, f.astype(np.float32)


def resample_uniform(time, flux, target_length=2048):
    """Resample irregular time series to uniform grid via linear interpolation."""
    if time is None or flux is None:
        return None
    if len(time) < 10:
        return None

    t_uniform = np.linspace(time.min(), time.max(), target_length)
    interp_func = interp1d(time, flux, kind='linear', fill_value="extrapolate")
    f_resampled = interp_func(t_uniform)

    return f_resampled.astype(np.float32)


def preprocess_lightcurve(time, flux, target_length=2048, sigma_thresh=5.0,
                          savgol_window=101, savgol_poly=3):
    """
    Complete preprocessing: clean -> normalize -> resample to fixed length.
    Returns resampled flux of shape (target_length,) or None on failure.
    Also returns cleaned (time, flux) for feature extraction.
    """
    t_clean, f_clean = clean_and_normalize(
        time, flux, sigma_thresh, savgol_window, savgol_poly
    )

    if t_clean is None:
        return None, None, None

    f_resampled = resample_uniform(t_clean, f_clean, target_length)

    return f_resampled, t_clean, f_clean


# ============================================================
# DATA AUGMENTATION (for Deep Learning training)
# ============================================================

def augment_gaussian_noise(flux, std=0.05):
    """Add Gaussian noise to simulate photometric noise variations."""
    noise = np.random.normal(0, std, size=flux.shape).astype(np.float32)
    return flux + noise


def augment_time_shift(flux, max_shift_frac=0.1):
    """Circular shift along time axis to simulate phase variation."""
    shift = int(len(flux) * np.random.uniform(-max_shift_frac, max_shift_frac))
    return np.roll(flux, shift)


def augment_flux_scale(flux, scale_range=(0.9, 1.1)):
    """Random scaling to simulate different transit depths."""
    scale = np.random.uniform(*scale_range)
    return flux * scale


def augment_random_mask(flux, mask_ratio=0.05):
    """Zero out random segments to simulate data gaps."""
    result = flux.copy()
    n_mask = int(len(flux) * mask_ratio)
    if n_mask < 1:
        return result
    # Create a contiguous gap
    start = np.random.randint(0, len(flux) - n_mask)
    result[start:start + n_mask] = 0.0
    return result


def apply_augmentations(flux, noise_prob=0.5, noise_std=0.05,
                        shift_prob=0.3, scale_prob=0.3,
                        mask_prob=0.2, mask_ratio=0.05):
    """Apply random augmentations with given probabilities."""
    aug = flux.copy()

    if np.random.random() < noise_prob:
        aug = augment_gaussian_noise(aug, std=noise_std)

    if np.random.random() < shift_prob:
        aug = augment_time_shift(aug)

    if np.random.random() < scale_prob:
        aug = augment_flux_scale(aug)

    if np.random.random() < mask_prob:
        aug = augment_random_mask(aug, mask_ratio=mask_ratio)

    return aug
