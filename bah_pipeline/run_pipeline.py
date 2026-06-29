"""
One-command runner: executes the full BAH pipeline end-to-end.

Usage:
  python run_pipeline.py --num_stars 100 --run_all
  python run_pipeline.py --track1_only
  python run_pipeline.py --track2_only
  python run_pipeline.py --ensemble_only
"""
import os
import sys
import argparse
import time

sys.path.append(os.path.dirname(__file__))


def run_download(num_stars, workers):
    print("\n" + "=" * 60)
    print("  STEP 1/4 - DOWNLOADING & PREPROCESSING DATA")
    print("=" * 60)
    from download_data import build_dataset
    build_dataset(
        num_stars=num_stars,
        max_workers=workers,
        output_npz="data/bah_dataset_2048.npz",
        output_clean_dir="data/bah_clean"
    )


def run_feature_extraction():
    print("\n" + "=" * 60)
    print("  STEP 2/4 - LOMB-SCARGLE FEATURE EXTRACTION")
    print("=" * 60)
    import numpy as np
    from feature_extractor import extract_features_batch

    data = np.load("data/bah_dataset_2048.npz")
    extract_features_batch(
        clean_dir="data/bah_clean",
        kepids=data["kepids"],
        labels=data["y"],
        output_csv="data/bah_features.csv"
    )


def run_track1():
    print("\n" + "=" * 60)
    print("  STEP 3a/4 - TRACK 1: Conv1D + Transformer TRAINING")
    print("=" * 60)
    from train_dl import train
    train("data/bah_dataset_2048.npz")


def run_track2():
    print("\n" + "=" * 60)
    print("  STEP 3b/4 - TRACK 2: LightGBM TRAINING")
    print("=" * 60)
    from train_lgbm import train_lgbm
    train_lgbm("data/bah_features.csv")


def run_ensemble():
    print("\n" + "=" * 60)
    print("  STEP 4/4 - ENSEMBLE")
    print("=" * 60)
    from ensemble import ensemble
    ensemble(auto_weight=True)


def main():
    parser = argparse.ArgumentParser(description="BAH Exoplanet Detection Pipeline - Full Runner")
    parser.add_argument("--num_stars", type=int, default=100,
                        help="Number of stars to download (5-10000)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel download threads")
    parser.add_argument("--run_all", action="store_true",
                        help="Run the complete pipeline end-to-end")
    parser.add_argument("--download_only", action="store_true",
                        help="Only download and preprocess data")
    parser.add_argument("--features_only", action="store_true",
                        help="Only extract features (data must exist)")
    parser.add_argument("--track1_only", action="store_true",
                        help="Only train Track 1 (DL)")
    parser.add_argument("--track2_only", action="store_true",
                        help="Only train Track 2 (LightGBM)")
    parser.add_argument("--ensemble_only", action="store_true",
                        help="Only run ensemble (both tracks must be trained)")
    args = parser.parse_args()

    t_start = time.perf_counter()

    if args.run_all:
        run_download(args.num_stars, args.workers)
        run_feature_extraction()
        run_track1()
        run_track2()
        run_ensemble()
    elif args.download_only:
        run_download(args.num_stars, args.workers)
    elif args.features_only:
        run_feature_extraction()
    elif args.track1_only:
        run_track1()
    elif args.track2_only:
        run_track2()
    elif args.ensemble_only:
        run_ensemble()
    else:
        print("Please specify a mode: --run_all, --download_only, --track1_only, --track2_only, --ensemble_only")
        parser.print_help()
        return

    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE - Total time: {elapsed:.1f} seconds ({elapsed/60:.1f} min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
