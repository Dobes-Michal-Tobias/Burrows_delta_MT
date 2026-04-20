"""
main.py — Burrows' Delta Stylometric Analysis
==============================================
Entry point.  Run from the project root:

    python main.py
    python main.py --mfw 200
    python main.py --mfw 100 --linkage complete
    python main.py --no-biplot        # PCA without word arrows
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from stylometry import (
    load_texts,
    build_token_map,
    get_mfw,
    save_mfw_csv,
    build_frequency_matrix,
    compute_zscores,
    burrows_delta,
    save_delta_csv,
    cluster_and_plot,
    mds_plot,
    pca_plot,
    heatmap_plot,
)

# ---------------------------------------------------------------------------
# Paths  (raw strings — safe on Windows and Unix)
# ---------------------------------------------------------------------------
DATA_DIR        = r"data"
OUT_MFW_CSV     = r"output/mfw_stopwords.csv"
OUT_DENDROGRAM  = r"output/dendrogram.png"
OUT_MDS         = r"output/mds.png"
OUT_PCA         = r"output/pca.png"
OUT_HEATMAP     = r"output/heatmap.png"
OUT_DELTA_CSV   = r"output/delta_matrix.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stylometric analysis of Shakespeare sonnet translations "
                    "(Czech & English) using Burrows' Delta."
    )
    parser.add_argument(
        "--mfw", type=int, default=100, metavar="N",
        help="Number of Most Frequent Words used as features (default: 100).",
    )
    parser.add_argument(
        "--linkage", choices=["ward", "complete", "average", "single"],
        default="ward",
        help="Hierarchical clustering linkage method (default: ward).",
    )
    parser.add_argument(
        "--no-biplot", dest="biplot", action="store_false",
        help="Disable word-loading arrows on the PCA plot.",
    )
    parser.set_defaults(biplot=True)
    return parser.parse_args()


def print_summary(delta_df, top_n: int = 10) -> None:
    """Print ranked most-similar and most-distant text pairs."""
    labels = delta_df.index.tolist()
    pairs  = [
        (delta_df.loc[a, b], a, b)
        for i, a in enumerate(labels)
        for j, b in enumerate(labels)
        if j > i
    ]
    pairs.sort(key=lambda x: x[0])

    width = 64
    for heading, subset in [("MOST SIMILAR pairs", pairs[:top_n]),
                             ("MOST DISTANT pairs", list(reversed(pairs[-top_n:])))]:
        print("\n" + "=" * width)
        print(f"  {heading:^{width-4}}")
        print("=" * width)
        print(f"  {'Rank':<6}{'Text A':<26}{'Text B':<24}{'Δ':>6}")
        print("-" * width)
        for rank, (delta, a, b) in enumerate(subset, 1):
            print(f"  {rank:<6}{a:<26}{b:<24}{delta:>6.4f}")
    print("=" * width + "\n")


def main() -> None:
    args = parse_args()
    mfw_n   = args.mfw
    tag     = f"MFW={mfw_n}"

    print(f"\n[main] Loading texts from '{DATA_DIR}' ...")
    texts = load_texts(DATA_DIR)
    print(f"[main] {len(texts)} texts loaded: {', '.join(texts.keys())}")

    print("[main] Tokenizing (Unicode-aware — Czech diacritics preserved) ...")
    token_map = build_token_map(texts)

    print(f"[main] Extracting top-{mfw_n} Most Frequent Words ...")
    mfw = get_mfw(token_map, n=mfw_n)
    print(f"[main] MFW sample (first 10): {mfw[:10]}")

    save_mfw_csv(mfw, OUT_MFW_CSV)

    print("[main] Building relative-frequency matrix ...")
    freq_df = build_frequency_matrix(token_map, mfw)

    print("[main] Computing Z-scores ...")
    z_df = compute_zscores(freq_df)

    print("[main] Computing pairwise Burrows' Delta ...")
    delta_df = burrows_delta(z_df)

    # --- Save pairwise Delta matrix to CSV ---
    save_delta_csv(delta_df, OUT_DELTA_CSV)

    # --- Visualisations ---
    print(f"\n[main] Plotting dendrogram (linkage='{args.linkage}') ...")
    cluster_and_plot(
        delta_df, OUT_DENDROGRAM,
        linkage_method=args.linkage,
        title=f"Burrows' Delta — Dendrogram  ({tag})",
    )

    print("[main] Plotting MDS (Classical / PCoA) ...")
    mds_plot(
        delta_df, OUT_MDS,
        title=f"Burrows' Delta — MDS  ({tag})",
    )

    print("[main] Plotting PCA of Z-score vectors ...")
    pca_plot(
        z_df, OUT_PCA,
        n_top_words=10 if args.biplot else 0,
        title=f"Burrows' Delta — PCA  ({tag})",
    )

    print("[main] Plotting Delta heatmap ...")
    heatmap_plot(
        delta_df, OUT_HEATMAP,
        title=f"Burrows' Delta — Heatmap  ({tag})",
    )

    print_summary(delta_df)
    print(f"[main] Done.  All results saved in output/\n")
    print("  output/mfw_stopwords.csv ← MFW list (stopwords) with ranks")
    print("  output/delta_matrix.csv  ← full pairwise Delta matrix")
    print("  output/dendrogram.png    ← hierarchical clustering")
    print("  output/mds.png           ← 2D MDS projection of Delta distances")
    print("  output/pca.png           ← PCA of Z-score vectors + word arrows")
    print("  output/heatmap.png       ← annotated Delta heatmap\n")


if __name__ == "__main__":
    main()
