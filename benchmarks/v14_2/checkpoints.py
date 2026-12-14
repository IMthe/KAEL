"""Report checkpoint effects from the paired bootstrap-surface comparisons."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).parent / "results" / "paired_comparisons.csv"
    parser.add_argument("table", type=Path, nargs="?", default=default)
    args = parser.parse_args()
    pairs = pd.read_csv(args.table)
    for method in ("GP_EI", "KAEL_no_formula", "KAEL_no_AL", "Random"):
        for metric in ("normalized_simple_regret", "ceiling_pred_error"):
            if method == "Random" and metric == "ceiling_pred_error":
                continue
            block = pairs[(pairs.comparator == method) & (pairs.metric == metric)]
            print(f"KAEL vs {method} | {metric}")
            for step in (1, 2, 4, 8):
                d = block[block["round"] == step]
                if (len(d) != 10 or d.condition.nunique() != 10
                        or not d.n_pairs.eq(30).all()
                        or d[["kael_mean", "comp_mean", "p_holm"]].isna().any().any()):
                    raise ValueError(f"Incomplete comparison for {method}, {metric}, round {step}")
                kael, baseline = d.kael_mean.mean(), d.comp_mean.mean()
                reduction = 100 * (1 - kael / baseline) if baseline else float("nan")
                wins = ((d.kael_mean < d.comp_mean) & (d.p_holm < 0.05)).sum()
                print(f"  round {step} | means {kael:.6f} vs {baseline:.6f} | "
                      f"reduction {reduction:.2f}% | lower with Holm P < 0.05 in {wins}/10")


if __name__ == "__main__":
    main()
