"""Summarise test.py's CSV files as in Table I of the paper.

For every object, the grasps of all viewpoints are pooled, ranked by epsilon quality and the
10 best are averaged (epsilon and intersection volume, reported in cm^3); the per-object values
are then averaged over the objects. The same is done for the released GraspIt! grasps
(simulated annealing, re-evaluated by test.py --graspit). Timing: Multi-FinGAN generation time
and total time (generation + contact/intersection/quality evaluation) per viewpoint batch of
NUM_GRASPS grasps; GraspIt! planning time per object from the released time.txt.

Usage: python docker/summarize.py <save_folder> [--sets egad ycb] [--top 10]
"""
import argparse
import os

import numpy as np
import pandas as pd

PAPER = {  # Table I: epsilon, interpenetration (cm^3), grasp sampling time (s)
    ("graspit", "ycb"): (0.75, 2.63, 32.79), ("graspit", "egad"): (0.75, 1.03, 29.88),
    ("multifin_gan", "ycb"): (0.85, 6.88, 1.33), ("multifin_gan", "egad"): (0.86, 1.01, 1.28),
}


def top_k(df, key, quality, inter, k):
    rows = []
    for _, group in df.groupby(key):
        best = group.sort_values(quality, ascending=False).head(k)
        rows.append((best[quality].mean(), best[inter].mean() * 1e6))
    return np.asarray(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("save_folder")
    parser.add_argument("--sets", nargs="+", default=["egad", "ycb"])
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--num_grasps", type=int, default=110, help="grasps per viewpoint used by test.py")
    args = parser.parse_args()
    ok = True
    for test_set in args.sets:
        mfg_csv = os.path.join(args.save_folder, "multifin_gan", test_set + "_results.csv")
        git_csv = os.path.join(args.save_folder, "graspit", test_set + "_results.csv")
        for method, path in (("graspit", git_csv), ("multifin_gan", mfg_csv)):
            if not os.path.exists(path):
                print("[summary] %s %s: missing %s" % (method, test_set, path))
                ok = False
                continue
            df = pd.read_csv(path)
            if method == "graspit":
                res = top_k(df, "Objects name", "Epsilon quality", "Intersection", args.top)
                times = df.groupby("Objects name")["Time for graspit"].first()
                timing = "planning time per object %.2f s" % times.mean()
                n_obj, n_grasps = len(res), len(df)
            else:
                res = top_k(df, "Object id", "Qualities", "Intersection", args.top)
                n = args.num_grasps
                timing = ("per viewpoint (%d grasps): generation %.3f s, total incl. evaluation %.2f s" % (
                    n, df["Average time per grasp generating"].mean() * n, df["Average time total"].mean() * n))
                n_obj, n_grasps = len(res), len(df)
                positive = (df["Qualities"] > 0).mean() * 100
                timing += "; grasps with epsilon>0: %.1f%%" % positive
            p_eps, p_int, p_time = PAPER[(method, test_set)]
            print("[summary] %-12s %-4s: %d objects, %d grasps; top-%d avg epsilon %.3f (paper %.2f), "
                  "avg interpenetration %.2f cm^3 (paper %.2f); %s (paper %.2f s)" % (
                      method, test_set, n_obj, n_grasps, args.top, res[:, 0].mean(), p_eps,
                      res[:, 1].mean(), p_int, timing, p_time))
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
