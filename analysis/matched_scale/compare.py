"""Compare a completed full run with the archived participant-level tables."""
import argparse
import json
from pathlib import Path

import pandas as pd

from analysis.matched_scale.run import METRICS
from common import config


def compare(run):
    if json.loads((run / "complete.json").read_text())["mode"] != "full":
        raise ValueError("Comparison requires a complete full run")
    matched = pd.read_csv(run / "participants.csv")
    pairs = []
    for (protocol, model), group in matched.groupby(["protocol", "model"]):
        baseline = pd.read_csv(config.ANALYSIS_OUT / "results" / f"per_subject_{protocol}.csv")
        baseline = baseline.loc[baseline.model.str.split("_").str[0] == model, ["subject", *METRICS]]
        if set(group.subject) != set(baseline.subject):
            raise ValueError(f"Different participant sets for {model} {protocol}")
        pair = group.merge(baseline, on="subject", validate="one_to_one", suffixes=("_matched", "_baseline"))
        for metric in METRICS:
            pair[metric + "_delta"] = pair[metric + "_matched"] - pair[metric + "_baseline"]
        pairs.append(pair)
    pd.concat(pairs, ignore_index=True).to_csv(run / "baseline_comparison.csv", index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    compare(parser.parse_args().run)
