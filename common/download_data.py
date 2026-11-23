"""Tai tac vu oddball tu OpenNeuro (ds004621) cho cac nguoi tham gia chi dinh.

Vi du:
    python -m common.download_data --subjects 1 2 3
    python -m common.download_data --all
"""
import argparse
import logging
from datetime import datetime

import openneuro

from common import config


def setup_logging():
    config.LOGS.mkdir(exist_ok=True)
    path = config.LOGS / f"download_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(path), logging.StreamHandler()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sequential", action="store_true",
                    help="tai tung nguoi mot (nguoi nao xong la dung duoc ngay), tu thu lai khi loi mang")
    args = ap.parse_args()
    setup_logging()

    subjects = range(1, config.N_SUBJECTS + 1) if args.all else args.subjects
    include = ["participants.tsv", "participants.json", "dataset_description.json",
               f"task-{config.TASK}_eeg.json", f"task-{config.TASK}_events.json"]
    suffixes = ["channels.tsv", "eeg.eeg", "eeg.vhdr", "eeg.vmrk", "events.tsv"]
    for s in subjects:
        sub = f"sub-{s:02d}"
        include += [f"{sub}/eeg/{sub}_task-{config.TASK}_{suf}" for suf in suffixes]

    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    logging.info("Tai %s cho subjects %s -> %s", config.OPENNEURO_ID, list(subjects), config.DATA_RAW)
    if not args.sequential:
        openneuro.download(dataset=config.OPENNEURO_ID, target_dir=str(config.DATA_RAW), include=include)
    else:
        common = include[:5]
        for s in subjects:
            sub = f"sub-{s:02d}"
            inc = common + [p for p in include if p.startswith(sub + "/")]
            for attempt in range(1, 6):
                try:
                    openneuro.download(dataset=config.OPENNEURO_ID, target_dir=str(config.DATA_RAW), include=inc)
                    logging.info("%s: tai xong", sub)
                    break
                except Exception as e:  # loi mang -> thu lai
                    logging.info("%s: loi lan %d: %s", sub, attempt, e)
    logging.info("Xong.")


if __name__ == "__main__":
    main()
