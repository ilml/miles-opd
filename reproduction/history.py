"""Read only the experiment's scalar metrics, using each metric family's own step."""
import argparse
import json
import re

FIELDS = {
    "train": ("loss", "grad_norm", "pg_loss", "opd_reverse_kl"),
    "rollout": ("raw_reward", "response_len/mean", "log_probs", "teacher_log_probs", "opd_reverse_kl"),
    "eval": ("dapo_heldout", "dapo_heldout/response_len/mean", "dapo_heldout-truncated_ratio"),
}


def selected(row):
    for group, names in FIELDS.items():
        step = f"{group}/step"
        keys = [f"{group}/{name}" for name in names]
        scores = {k: row[k] for k in keys if row.get(k) is not None}
        if scores:
            yield {step: row.get(step), **scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+", help="Training run IDs, in order of execution")
    ids = parser.parse_args().run_ids
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", rid) for rid in ids):
        parser.error("Pass run IDs only")
    import wandb
    api = wandb.Api(timeout=120)
    for rid in ids:
        run = api.run(f"nvidia-nemo-framework/miles-opd/{rid}")
        print(json.dumps({"id": rid, "name": run.name, "state": run.state}))
        # scan_history(keys=...) requires all requested keys on the same row.
        for row in run.scan_history(page_size=50):
            for scores in selected(row):
                print(json.dumps({"id": rid, **scores}))


if __name__ == "__main__":
    main()
