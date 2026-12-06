"""Before and after normalization for real dev references, for a person to spot-check.

    uv run python scripts/show_normalization.py --n 20 [--slices 'ja/*'] [--per-rule 10]

Writes data/review/normalization/index.html (gitignored: it holds dataset text) and prints
a table of counts. Dev references only: normalization may not be tuned on test. The one
thing read from test is how many references normalize to nothing. Each language is shown
under its rules in configs/metrics.yaml (the defaults for a language with none frozen), so
the page shows what scoring does.
"""

import argparse
from fnmatch import fnmatch
from pathlib import Path

from asr_eval import settings
from asr_eval.config import load_metrics_config, load_slices_config
from asr_eval.data.build import full_manifest_path
from asr_eval.data.manifest import EVAL_SPLITS, read_jsonl, write_text_atomic
from asr_eval.normalize import NormOptions
from asr_eval.normalize.review import render_html, review_slice, summary_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20, help="sampled references per slice")
    parser.add_argument("--per-rule", type=int, default=10, help="references shown per rule")
    parser.add_argument("--slices", default="*", help="a glob over slice names, e.g. 'ja/*'")
    parser.add_argument("--data-dir", type=Path, default=settings.DATA_DIR)
    args = parser.parse_args()

    config = load_slices_config()
    metrics = load_metrics_config()
    reviews = []
    skipped = []
    for spec in config.slices:
        if not fnmatch(spec.name, args.slices):
            continue
        texts = {}
        for split in EVAL_SPLITS:
            path = full_manifest_path(args.data_dir, spec.name, split)
            if path.exists():
                texts[split] = [utt.ref_text for utt in read_jsonl(path)]
        if "dev" not in texts:
            skipped.append(spec.name)
            continue
        reviews.append(
            review_slice(
                spec.name,
                spec.language,
                spec.metric,
                texts,
                n=args.n,
                per_rule=args.per_rule,
                seed=config.seed,
                rule=NormOptions(
                    parentheses=metrics.parentheses.get(spec.language, "drop"),
                    numbers=metrics.numbers.get(spec.language),
                ),
            )
        )
    out = args.data_dir / "review" / "normalization" / "index.html"
    write_text_atomic(out, render_html(reviews, n=args.n))
    print(summary_table(reviews))
    if skipped:
        print(f"\nNo dev manifest, so not shown: {', '.join(skipped)}")
    print(f"\nOpen {out}")


if __name__ == "__main__":
    main()
