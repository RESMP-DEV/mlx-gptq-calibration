<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/mlx-gptq-calibration

## What matters

- A change under `campaigns/*.json` keeps pinned checkpoint revisions and calibration hashes there, never hard-coded in an ad hoc script.
- A change under `mlx_gptq_calibration/` keeps CLI orchestration in `cli.py`, campaign validation in `campaign.py`, and hybrid or logit-trace logic in `hybrid.py` and `logit_trace.py`.
- A change to packaging keeps `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, and the chat template byte-for-byte from the verified source checkpoint via `--tokenizer-source`.
- A change that reuses calibration token IDs across tokenizers breaks the campaign; token IDs are never reused across tokenizers.

## Blocking

- A change that hard-codes a checkpoint revision or calibration hash in an ad hoc script instead of `campaigns/*.json`.
- A change that writes a tokenizer file from anything but `--tokenizer-source` on the verified source checkpoint.
- A change that reuses calibration token IDs across tokenizers.

## Accepted

- Accepted: the vision tower and the MTP drafter are not calibration targets; the text-only `Qwen3_5ForCausalLM` graph is flattened before packing (`README.md`).
- Accepted: the first packaging artifact with the rewritten tokenizer is superseded and must not be used (`README.md`).

## Severity calibration

- **critical:** A packaged artifact whose tokenizer no longer matches the source byte for byte.
- **high:** The campaign-pin, module-boundary, or tokenizer-restore contract is broken.
- **medium:** A missing unittest, ruff, or `verify` run for the changed surface.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `uv run python -m unittest discover -s tests` passes, with its exit code in the PR body.
- `uvx ruff check .` passes.
- `uv run mlx-gptq-calibration verify` validates the default campaign and its live Hugging Face pins.

<!-- Tool settings live in .openrabbit.yaml under reviews.tools, never in this file. -->
