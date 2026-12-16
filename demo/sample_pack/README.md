# Demo sample pack

12 tables from the held-out test companies, built by `demo/make_cache.py` from the evaluation runs:
8 where the base model is wrong and FinParse is fully right, 2 where both are right, and 2 where
FinParse still fails (wrong units: the crop does not show "in millions"). Each line of
`examples.jsonl` holds the table's SEC labels (`record`) and both models' saved answers (`outputs`).

    python demo/app.py --cache demo/sample_pack
