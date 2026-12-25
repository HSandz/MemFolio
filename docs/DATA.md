# Benchmark inputs

Read the [licenses and attribution](../README.md#license-and-acknowledgments) before downloading. Run commands from the project root after installing [requirements](../requirements.txt). Both Git checkouts and source archives use the same preparation steps.

```bash
python scripts/prepare_data.py
python scripts/verify_data.py
```

To prepare a single benchmark, pass `--dataset medmemorybench` or `--dataset locomo` to both commands. Preparation checks each download's SHA-256 and preserves existing destinations. Verification checks the 40 medical files and one LoCoMo file against [the manifest](../configs/data.sha256). If verification fails, move the affected dataset directory to a safe backup location and prepare that dataset again.

| Input | Revision and files | Local output |
|---|---|---|
| MedMemoryBench English | [Cyan27/MedMemoryBench at 8fff0b9](https://huggingface.co/datasets/Cyan27/MedMemoryBench/tree/8fff0b937c025eee3d123e96cccd883826542745/data/en) · `dialogues.parquet` and `queries.parquet` | `data/medmemorybench_en_1939/persona_{1..20}/eval/` |
| LoCoMo | [snap-research/locomo at 3eb6f2c](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json) · `locomo10.json` | `data/locomo/data/locomo10.json` |

For offline preparation put the three named files side by side in a directory, then run `python scripts/prepare_data.py --from-dir /path/to/inputs` and verify normally.

## How to check the cohort

The medical converter preserves message order, including user and assistant messages with the same turn number. It writes `generated_dialogues.json` and `generated_queries.json` for each persona. The pinned distribution contains 31,976 messages and 1,939 questions. Some other JSON distributions include 47 additional rows with empty answer lists. Mixing those files into this directory changes the denominator. The converter uses every query in the pinned release.

LoCoMo uses all ten conversations with image captions. The evaluator pools 1,540 questions across categories 1–4 and reports the 446 adversarial questions separately. Dry runs report missing or unresolved source annotations under `source_annotations`.

Dry runs emit `eligible_ids_sha256` over sorted triples of string IDs (context, unit, query), serialized as compact JSON and encoded as UTF-8. This checks membership independently of model execution.

| Dataset | Expected SHA-256 |
|---|---|
| MedMemoryBench | `6e28f435d8025f8f081e9780540fe2be5e72ed9351b620f69bc9021591995470` |
| LoCoMo | `0d1dcae20eff1571db70866abccdb8b548b947a29a9c0a8c75a6bf481c8df02c` |
