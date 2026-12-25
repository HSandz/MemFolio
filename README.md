# MemFolio

MemFolio preserves what an agent learned and the dialogue that supports it. When a speaker corrects an earlier statement, the memory retains both versions and their source turns. At question time the reader can inspect the correction in context.

![MemFolio stores claims linked to episodes, retrieves records and turns, and fits the supporting dialogue to the reader’s evidence budget.](docs/assets/pipeline.png)

1. **Build.** Archive each episode and extract claims grounded in its turns. Track the subject, modality, polarity, time and version history of each claim.
2. **Retrieve.** Search claims, episode summaries and original turns. Fuse dense and lexical rankings and select complementary evidence.
3. **Reconstruct.** Recover dialogue around selected source turns, fit the combined evidence to 8,192 tokens and measure which complete turns reach the reader.

[Method](docs/memfolio_method.md) · [Data](docs/DATA.md) · [Run guide](docs/RUN_GUIDE.md)

## Quick start

Use Python 3.10 or later. The following checks require network access for installation and data downloads. They make no model or embedding calls and require no API keys. Review the [dataset terms](#license-and-acknowledgments) before downloading.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/verify_data.py
python main.py -m memfolio_gpt-5.1 -d medmemorybench --dry-run
python main.py -m memfolio_gpt4o_mini -d locomo --dry-run
```

Expect 41 verified files, 1,939 medical questions and 1,986 LoCoMo questions. LoCoMo scores 1,540 primary questions and reports 446 adversarial questions separately. Dry runs check loader eligibility, model roles and budgets. They leave endpoint access and scores untested.

## Benchmark profiles

| Benchmark | Profile for `-m` | Memory and answer | Judge |
|---|---|---|---|
| MedMemoryBench | `memfolio_gpt-5.1` | GPT-5.1 | Claude Sonnet 4 |
| MedMemoryBench | `memfolio_qwen_medical` | Qwen3.5-9B | Claude Sonnet 4 |
| LoCoMo | `memfolio_gpt4o_mini` | GPT-4o mini | GPT-4o mini |
| LoCoMo | `memfolio_qwen_locomo` | Qwen3.5-9B | GPT-4o mini |

The GPT profiles use routed model names on a compatible gateway. The Qwen profiles use a local server and an OpenRouter judge. Follow the [run guide](docs/RUN_GUIDE.md) for credentials, direct OpenAI access, staged execution, ablations and offline tests. Live evaluations can incur charges and transmit benchmark text to the selected providers.

The [profiles](configs/method_config/) declare model roles and overrides. The [shared preset](configs/defaults/memfolio-v1.yaml) defines memory and retrieval settings. The implementation lives in [methods/memfolio](methods/memfolio/) and [methods/memfolio_agent.py](methods/memfolio_agent.py). The [benchmark evaluators](benchmarks/) keep gold annotations separate from memory construction and retrieval.

## Citation

To be added upon publication.

## License and acknowledgments

MemFolio uses the [Apache License 2.0](LICENSE). See also the [legal notice](LEGAL.md). Please cite the benchmarks you use.

- [MedMemoryBench](https://github.com/AQ-MedAI/MedMemoryBench) provides the medical benchmark and shared evaluation utilities. The [English dataset](https://huggingface.co/datasets/Cyan27/MedMemoryBench/blob/8fff0b937c025eee3d123e96cccd883826542745/README.md) is for research use under CC BY-NC-SA 4.0.
- [LoCoMo](https://github.com/snap-research/locomo) by Maharana et al. provides the conversational benchmark under [CC BY-NC 4.0](data/locomo/LICENSE.txt).
