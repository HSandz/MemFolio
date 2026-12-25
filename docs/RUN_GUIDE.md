# Running MemFolio

Start with the [quick start](../README.md#quick-start) and [input verification](DATA.md). All commands run from the project root.

## Environment

For the tested Python 3.12 Linux CPU dependency set, activate a fresh virtual environment and run the following command with [uv](https://docs.astral.sh/uv/).

```bash
uv pip install --torch-backend cpu -r requirements.txt -c configs/constraints-cpu-py312.txt
```

For other platforms use the general installation in the README. Cache the tokenizer vocabularies before offline tests.

```bash
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"
python -m pytest -q
python main.py --list-methods
python main.py --list-datasets
```

For live runs, copy `.env.example` to `.env` if you have no existing file. Keep credentials out of YAML. The local embedding model is `BAAI/bge-small-en-v1.5`. Its first use can download weights. The supplied profiles inherit `LLM_LOCAL_CACHE_MODE=off`. Opting into `read_write` stores requests and responses in `.cache/llm_response_cache.sqlite` by default. Explicit role-level cache settings in older profiles take precedence. Run directories can contain conversation text regardless of cache mode.

## Model endpoints

- **Gateway GPT profiles.** Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` for a gateway that accepts the routed model names in all three roles. The GPT-5.1 profile also requests `service_tier: flex` and routes Claude Sonnet 4 through the same gateway.
- **Direct OpenAI for LoCoMo.** Set `OPENAI_BASE_URL=https://api.openai.com/v1` and supply an OpenAI key. Generate a local profile with plain model IDs for memory, answering and judging. Use the copied file for subsequent runs.
- **Local Qwen.** Serve `Qwen/Qwen3.5-9B` at `http://127.0.0.1:8000/v1` with an OpenAI-compatible interface. Configure thinking mode and precision on the server. Set `OPENROUTER_API_KEY` for judging. Use the dummy local key shown below to keep any gateway credential off the local server. For an authenticated server, use its own credential instead.

```bash
sed 's|openrouter/openai/gpt-4o-mini|gpt-4o-mini|g' \
  configs/method_config/memfolio_gpt4o_mini.yaml > direct.local.yaml
python main.py -m ./direct.local.yaml -d locomo --dry-run
```

`-m` and `-d` accept a shipped name or a YAML file path. Profiles declaring `preset: memfolio-v1` inherit [shared settings](../configs/defaults/memfolio-v1.yaml). Override individual keys inside their sections. The loader saves expanded configurations for snapshot reuse. GPT profiles use a compact update prompt, one current candidate and a 1,024-token update limit. Qwen profiles use three current candidates and a 12,800-token update limit.

## Live evaluations

Choose a command after configuring the corresponding endpoints. Live runs can send dialogue, prompts and answers to providers and incur charges. Add `--dry-run` to check loader eligibility without calling them.

```bash
python main.py -m memfolio_gpt-5.1 -d medmemorybench
OPENAI_API_KEY=local python main.py -m memfolio_qwen_medical -d medmemorybench
python main.py -m memfolio_gpt4o_mini -d locomo
OPENAI_API_KEY=local python main.py -m memfolio_qwen_locomo -d locomo
```

The CLI prints the run directory under `outputs/`. Use `-o` to choose a different root and repeat it for subsequent stages. Resume an interrupted run with the same command and `--resume`. Keep the profile and dataset unchanged. For supported roles with `batch: true`, `--batch-api --batch-wait` enables provider batch execution where available.

## LoCoMo ablations and evidence counts

Build once. Copy the timestamp directory name printed by the CLI into `RUN_ID`. The query stage looks up that ID under the output root and loads the memory run's frozen configurations. It creates separate results under `query_runs/`.

```bash
python main.py -m memfolio_gpt4o_mini -d locomo --stage memory
RUN_ID=YYYYMMDD_HHMMSS
python main.py --stage query --memory-run "$RUN_ID" --ablation no-claims --dry-run
python main.py --stage query --memory-run "$RUN_ID"
python main.py --stage query --memory-run "$RUN_ID" --ablation no-claims
python main.py --stage query --memory-run "$RUN_ID" --evidence-count 18
```

Choose one option per query run.

- `--ablation` accepts `no-claims`, `no-episodes`, `no-structured`, `no-turns`, `no-expansion`, `no-reconstruction` or `topk`. See the [retrieval overrides](../src/query_variants.py) for each setting.
- `--evidence-count` accepts even values from 2 through 24. This puts claims, episodes and turns in a shared pool. The default selects up to 12 structured records and five additional turns.

Omit `-m` and `-d` to retain the original settings. A query dry run checks configuration and the loader. Only live execution exercises the snapshot contents.

For diagnostics, add `--retrieval` to a query command to skip answering and scoring. Use `--reindex-embedding` separately to rebuild derived dense indexes. To inspect delivered evidence offline, point the support script at a completed query run.

```bash
python scripts/analyze_memfolio_support.py "$QUERY_RUN_DIR" --dataset data/locomo/data/locomo10.json
```

Medical evaluations also support staged execution with `--stage memory` and `--stage query --memory-run "$RUN_ID"`. Each query uses the memory snapshot for its assigned checkpoint. See the [method reference](memfolio_method.md) for parallel builds, checkpoints and compatibility.
