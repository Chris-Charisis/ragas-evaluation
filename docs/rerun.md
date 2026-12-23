# Repeat the study on another machine

How to run the finished study, `full_data-v1.0`, once more on a new Linux machine: the same 300 documents and the same settings, under a name of its own. To use chunkeval on your own PDFs, follow [getting-started.md](getting-started.md) instead.

Commands marked **[source]** run on the machine that has the documents, the others on the new one. The repo is expected in `~/ragas-evaluation`.

**Time and cost.** About 7 hours of local work, then about 14 hours and $9 for the judge ([measured](findings/evaluation.md#ragas-cost-on-the-full-corpus)). Only `eval` costs money.

## 1. Set up the machine

Push everything on the source machine first: `data/` and `runs/` are not in git, but all the rest comes from there. Then follow [What you need](getting-started.md#1-what-you-need) and [Install](getting-started.md#2-install) in the getting-started guide. The copy below also needs `rsync`:

```bash
sudo apt install -y rsync
```

**Compare the models.** `ollama list` shows their IDs. A different ID means that the model was updated since the study. The run still works and records what it used, but its numbers aren't strictly comparable.

| Model | ID in the study |
|---|---|
| `gemma4:12b-it-q8_0` | `41c402fdddc2` |
| `gemma4-allgpu:12b-it-q8_0` | `b3d5f4123b2d` (built from the one above) |
| `qwen3.5:9b-q8_0` | `a8ee95bc3592` |
| `gpt-oss:20b` | `17052f91a42e` |

**Add the OpenAI key,** which only `eval` needs. This keeps it out of the shell history:

```bash
read -rsp "OpenAI API key: " KEY && sed -i "s|^OPENAI_API_KEY=.*|OPENAI_API_KEY=$KEY|" .env && unset KEY; echo
```

**Run all the tests,** the ones that need Ollama, the GPU, Weaviate and the key included. None of them costs money:

```bash
uv run pytest -rs
```

`-rs` says why a test was skipped. A few need the study's own files. Any other one means that a service is missing: fix that first ([problems](setup.md#problems)).

## 2. Copy the documents

The PDFs and `rename_map.csv`, 666 MB. **[source]**, with your user and host:

```bash
rsync -a --mkpath --info=progress2 ~/ragas-evaluation/data/corpora/ USER@NEW_HOST:~/ragas-evaluation/data/corpora/
```

Then check every file against its checksum in the map (`tr` removes the map's Windows line ends):

```bash
cd ~/ragas-evaluation
tail -n +2 data/corpora/rename_map.csv | tr -d '\r' \
  | awk -F, '{print $4"  data/corpora/"$1"/"$3}' | md5sum -c --quiet && echo "all PDFs match the map"
ls data/corpora/papers | wc -l; ls data/corpora/reports | wc -l      # 150 and 150
```

## 3. Give the run a config of its own

Don't edit `configs/default.yaml`: it describes the finished study, and the tests and the UI protect the study by it. This config takes over all of its settings and changes only the name and the data folder:

```bash
cat > configs/full_data-v2.0.yaml <<'EOF'
extends: default.yaml
run_id: "full_data-v2.0"
paths:
  data_dir: "data/full_data-v2.0"
EOF
```

## 4. Run the stages

In the UI, choose `full_data-v2.0` and run the stages from the top ([how](getting-started.md#5-run-the-stages)). Or on the command line, one after the other, best inside `tmux`:

```bash
C="--config configs/full_data-v2.0.yaml"
uv run chunkeval parse $C        # then audit, chunk, embed, index, gen-qa, filter-qa, retrieve, answer, report
uv run chunkeval status $C       # what is done, stale or missing; also while a stage runs
```

A stage that was stopped continues when you run it again. What the study gave, to compare with:

| Stage | Time | In the study |
|---|---|---|
| `parse` | 32 min | 300 documents, none failed; report_102 only in part |
| `audit` | 7 s | [what was found and decided](findings/corpus.md#the-full-corpus-audit-2026-10-20) |
| `chunk` | 1 min | 9 warnings "window … > max_tokens" |
| `embed` | 15 min | |
| `index` | 40 s | 12 collections with 84,447 chunks |
| `gen-qa` | 2 h | 3,710 questions, at 62–68 tokens/s with the model 100% on the GPU |
| `filter-qa` | 1 h 25 min | 1,756 kept: 852 for papers, 904 for reports |
| `retrieve` | 1 min | evidence in the top 5 chunks for 81–90% of the questions |
| `answer` | 2 h 36 min | from the gold passage, no answer to 0.6% (papers) and 3.1% (reports) |
| `eval` (paid) | 14 h | 54,652 calls, $8.77 |
| `report` | 20 s | [the results](findings/results.md) |

The times are from an RTX 5070 Ti. `report` works before `eval` too, with the retrieval part only.

## 5. Pay for the judge

First check that OpenAI still offers the judge, `gpt-6-luna` (<https://developers.openai.com/api/docs/deprecations>). Then:

```bash
uv run chunkeval eval $C --dry-run        # the estimate: asks and pays nothing
uv run chunkeval eval $C --pilot 20       # PAID, about $0.40: 20 questions per corpus
uv run chunkeval eval $C                  # PAID: the rest; what the pilot paid for is reused
uv run chunkeval report $C
```

The stage refuses to start when the estimate is above `ragas.max_cost_usd` ($100), and stops when it has spent that much. It never pays for a call twice ([the cost guard](evaluation.md#ragas-evaluation-eval)).

## 6. Bring the results back

With the source machine's user and host:

```bash
cd ~/ragas-evaluation
rsync -a configs/full_data-v2.0.yaml USER@SOURCE_HOST:~/ragas-evaluation/configs/
rsync -a runs/full_data-v2.0 USER@SOURCE_HOST:~/ragas-evaluation/runs/
rsync -a data/full_data-v2.0 USER@SOURCE_HOST:~/ragas-evaluation/data/
```

Both runs are then in the UI's experiment list. The Weaviate collections stay behind; `index` makes them again if you need them.

## 7. The source machine

What the study ran on (2026-10-20 to 2026-10-22):

| Component | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| GPU, driver | RTX 5070 Ti 16 GB, driver 580.178.04 (CUDA 13.0) |
| RAM, CPU | 60 GB, 32 threads |
| Docker, Compose | 29.9.1, v5.6.0 |
| uv, Python | 0.7.19, 3.12.3 |
| Ollama | 0.40.6 (system service) |
| Weaviate | 1.39.8 (pinned in `docker-compose.yml`) |
| torch, docling, ragas | 2.14.1, 2.133.0, 0.2.15 (all Python versions are pinned in `uv.lock`) |
| Embedders | `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B`, each pinned to a Hub commit in `configs/default.yaml` |
| Judge | `gpt-6-luna` (OpenAI, `reasoning_effort: "none"`; no dated snapshot) |
