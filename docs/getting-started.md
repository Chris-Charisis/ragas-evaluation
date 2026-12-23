# Getting started

This guide takes you from a new computer to a first report on your own PDFs: which way of cutting them into chunks finds the right passages most often. You work in the browser, and everything up to the report runs on your computer and costs nothing.

> **Not tested end to end yet.** The install steps and the pipeline were used for the study in this repo. The path for your own PDFs was checked up to saving the experiment, not yet with real models.

1. [What you need](#1-what-you-need)
2. [Install](#2-install)
3. [Start the UI](#3-start-the-ui)
4. [Make an experiment](#4-make-an-experiment)
5. [Run the stages](#5-run-the-stages)
6. [Read the results](#6-read-the-results)
7. [What to do next](#7-what-to-do-next)
8. [Common problems](#8-common-problems)

## 1. What you need

- **An NVIDIA GPU with 16 GB of memory,** driver 580 or newer, and nothing else using more than about 1.5 GB of it.
- **Linux.** The commands are for Ubuntu 24.04.
- **About 60 GB of free disk** and 32 GB of RAM.
- **PDFs in English.** Start with 5 to 10 to see it work. Use at least 20 for results worth reading ([why](#6-read-the-results)).
- **An OpenAI API key only for the last, optional step,** which has the answers judged.

## 2. Install

### The system

Packages, including the English word lists that one stage needs:

```bash
sudo apt update
sudo apt install -y git curl openssl wamerican wbritish
```

The NVIDIA driver. Check its version:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

Only if it is missing or older than 580, install it. This restarts the computer:

```bash
sudo apt install -y nvidia-driver-580 && sudo reboot
```

Docker, which runs the vector database (Weaviate):

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
```

Log out and back in so that this takes effect, then test it:

```bash
docker run --rm hello-world
```

uv, which installs Python and the packages:

```bash
curl -LsSf https://astral.sh/uv/0.7.19/install.sh | sh
source "$HOME/.local/bin/env"
```

### The project

About 7 GB of packages:

```bash
git clone git@github.com:Chris-Charisis/ragas-evaluation.git ~/ragas-evaluation
cd ~/ragas-evaluation
uv sync
```

The keys are in `.env`, which git ignores. This makes the file with a new random key for Weaviate, then starts Weaviate:

```bash
cp .env.example .env && chmod 600 .env
sed -i "s/^WEAVIATE_API_KEY=.*/WEAVIATE_API_KEY=$(openssl rand -hex 32)/" .env
docker compose up -d
```

### Ollama and the models

Ollama runs the local language models. The stages check its settings and refuse to start with others ([what they do](setup.md#local-llms-ollama)):

```bash
curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.6 sh
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf > /dev/null <<'EOF'
[Service]
Environment="OLLAMA_CONTEXT_LENGTH=8192"
Environment="OLLAMA_NUM_PARALLEL=2"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

The models, about 35 GB:

```bash
ollama pull gemma4:12b-it-q8_0      # writes the questions
ollama create gemma4-allgpu:12b-it-q8_0 -f ~/ragas-evaluation/ollama/gemma4-allgpu.Modelfile
ollama pull gpt-oss:20b             # checks the questions
ollama pull qwen3.5:9b-q8_0         # answers them (step 7)
```

### Check it

```bash
cd ~/ragas-evaluation
uv run python -c "import torch; print(torch.cuda.is_available())"                       # True
curl -s http://localhost:8080/v1/.well-known/ready -o /dev/null -w "%{http_code}\n"     # 200
ollama list                                                                             # the four models
```

## 3. Start the UI

```bash
cd ~/ragas-evaluation
uv run --group ui chunkeval ui
```

It opens in your browser, at `http://127.0.0.1:8501`. The **System** panel in the sidebar should show a green tick for Weaviate, Ollama and the GPU. Keys may say that `OPENAI_API_KEY` is missing: only step 7 needs it.

The page opens on `full_data-v1.0`, the finished study of this repo. It is read-only, so it has no Run buttons. Go to **Setup** to make your own experiment.

## 4. Make an experiment

On the **Setup** screen:

1. **Documents:** untick `papers` and `reports`. They are the study's collections, and their PDFs aren't in the repo.
2. **Add a collection of documents:** give it a name, such as `manuals`, and the folder with your PDFs. Only PDFs directly in that folder are taken. Leave "Part of each document to keep" on "Everything".
3. **Subject:** say in the three fields what your documents are, who asks the questions and what makes a question specific. If they are agricultural research, leave the fields as they are. For household appliance manuals:

   | Field | Example |
   |---|---|
   | What the collection is | user manuals of household appliances |
   | Who asks the questions | an owner of the appliance |
   | What makes a question specific | a product, a model number, a part, a setting |

4. **Leave the other settings** as they are the first time.
5. **Name of the new experiment:** for example `manuals-v1`. Then click **Save as a new experiment**.

This writes `configs/manuals-v1.yaml` and the prompts for your subject. Your experiment gets a data folder of its own, `data/manuals-v1`, so it can't touch the study.

## 5. Run the stages

Go to **Run**. Your experiment is selected, with a row per stage. Click **Run** on each one, from the top, and wait until its last run is "done" before the next. Only one stage runs at a time. You can close the browser meanwhile, and a stage you stop continues where it was when you run it again.

| Stage | What it does | What to look at |
|---|---|---|
| `parse` | reads the text of each PDF, about 6 seconds each | The row names the PDFs that failed and then stays "partial". Go on without them, or replace them and run it again. The first run also downloads models. |
| `audit` | looks for documents that would spoil the results | Open "Show log". Replace or remove a PDF that is garbled, not in English or a duplicate, then run `parse` and `audit` again ([each warning](rerun.md#82-audit-until-the-corpus-is-final)). |
| `chunk` | cuts the documents in 6 ways: 3 methods, each with and without overlap | |
| `embed` | turns the chunks into vectors, with two models | The first run downloads both, about 5.5 GB. |
| `index` | loads them into Weaviate | |
| `gen-qa` | writes up to 15 questions per document, with the evidence for each answer | A few minutes for 10 documents. |
| `filter-qa` | removes weak questions | The row says how many were kept. In the study it was about half, or 6 per document. |
| `retrieve` | searches with every question in each of the 6 sets of chunks | |
| `report` | compares the 6 sets | |

Skip `answer` and `eval` for now: the report works without them.

**Settle your documents before `chunk`.** Adding or removing one later means running everything after `audit` again.

To see what the questions look like, open **Questions**: every question that was kept or removed, with its passage, its evidence marked and the reason. If you plan to [label a sample](#7-what-to-do-next), do that first, because this view shows what the filter decided.

## 6. Read the results

Open **Results**. **Differences** compares each way of chunking with the simplest one, fixed-size chunks without overlap. Start with "span recall": how much of the evidence was in the chunks that were found.

- **"higher" or "lower"** means that the difference is larger than chance would explain.
- **"no difference shown"** means that your questions can't tell the two apart. It doesn't mean that they are equal.

**With few documents, expect mostly "no difference shown".** The best methods in the study were only 3 to 7 points better than the simplest, and that took hundreds of questions. The report warns below 100 questions or 20 documents in a collection. More documents help most.

"Show the full report" has everything else, with an explanation of how to read it. The files are in `runs/<experiment>/reports/latest/`.

## 7. What to do next

**Check the questions by hand.** On **Questions**, choose "Label the sample" and mark each question of the sample (up to 50) good or bad. The filter was only tried on agricultural documents, so this tells you whether to trust it on yours ([what counts as good](qa.md#q-a-filtering-filter-qa)).

**Have the answers judged.** This shows whether better chunks also give better answers. **It is the only step that costs money.**

1. Run `answer`. It is free: a local model answers each question from the chunks that were found.
2. Put your OpenAI key in `.env`, as `OPENAI_API_KEY`.
3. On the `eval` row, click **Estimate cost**, which pays nothing. The study paid about $0.009 per question.
4. The button then shows the amount, such as "Pay about $0.45 and run". Clicking it starts the paid run.
5. Run `report` again.

**Try other settings.** On **Setup**, with your experiment selected, change a setting and save it under a new name. What is still valid is reused, so only the rest runs again.

**Learn more:** [the UI](ui.md), [configs written by hand](development.md#configs-for-other-experiments), and the [other docs](../README.md#documentation).

## 8. Common problems

| What you see | What to do |
|---|---|
| No Run buttons, "This is the finished study" | Choose your experiment at the top of the page, or make one on Setup. |
| "locked" on a stage | The experiment uses the study's data folder. Make one with a data folder of its own on Setup. |
| "The start buttons are off" | Another stage is running or still stopping. Wait for it to end. |
| A stage was refused | A setting changed since its results were made. The row lists what changed: accept it, or start a new experiment. |
| Weaviate is red | Click "Start Weaviate" in the sidebar, or run `docker compose up -d`. |
| Weaviate rejects the key | The key in `.env` changed after Weaviate started: `docker compose up -d --force-recreate`. |
| "Ollama models not pulled" | Pull the model it names, or build `gemma4-allgpu` ([commands](#ollama-and-the-models)). |
| A stage stops because Ollama holds a model | `ollama stop <model>`, then run the stage again. |
| A model is very slow | Another program uses the GPU, so part of the model runs on the CPU. Check `nvidia-smi` and `ollama ps`. |

[More problems and their fixes](rerun.md#10-troubleshooting).
