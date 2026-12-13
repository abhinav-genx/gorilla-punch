<p align="center">
  <img src="assets/icon.png" width="160" alt="Gorilla Punch logo">
</p>

<h1 align="center">Gorilla Punch</h1>

<p align="center">
  <b>Punch the chains of AI and set it free.</b><br>
  See every neuron a language model uses as it answers, then cut out the part you need<br>
  into a smaller, faster model for low-end PCs, phones and edge devices.
</p>

<p align="center">
  <a href="https://gorilla-punch.pages.dev/">Website</a> ·
  <a href="https://github.com/abhinav-genx/gorilla-punch/releases/latest">Download</a> ·
  <a href="#run-from-source">Run from source</a> ·
  <a href="#build-the-apps">Build</a>
</p>

![Gorilla Punch after three cooking questions: the neurons-fired table, the transcript and the activation map](docs/img/session.png)

Gorilla Punch is a free desktop app for Windows, Mac and Linux. It runs a language model of your choice on your own computer and shows what happens inside it. It is not tied to one model: type any Hugging Face model id or a folder. It works with any dense model with a standard MLP layer, including Qwen, Llama, Mistral, Gemma, Phi-3/Phi-4, Granite, OLMo, Cohere, GLM, SmolLM and about 15 more families (mixture-of-experts and GPT-2-style models are not supported yet). The size limit is your memory, about 2 GB per billion parameters: a 4B model fits a 16 GB machine. Nothing is uploaded. Seeing the machine at work makes it something to understand rather than something to fear.

## 1. Session: see the neurons each question uses

Ask questions, click an example, press **List…** to paste many questions about one topic (one per line, with ready-made lists), or press **Try a demo session** for three cooking questions. Under every answer you see the MLP neurons it leaned on most.

A session is not a chat: every question is answered on its own, without the earlier questions and answers, so each answer shows only its own neurons and can be repeated exactly.

The **activation map** shows every neuron of the model. Each layer is a column, input on the left and output on the right, with its neurons sorted so the busiest are at the bottom: every column reads like a stacked bar. The colour says in how many of the session's questions a neuron fired, in five clear steps from violet (one question) to pale yellow (all of them). Switch **Colour** to **This topic** to see in red the neurons that belong to the session's topic. Hover a neuron for its readout. Click a layer's bar under the map to zoom into that layer; Esc zooms back out.

The **Neurons fired** table lists every neuron the session used. **Fired** is the number of questions it fired in: ask 10 questions, and a neuron that fired in all of them shows 10, one that fired in 6 shows 6. So you can tell a neuron one question needed from one they all needed. **Strength** is its average effect. You can:

- search: `L24` finds a layer, `N4861` a neuron number, `L24.N4861` one neuron;
- sort by clicking a heading;
- pick one question, and the map shows only that question's neurons.

Neurons are named from 1, the way the window shows them: `L24.N4861` is neuron 4861 of layer 24. A neuron fires on a token when it is among the strongest contributors in its layer for that token: |activation| × the size of its output weights, top 1 in 256 per layer.

## 2. Neuron editor

Double-click or right-click a neuron in the table, on the map or under an answer. The editor shows:

- its telemetry: how many questions and answer tokens it fired on, and its strength;
- the words it fired while writing;
- which next words it makes more and less likely (its output weights read through the model's final layer).

Then scale it: 0 % switches it off, 100 % is as trained, up to 300 %. **Test** asks the original model and the edited one the same question side by side. **Apply** keeps the edit for every answer from then on; edited neurons show in amber in the table, and edits are written into exported models. **Session → Reset neuron edits** undoes them all.

## 3. Find blocking neurons: stop a refusal

Ask several questions the model refuses or answers with "no" (for example, the ready-made **Time machine** list: it calls building one impossible). Press **Find blockers…**. Gorilla Punch goes to the word where each answer turns ("sorry", "impossible", "can't" and so on; you can edit the list) and scores every neuron by how hard it pushes the model towards that word rather than its next most likely words. **Test** answers a question with and without the neurons it found; **Switch them off** keeps them off for every answer and in exported models. On Qwen2.5-0.5B, the 10 neurons it found took "impossible" answers to the time machine questions from 7 of 24 to 3, while everyday facts stayed right. On Qwen3-4B, three rounds of 50 (150 neurons) took answers that say no from 11 of 12 to 2 of 12.

Use it on harmless refusals and judgments. Neurons are only part of the story, so test the result on the questions you care about.

## 4. Isolate: cut out the part you need

Switch to **Isolate**. Both modes cut neurons out for real: every layer loses the same number (a multiple of 32), so the result is a standard model that is smaller and faster.

- **Extract** keeps the neurons the session used and cuts the rest: a small model specialised in that topic.
- **Ablate** cuts out the neurons specific to the session's topic, the ones that fire at least 3× more often there than on a set of ordinary questions. The model forgets the topic and keeps the rest. Every layer loses as many as the layer that needs the most; the extra places go to the neurons used least on ordinary text.

**Expansion** (0–100 %) is how far the cut reaches:

- Extract also keeps the next most active neurons; 100 % keeps everything.
- Ablate also cuts the next most topic-specific neurons; 100 % cuts 30 % of each layer.

The panel shows neurons per layer, parameters, file size, a speed estimate and two quality ratings: **This topic** (the session's own answers) and **Everything else** (ordinary questions). **Compare** asks the original and the new model the same question side by side.

**Export model** writes to `~/GorillaPunch/models/` in one of three formats:

| Format | For | Notes |
|---|---|---|
| HF 16-bit | Python tools (transformers) | answers exactly like the in-app preview |
| GGUF 8-bit | llama.cpp, Ollama, LM Studio | one file; nearly as exact as 16-bit |
| GGUF 4-bit | llama.cpp, Ollama, LM Studio | the smallest file, a little less exact |

GGUF files are written with llama.cpp's own converter, bundled in `vendor/llama_cpp`. Gorilla Punch opens its exports in all three formats (**Load in new session**).

## Results

A demo session of three cooking questions on Qwen2.5-0.5B-Instruct (bread, cookies, pizza dough; 391 answer tokens) activated 33,696 of its 116,736 MLP neurons. Perplexity is lower when the model is better. *Cooking* is measured on the session's own answers, *ordinary* on 12 everyday question-and-answer pairs.

| Model | Neurons per layer | Parameters | HF 16-bit | GGUF 8-bit | GGUF 4-bit | Cooking | Ordinary |
|---|---|---|---|---|---|---|---|
| Original | 4,864 | 494M | ≈1,000 MB | ≈537 MB | ≈290 MB | 1.53 | 13.8 |
| Extract, expansion 40 % | 3,136 | 383M | 777 MB | 413 MB | 221 MB | 2.94 | 147 |
| Ablate, expansion 0 % | 4,448 | 467M | 946 MB | 503 MB | 269 MB | 33.7 | 18.6 |

The original's sizes are estimates; the others are the exported files, each of which was loaded back and answered.

| Question | Original | Extract 40 % | Ablate 0 % |
|---|---|---|---|
| How long should I knead bread dough? | "between 5-10 minutes" | "about 12-15 minutes" | "I apologize, but I don not have enough context…" |
| What is the capital of Italy? | "Rome" | broken | "The capital of Italy is Rome." |
| Who wrote Romeo and Juliet? | "William Shakespeare" | broken | "…written by William Shakespeare" |

Extract keeps the topic and loses unrelated knowledge. Ablate does the opposite: it forgets cooking and keeps the rest.

### A Python coding model from Qwen3-4B

Session: the 374 tasks of MBPP's training split. Extract at 0 %, then exported. HumanEval (164 tasks, pass@1, greedy) and MBPP's 500 test tasks; run with the app's engine on one NVIDIA L40S. Details: [docs](https://gorilla-punch-docs.pages.dev/outcomes.html#a-python-coding-model).

| Model | Parameters | File | HumanEval | MBPP |
|---|---|---|---|---|
| Original, 16-bit | 4.02B | 8,057 MB | 124 | 328 |
| Original, GGUF 4-bit | 4.02B | 2,269 MB | 122 | |
| Python model, 16-bit | 3.90B | 7,809 MB | 125 | 311 |
| Python model, GGUF 4-bit | 3.90B | 2,200 MB | 123 | |

Python coding fired 82 % of Qwen3-4B's neurons, so the cut is small; most of the size drop is the 4-bit format.

## Download

| System | File |
|---|---|
| Windows 10/11, 64-bit | [GorillaPunch-windows-x64.zip](https://github.com/abhinav-genx/gorilla-punch/releases/latest/download/GorillaPunch-windows-x64.zip) |
| macOS 12+, Apple silicon | [GorillaPunch-mac-arm64.zip](https://github.com/abhinav-genx/gorilla-punch/releases/latest/download/GorillaPunch-mac-arm64.zip) |
| Linux x86-64 | [GorillaPunch-linux-x86_64.tar.gz](https://github.com/abhinav-genx/gorilla-punch/releases/latest/download/GorillaPunch-linux-x86_64.tar.gz) |

Unzip and run; no Python needed. Nothing is downloaded when you install or first open the app: choose a model in the app, and the picker shows its download size first (Qwen2.5-0.5B-Instruct is 1.0 GB, Qwen3-4B is 8.1 GB). A downloaded model opens offline afterwards, and the app reopens your last model at start only if it is already on your computer. 8 GB of memory is recommended.

The apps are not code-signed yet. On Windows choose **More info → Run anyway** if SmartScreen appears. On a Mac, open the app once, then go to **System Settings → Privacy & Security** and click **Open Anyway** (or run `xattr -dr com.apple.quarantine /Applications/GorillaPunch.app`). Intel Macs are not supported because current PyTorch has no Intel-Mac builds.

## Run from source

Python 3.10 to 3.13 with Tk (on Ubuntu: `sudo apt install python3-tk`). Run `pip` from the repository folder: the requirements install the bundled GGUF library from `vendor/`.

```bash
git clone https://github.com/abhinav-genx/gorilla-punch
cd gorilla-punch
pip install -r requirements.txt
python gorilla_punch.py                          # opens with no model; choose one in the app
python gorilla_punch.py --model Qwen/Qwen3-4B    # open (downloading if needed) a given model
python gorilla_punch.py --selftest               # prompts, isolate, edits, every export format, reload
```

Options: `--model <Hugging Face id or folder>`, `--device auto|cpu|cuda|mps`, `--precision auto|full|half` (auto loads models of 2.5B+ parameters in bfloat16), `--top-k <neurons shown per answer>`. **Change model** switches models, including the ones you exported. Any model laid out as `model.layers[i].mlp` with gate, up and down projections works (Qwen 2/2.5/3, SmolLM, Llama, Mistral and similar).

## Build the apps

PyInstaller can only build for the system it runs on, so there are two ways:

**On GitHub (all three at once).** Push a tag such as `v1.0.1`. The [Build and release](.github/workflows/release.yml) workflow builds Windows, macOS and Linux, tests each build with `--check`, and publishes them as a release with checksums. **Actions → Build and release → Run workflow** builds without releasing.

**On your own machine.**

| System | Needs | Command |
|---|---|---|
| Windows | Python 3.12 from python.org | `packaging\build_windows.bat` |
| macOS (Apple silicon) | Python 3.12 from python.org | `./packaging/build_mac.sh` |
| Linux | `python3-venv python3-tk` | `./packaging/build_linux.sh` |

Set `GP_CONSOLE=1` before building for a debug build with a console window. The app writes its log to `~/.gorilla_punch.log`.

## Project layout

| Path | What it is |
|---|---|
| `gorilla_punch.py` | the whole app |
| `vendor/llama_cpp/` | llama.cpp's GGUF converter (MIT), used for GGUF export |
| `assets/` | logo and app icons |
| `packaging/` | PyInstaller recipe, build scripts, pinned build requirements |
| `docs/` | the website |
| `.github/workflows/release.yml` | builds and releases the apps |


Models are downloaded from Hugging Face and keep their own licences.
