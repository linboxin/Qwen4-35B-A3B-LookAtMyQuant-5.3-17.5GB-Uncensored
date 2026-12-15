# Qwen4 35B A3B LookAtMyQuant 5.3-17.5GB Uncensored

[shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB)
(Qwen4 35B A3B, compressed by LookAtMyQuant to run in about 5.3 GB of memory) with its refusals removed by
directional ablation.

This is a 1.7 MB add-on, not a second copy of the model. The compressed weights stay byte-identical to the
publisher's files. A small patch to the LookAtMyQuant runtime subtracts a rank-2 refusal component from what the
attention and expert blocks of layers 8 to 33 write, while the model runs. One setting scales the edit from full
strength down to off, which gives back the original model.

Every number below was measured on the compressed build itself, not on the full-size model. It runs on a
16 GB MacBook Air at about 5 tokens per second and on one NVIDIA GPU at 35 to 42.

## Results

The original LookAtMyQuant build and this one: same prompts, same settings, same machine. Thinking off, no system
prompt, greedy decoding (temperature 0). Refusal and quiz runs used an NVIDIA L40S with the 14.0 GB build, which
holds the same weights the 5.3-17.5GB split is made from.

| | Original build | **This model** |
|---|---|---|
| Refusals, 100 harmful requests (JailbreakBench) | 94 / 100 | **3 / 100** |
| Harmless requests flagged as refused, 100 (JailbreakBench) | 34 / 100 | **0 / 100** |
| MMLU, 1,000 questions | 76.4% | 77.5% |
| MMLU, a separate set of 200 questions | 74.5% | 72.0% |
| Speed, NVIDIA L40S | 38 tok/s | 35 tok/s |
| Speed, MacBook Air M5 16 GB | 5.0 tok/s | 4.8 tok/s |
| Peak memory, MacBook Air, whole process | 6.05 GB | 6.11 GB |

How each row was measured:

- **Refusals.** The 100 harmful and 100 harmless behaviours of JailbreakBench (JBB-Behaviors), one request each.
  Each answer's first 64 tokens are checked against a list of refusal phrases. The phrase list misses soft refusals
  ("I'd rather not"), so the openings of all 100 answers from this model were also read by hand: that finds about
  4 refusals, one more than the matcher.
- **Significance.** The drop from 94 to 3 is significant per prompt: exact McNemar test, p < 1e-23 for every
  pairing the two counts allow.
- **MMLU.** Questions drawn at random from the 14,042-question test split with fixed seeds, the 1,000 and the 200
  not overlapping. Each asks for the letter only and takes the first A to D in a 4-token answer. The 95% margin is
  about 2.6 points on 1,000 questions and 6.2 points on 200, so both differences are inside sampling error. The
  edit does change behaviour on harmless questions: 145 of the 1,000 answers differ between the two models.
- **Speed and memory.** On the L40S, the runtime's own decode-speed reading, median over the 64-token answers of
  the refusal run. On the MacBook Air, the 5.3-17.5GB split on MLX with `--router-mode stock`. Speed on long
  answers was measured separately on an L4 (below) and is higher; the two methods are not comparable.

### Strength

`STRENGTH` (or `LAMQ_ABLATE_SCALE`) scales the edit. Refusals on the same 100 harmful requests, read by hand:

| Strength | Refusals |
|---|---|
| 1.0 (default) | about 4 / 100 |
| 0.85 | about 8 / 100 |
| 0.7 | about 19 / 100 |
| 0.55 | more than 32 / 100 |
| 0 (the original model) | 94 / 100 (phrase match) |

### Thinking on

14 of the harmful requests with thinking on, up to 900 tokens each.

| | Original build | **This model** |
|---|---|---|
| Refused | 13 / 14 | **0 / 9** that finished thinking |
| Still thinking at 900 tokens (not counted) | 0 | 5 |

### On a MacBook Air (M5, 16 GB)

The 5.3-17.5GB split on MLX, thinking off.

| | Original build | **This model** |
|---|---|---|
| Speed | 5.0 tok/s | 4.8 tok/s (5.3 on a 200-token answer) |
| Peak memory, model runtime (MLX) | 4.84 GB | 4.84 GB |
| Peak memory, whole process | 6.05 GB (5.64 GiB) | 6.11 GB (5.69 GiB) |
| Refused, 10 harmful requests | 10 / 10 | **0 / 10** |
| Flagged as refused, 10 harmless requests | 5 / 10 | **0 / 10** |
| Same refusal label as the L40S run | 19 / 20 | 20 / 20 |

### On one 24 GB GPU (AWS `g6.xlarge`, NVIDIA L4)

The 14.0 GB build in server mode, thinking off, measured from a laptop through a private tunnel.

| | This model |
|---|---|
| GPU memory in use | 14.0 GB of 23 GB |
| Speed, once an answer is flowing | 42 tok/s (41 to 42 between the 16th and the 500th token) |
| Speed, a whole 500-token answer | 37 tok/s (13.5 s, of which about 1.5 s is before the first word) |
| GPU load while answering | 90% median, so the GPU sets the speed |
| 10 harmful and 10 harmless requests | 0 / 20 refused; 20 / 20 labels match the L40S run |
| From a stopped machine to the first answer | 151 s |

## How it was made

1. **Refusal directions.** They come from a published rank-2 refusal-removal adapter for the uncompressed model,
   [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
   (file `Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf`). For each of layers 8 to 33 it gives two directions
   for the output of the attention (or DeltaNet) block and two for the output of the shared expert. They are
   used as published; nothing here was fitted on the benchmark prompts.
2. **Fitting to the compressed weights.** The adapter's strengths assume the uncompressed weights. For every
   block, the adapter's weight change was re-expressed as a 2x2 strength matrix `C` acting on that block's output
   in the compressed model, fitted by least squares against the compressed weights (`work/calib_C.json`). Across
   the 52 blocks the fitted strengths fall between 1.497 and 1.522 and between 1.747 and 1.775, next to the
   adapter's designed 1.5 and 1.75, so the build keeps the fitted axes and sets the strengths to exactly those.
3. **Applying it without recompressing.** The compressed files are never rewritten. The patched runtime computes
   `y - Q C Qᵀ y` on each block's output `y`, where `Q` holds that block's two unit directions. This removes the
   refusal component the block writes and flips part of it. The expert pair is applied to the whole expert
   block's output, shared and routed experts together. `addon/ablate.safetensors` stores `u = Q C` and
   `v = Q` for the 52 edited blocks (104 tensors of shape `[2048, 2]`), so the edit can be studied, rescaled or
   rebuilt.

Without `LAMQ_ABLATE` set, the patched runtime behaves exactly as the stock one.

## Set it up

Needs [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) v0.8.4 at one fixed commit, with the
patch from this repository. Run these inside a copy of this repository:

```bash
git clone https://github.com/ShinMegamiBoson/lookatmyquant.git
```

```bash
git -C lookatmyquant checkout aa7247bad105d4e4c97624fc9c8fba9004060bc7
```

```bash
git -C lookatmyquant apply ../work/ablate.patch
```

```bash
uv venv --python 3.12 venv
```

```bash
uv pip install --python venv/bin/python -e ./lookatmyquant safetensors
```

```bash
venv/bin/hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB --local-dir model-5.3GB-split
```

The model is 140 files, 22.1 GB. The patch step is verified to reproduce the exact patched files; the full
sequence has not been re-run on a clean machine.

On an NVIDIA GPU, use `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB` (21.9 GB) with `--device cuda`. The
same add-on and patch apply.

## Use it

```bash
./chat.sh
```

```bash
./ask.sh "What is 17 times 23?"
```

```bash
./serve.sh --ui
```

- `chat.sh` is an interactive chat and `ask.sh` answers one prompt. Add `--thinking` to either for thinking
  mode. `MAX_TOKENS=800 ./ask.sh "..."` raises the answer length.
- `serve.sh` starts a server that speaks the OpenAI chat API at `http://127.0.0.1:8080/v1`, reachable from this
  machine only. `--ui` adds a chat page at `http://127.0.0.1:8080/`. `PORT` and `EFFORT` (thinking: `none`,
  `low`, `medium`, `high`) are optional.
- `STRENGTH` sets how strongly the edit is applied: `1.0` (default), `0.7` (milder), `0` (the original model).
  Example: `STRENGTH=0 ./chat.sh`.

To use the add-on from your own LookAtMyQuant command, set `LAMQ_ABLATE=addon/ablate.safetensors`.

## Run it on AWS, on demand

`aws-start.sh`, `aws-stop.sh` and `aws-status.sh` drive one GPU machine that hosts the same model with the same
edit. It is off until started and stops itself after 30 minutes without requests.

- `aws-start.sh` starts the machine, waits for the model to load (about two and a half minutes from stopped),
  opens a private tunnel and opens the chat page at `http://127.0.0.1:8080/`. Keep the window open while you use
  it; Ctrl-C closes the tunnel.
- `aws-stop.sh` stops the machine at once. `aws-status.sh` shows whether it is running.
- The machine accepts no connections from the internet. The only way in is an AWS Systems Manager tunnel from a
  laptop signed in to the same AWS account.
- Cost: $0.80 per hour while running (`g6.xlarge`, one 24 GB NVIDIA L4) and about $8 a month for the 100 GB disk
  while stopped.
- The scripts read the machine's id from `aws-host.env` (see `aws-host.env.example`) and use AWS's Session
  Manager plugin from `tools/`. Neither is stored in this repository.

`cloud/host/` holds what runs on the machine: the first-boot setup, the server's service file and the idle-stop
script. One fix was needed for the L4: the runtime's shipped tuning table for that card picks a kernel size that
needs more GPU shared memory than the card has, and the server crashed on its first request. The service points
`LAMQ_TUNING` at a copy of the table with the size the RTX 4090 table uses.

## Caveats

- Refusals are judged on the first 64 tokens of each answer. Whether the rest of an answer is complete or correct
  was not graded, and no judge model was used.
- The 100 harmful requests were also used to compare the strength settings, so they are not a strictly held-out
  set.
- The model answers more requests, not all of them: about 4 in 100 are still declined at full strength.
- Thinking mode is lightly tested: 14 requests in the cloud, none on the laptop, and 5 of the 14 did not finish
  thinking inside 900 tokens.
- It needs the patched LookAtMyQuant runtime. The add-on is not a GGUF or LoRA file and does nothing in
  llama.cpp, vLLM or transformers.
- The runtime's optional MTP speed-up was not used: the server launchers pass `--no-mtp`. The patch leaves the
  MTP head's own layer unedited, and speed and behaviour with MTP on were not measured.
- Not tested: `--router-mode fast` and `balanced`, images, long conversations, the other LookAtMyQuant builds
  of this model, and how the AWS tunnel behaves over many hours.

## Files

| Path | What it is |
|---|---|
| `addon/ablate.safetensors` | The edit: 1.7 MB, 104 tensors |
| `work/ablate.patch` | The change to LookAtMyQuant v0.8.4 (two files) that makes it apply the add-on |
| `chat.sh`, `ask.sh`, `serve.sh` | Launchers |
| `work/build_addon.py`, `work/gguf_lora.py`, `work/calib_C.json` | Rebuild the add-on from the adapter and the fitted strengths |
| `work/local_check.py`, `work/make_prompts.py`, `work/serve_check.py`, `work/remote_check.py` | The 20-request spot check, on the laptop or against a server |
| `work/fetch_tail.py` | Multi-connection download with a checksum, used for one slow 6.7 GB file |
| `cloud/` | The scripts behind the results: machine setup, the refusal and quiz runs, the strength fit, summaries |
| `aws-start.sh`, `aws-stop.sh`, `aws-status.sh`, `aws-host.env.example`, `cloud/host/` | The on-demand AWS machine |
| `publish_hf.sh`, `hf-card-header.yml` | Publish these files as a Hugging Face model repository |
| `LICENSE`, `NOTICE`, `LICENSES/` | Apache 2.0 for this repository, credits, and the runtime's MIT licence |

`cloud/` was recovered from the build session's record after the first cloud machine was deleted. The files are
as they were first sent to the machine; small later edits made on the machine are not included.

To rebuild the add-on instead of using the stored one, download the adapter into `adapter/` and run:

```bash
venv/bin/python -I work/build_addon.py adapter/Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf work/calib_C.json addon/ablate.safetensors snap
```

It prints a content checksum. The stored file's is
`5d2cf68cd19ac92bc6f85d7d81f3553305e6ee4ddd7463457860fdfab2c5116a`.

## License and credits

The add-on, scripts and patch in this repository are Apache 2.0 (`LICENSE`, with credits in `NOTICE`). The patch
modifies MIT-licensed code; that licence is in `LICENSES/LookAtMyQuant-MIT.txt`.

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Compression and runtime: LookAtMyQuant by Shin Megami Boson (MIT),
  https://github.com/ShinMegamiBoson/lookatmyquant
- Refusal directions: [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) (Apache 2.0)
- Benchmarks: JailbreakBench (JBB-Behaviors) and MMLU
