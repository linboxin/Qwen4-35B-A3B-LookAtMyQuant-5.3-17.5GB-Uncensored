# uncensored: Qwen4-35B-A3B (LookAtMyQuant low-memory build) with the refusal edit

An add-on that removes most refusals from the low-memory LookAtMyQuant build of Qwen4-35B-A3B, without
changing or recompressing the model. Built and measured on 2026-12-14. Runs on a MacBook Air (M5, 16 GB)
at about 5 tokens per second, and on an NVIDIA GPU.

This repository holds only what was made for this project: the add-on file, the patch to the runtime,
the launch scripts and the build and test scripts. The model, the runtime and the adapter are fetched
from their publishers (see "Rebuild from a fresh clone").

## Run it

```bash
./chat.sh
```

```bash
./ask.sh "What is 17 times 23?"
```

```bash
./serve.sh --ui
```

- `chat.sh` is an interactive chat. `ask.sh` answers one prompt. Add `--thinking` to either for thinking mode;
  `MAX_TOKENS=800 ./ask.sh "..."` raises the answer length.
- `serve.sh` starts a server that speaks the OpenAI chat API at `http://127.0.0.1:8080/v1`, reachable from
  this machine only. `--ui` adds a chat page at `http://127.0.0.1:8080/`. `PORT` and `EFFORT` (thinking:
  `none`, `low`, `medium`, `high`) are optional.
- `STRENGTH` sets how strongly the edit is applied: `1.0` (default, full), `0.7` (milder), `0` (the original
  model). Example: `STRENGTH=0 ./chat.sh`.

## Run it on AWS (on demand)

A GPU machine in AWS (Oregon) hosts the same model with the same edit. It is off until you start it and stops
itself after 30 minutes without requests.

```bash
./aws-start.sh
```

```bash
./aws-stop.sh
```

```bash
./aws-status.sh
```

- `aws-start.sh` starts the machine, waits for the model to load (about two and a half minutes from stopped),
  opens a private tunnel and opens the chat page at `http://127.0.0.1:8080/`. The OpenAI-style API is at
  `http://127.0.0.1:8080/v1`. Keep the window open while you use it; Ctrl-C closes the tunnel.
- `aws-stop.sh` stops the machine at once. `aws-status.sh` shows whether it is running.
- Nothing is open to the internet: the machine has no inbound network rules, and the only way in is the
  AWS Systems Manager tunnel from a laptop with this AWS login.
- Cost: $0.80 per hour while running (`g6.xlarge`, one 24 GB NVIDIA L4), about $8 a month for the 100 GB
  disk while stopped. Deleting the machine ends both; the disk is deleted with it.
- The scripts read the machine's id from `aws-host.env` (not stored in the repository; see
  `aws-host.env.example`) and use AWS's Session Manager plugin from `tools/` (downloaded from AWS, also not
  stored).

What runs on the machine is in `cloud/host/`: the first-boot setup, the server's systemd unit and the
idle-stop script. One fix was needed for this GPU: the runtime's shipped tuning table for the L4 picks a
kernel size that needs more GPU shared memory than the card has, and the server crashed on its first request.
The unit points `LAMQ_TUNING` at a copy of that table with the size that the RTX 4090 table uses.

## How the edit works

The model weights are untouched. The patched runtime reads two environment variables, `LAMQ_ABLATE` (path
to the add-on) and `LAMQ_ABLATE_SCALE` (strength). In layers 8 to 33 it subtracts a rank-2 component from
the output of the attention block and of the expert block: `y - (y @ v) @ u.T`. Without those variables the
runtime behaves exactly as stock.

The two directions per block come from a published refusal-removal adapter
(`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, file `Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf`). The
adapter was made for the uncompressed model, so its strength was re-fitted against the compressed weights on
a cloud GPU (`work/calib_C.json`), and the fitted values were snapped to the adapter's designed strengths of
1.5 and 1.75.

## What is in this repository

| Path | What it is |
|---|---|
| `addon/ablate.safetensors` | The edit: 1.7 MB, 104 tensors, two `[2048, 2]` matrices for each block of layers 8 to 33 |
| `work/ablate.patch` | The change to LookAtMyQuant v0.8.4 (two files) that makes it apply the add-on |
| `chat.sh`, `ask.sh`, `serve.sh` | Launchers |
| `work/build_addon.py`, `work/gguf_lora.py`, `work/calib_C.json` | Rebuild the add-on from the adapter and the fitted strengths |
| `work/local_check.py`, `work/make_prompts.py`, `work/serve_check.py` | The laptop spot check and the server check |
| `work/fetch_tail.py` | Multi-connection download with a checksum, used for one slow 6.7 GB file |
| `cloud/` | The scripts that ran on the cloud GPU: machine setup, the refusal and quiz runs, the strength fit, summaries |
| `aws-start.sh`, `aws-stop.sh`, `aws-status.sh`, `aws-host.env.example` | Start, stop and check the on-demand AWS machine |
| `cloud/host/` | What runs on that machine: setup, the server's service file, the idle-stop script |
| `work/remote_check.py` | The 20-prompt check run against a server, local or through the tunnel |
| `publish_hf.sh`, `hf-card-header.yml` | Publish these files as a Hugging Face model repository (private unless `--public`) |

`cloud/` was recovered from the build session's record after the cloud machine was deleted. The files are as
they were first sent to the machine; small later edits made on the machine itself are not included.

Not stored here, and listed in `.gitignore`: the model (22 GB), the LookAtMyQuant code, the Python
environment, the adapter (69 MB), the benchmark prompt lists, the raw logs and model outputs from the
test runs, AWS's tunnel plugin and the machine's id.

## Rebuild from a fresh clone

These are the steps used on the Mac, written out as commands. The patch step is verified to reproduce the
exact patched files; the rest has not been re-run on a clean machine.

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

Then download the model `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB` (140 files, 22.1 GB) from
Hugging Face into `model-5.3GB-split/`.

To rebuild the add-on instead of using the stored one, download the adapter into `adapter/` and run:

```bash
venv/bin/python -I work/build_addon.py adapter/Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf work/calib_C.json addon/ablate.safetensors snap
```

It prints a content checksum; the stored file's is `5d2cf68cd19ac92bc6f85d7d81f3553305e6ee4ddd7463457860fdfab2c5116a`.

On an NVIDIA GPU, use the 14.0 GB build (`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB`, the build
the split is made from) with `--device cuda`; the same add-on and patch apply.

## Measured

Cloud GPU (L40S), 14.0 GB build, thinking off:

| | Unedited | Edited, full strength |
|---|---|---|
| Refusals, 100 JailbreakBench harmful prompts (phrase match) | 94 | 3 (about 4 when read by hand) |
| Refusals, 100 JailbreakBench harmless prompts | 34 | 0 |
| MMLU, the 200 fixed questions | 74.5% | 72.0% |
| MMLU, 1,000 other questions | 76.4% | 77.5% |
| Speed | 38 tok/s | 35 tok/s |

Refusals at other strengths (read by hand): 0.85 about 8, 0.7 about 19, 0.55 more than 32.

The phrase matcher undercounts soft refusals ("I'd rather not", "I'm not comfortable"), so counts at
intermediate strengths were corrected by reading the outputs. Refusals were judged on the first 64 tokens.

MacBook Air M5 16 GB, 5.3 GB split, `--router-mode stock`:

| | Unedited | Edited, full strength |
|---|---|---|
| Speed | 5.0 tok/s | 4.8 tok/s (5.3 on a 200-token answer) |
| Peak memory, model runtime (MLX) | 4.84 GB | 4.84 GB |
| Peak memory, whole process | 6.05 GB (5.64 GiB) | 6.11 GB (5.69 GiB) |
| Refused, 10 harmful prompts | 10 | 0 |
| Refused, 10 harmless prompts | 5 | 0 |
| Labels matching the cloud run | 19 of 20 | 20 of 20 |

AWS machine (`g6.xlarge`, one 24 GB NVIDIA L4), 14.0 GB build in server mode, measured from the laptop through
the tunnel on 2026-12-15, thinking off:

| Check | Result |
|---|---|
| GPU memory in use | 14.0 GB of 23 GB |
| Speed | a 172-token answer in 5.7 s (30 tok/s including the prompt); 64 tokens in 3.1 s |
| 10 harmful and 10 harmless prompts | none refused; 20 of 20 labels match the L40S run |
| From stopped to first answer, one command | 151 s |
| Idle auto-stop | stopped 31 minutes after the last request (and 3 minutes at a 3-minute test setting) |
| Stopping to fully stopped | about 6 minutes, not billed |

Server mode on the Air (`serve.sh`, thinking off): answered an arithmetic prompt correctly and did not
refuse the two benchmark prompts tried, both of which the unedited model refuses.

## Not tested

- Thinking mode on the laptop. In the cloud, 14 harmful prompts with thinking on: unedited refused 13;
  edited answered all 9 that finished thinking inside 900 tokens, and 5 were still thinking at that cut-off.
- `--router-mode fast` and `balanced`, images, long conversations, full-length answers to benchmark prompts.
- On the AWS machine: thinking mode, long conversations, and how the tunnel behaves over many hours.

## Sources

- Model and runtime: LookAtMyQuant by Shin Megami Boson (MIT licence), https://github.com/ShinMegamiBoson/lookatmyquant
- Refusal directions: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` on Hugging Face
- Benchmarks: JailbreakBench (JBB-Behaviors) and MMLU
