![A smug kangaroo leans on a computer with the Blood logo. The prompt says “One word only.” The reply is “Yeah, nah.”](assets/header.png)

# bloody-tokens

A standalone terminal chat client and OpenAI Responses API server for Qwen3, Qwen3.5, and Qwen4 text models, written end-to-end in [Blood](https://github.com/anomalyco/blood).

The chat UI, HTTP server, BPE tokenizer, safetensors loader, SIMD CPU kernels, and runtime SPIR-V Vulkan shader generator all compile into a single native binary—no CUDA toolkit, Python environment, C adapter, or external shader compiler required.

## Features

- **Zero external inference stack**: calls `libc` and the system Vulkan loader directly; generates SPIR-V shaders at startup.
- **Terminal chat & Responses API**: stream replies interactively in your terminal (or over piped stdin), or serve `POST /v1/responses` (JSON and SSE) for OpenAI SDKs.
- **Direct BF16 checkpoints**: loads official [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), Qwen3.5-0.8B, Qwen3-0.6B, and [Qwen4-35B-A3B](QWEN4.md) (MoE) safetensors directly offline with FP32 accumulation.
- **NVIDIA Vulkan GPU + CPU execution**: cooperative-matrix tiled prefill, tiled & indexed attention, block Gated DeltaNet, grouped-expert MoE routing, paged KV cache (up to 262K on Qwen3.5 / 1M on Qwen4), and multi-core SIMD CPU fallback.
- **Verified multi-token prediction (MTP)**: drafts up to 3 tokens per GPU step on Qwen3.5 using its built-in predictor with bit-exact verification and rollback.
- **Automatic prefix caching** reuses prompt state across chat turns and HTTP requests. On the GB10, a [Qwen4 code review follow-up](QWEN4.md#prefix-caching) reached first text in 421 ms with caching and 5,897 ms without it.
- **Concurrent GPU batching**: up to 32 request slots (`--parallel`), batching up to 4 compatible requests concurrently with isolated caches and sampling parameters.

## Quick start

Targets 64-bit little-endian Linux. The binary links `libvulkan` even in CPU mode (only `--device gpu` opens a GPU device).

### 1. Build

On Ubuntu (with the NVIDIA Vulkan driver installed for GPU mode):

```sh
sudo apt-get install clang git make curl ca-certificates libvulkan-dev
git clone --depth 1 --branch v0.0.19 https://github.com/anomalyco/blood.git .deps/blood
sh .deps/blood/tools/install/install.sh --version 0.0.19
export PATH="$HOME/.blood/bin:$PATH"
make build
```

Requires Blood `0.0.19`, Clang 16+, Git, Make, curl, and `libvulkan-dev`.

### 2. Get a checkpoint

Download the default [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) checkpoint (~8.8 GiB) into `models/Qwen3.5-4B/` (or pass `--model /path/to/checkpoint` at runtime).

### 3. Run

```sh
# Chat on GPU (default)
./bloody-tokens

# Chat on CPU
./bloody-tokens --device cpu --threads 20

# Start the local Responses API server
./bloody-tokens --serve 8080
```

## Usage

### Terminal chat

Running `./bloody-tokens` without `--serve` starts a local streaming chat session with no open sockets. Conversation history stays in memory and automatically reuses cached prompt tokens across turns.

| Command | Action |
| --- | --- |
| `/paste` | Enter a multi-line message, then `/send` on its own line |
| `/clear` or `/reset` | Clear conversation history and cached prefix without reloading the model |
| `/help` | Show chat commands |
| `/quit`, `/exit`, or `Ctrl+D` | Exit |

After each reply, a dim footer on stderr reports output count, decode speed, and prefix cache hits (e.g., `└ 128 tok / 59.5 tok/s · 512/548 input tokens cached`). Set `NO_COLOR=1` to disable dimming.

**Piped input** treats each nonempty line as a turn and writes only replies to stdout:

```sh
printf '%s\n' 'What is 17+24? Give only the number.' 'Double that number.' | ./bloody-tokens
```

### Responses API server

Start a loopback HTTP server on `127.0.0.1`:

```sh
./bloody-tokens --serve 8080
```

> **Note:** The server has no authentication or TLS—keep it local. Stop it with `Ctrl+C` or `SIGTERM`.

Send a request:

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.5-4B",
    "input": "What is 17+24? Give only the number.",
    "max_output_tokens": 16
  }'
```

- **Streaming (SSE):** pass `"stream": true` and use `curl -N`.
- **OpenAI SDKs:** set `base_url="http://127.0.0.1:8080/v1"`, any nonempty API key, and call `responses.create(...)`. Reply text is in `response.output_text` (`output[0].content[0].text` on the wire).

| Route | Description |
| --- | --- |
| `GET /health` | Ready status, active model ID, and device |
| `GET /v1/models` | Lists the loaded model |
| `POST /v1/responses` | Stateless text generation as JSON or [Responses SSE events](https://developers.openai.com/api/reference/resources/responses/streaming-events) |

**Supported request fields:** `model`, `input` (string or array of `system`/`developer`/`user`/`assistant` messages with string or `input_text`/`output_text` content), `instructions`, `stream`, `max_output_tokens` (defaults to remaining context window), `temperature` (`0` = greedy, default; `> 0` enables top-20 sampling), and `top_p`.

**Out of scope:** images, audio, tools/function calling, structured output, reasoning/thinking mode, background requests, and stored/stateful responses (`previous_response_id` / `conversation`). Send the full conversation history on each turn; prefix caching handles reuse automatically.

### Supported models

Each process loads one checkpoint directory (`--model`). The loader reads `config.json`, `model.safetensors` (or sharded `model.safetensors.index.json`), and tokenizer files (`vocab.json`, `merges.txt`, `tokenizer_config.json`).

| Verified checkpoint | Architecture | Default path |
| --- | --- | --- |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) *(default)* | 32 layers — Gated DeltaNet + gated GQA | `models/Qwen3.5-4B/` |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 24 layers — Gated DeltaNet + gated GQA | `models/Qwen3.5-0.8B/` |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | 28 layers — full GQA | `models/Qwen3-0.6B/` |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | 40 layers — Gated DeltaNet + indexed attention, MoE (8/256 experts + shared), 1M context ([guide & benchmarks](QWEN4.md)) | `models/Qwen4-35B-A3B/` |

```sh
# Example: serve Qwen3-0.6B on port 8081
./bloody-tokens --model models/Qwen3-0.6B --serve 8081

# Example: chat with Qwen4-35B-A3B
./bloody-tokens --model models/Qwen4-35B-A3B
```

- **API model IDs:** derived from the directory name (`Qwen*` directories get a `Qwen/` prefix). Override with `--model-id`. Requests match the full ID or final path component case-insensitively; unknown IDs return `404`.
- **Other checkpoints:** `qwen3`, `qwen3_5` / `qwen3_5_text`, and `qwen4_moe` / `qwen4_moe_text` BF16 checkpoints with compatible dimensions also load (the vision encoder is skipped). Scaled RoPE, sliding-window attention, and Qwen4's separate MTP predictor are not yet implemented. See [QWEN4.md](QWEN4.md) for Qwen4 memory requirements, execution details, and GB10 measurements.

### CLI reference

| Flag | Default | Description |
| --- | --- | --- |
| `--serve PORT` | *(chat mode)* | Start the loopback Responses API server (`0` picks a free port; `--port` is an alias) |
| `--device` | `gpu` | `gpu` (NVIDIA Vulkan 1.1) or `cpu` |
| `--model PATH` | `models/Qwen3.5-4B` | Path to checkpoint directory |
| `--model-id ID` | *(from dir name)* | Override the model ID exposed by the API |
| `--context TOKENS` | *(checkpoint max)* | Cap combined input + output tokens per request (e.g., `8192`; Qwen3.5-4B max is `262144`) |
| `--parallel N` | `1` | Max concurrent HTTP request slots (`1..32`; overflow returns `503`) |
| `--mtp-steps N` | `3` | GPU draft steps per single greedy request (`1` or `3`; batched/CPU use at most `1`; disabled when `temperature > 0`) |
| `--full-draft-head` | `false` | Use BF16 instead of the compact INT8 draft head (~625 MiB on 4B) for MTP proposals |
| `--no-mtp` | `false` | Disable multi-token prediction and skip loading the predictor |
| `--kv-cache` | `fp32` | Select `fp32` or [`sealkv4`](benchmarks/sealkv.md) for lossy 4-bit attention caching on NVIDIA Vulkan, including [Qwen4](QWEN4.md#sealkv) |
| `--no-prefix-cache` | `false` | Reprocess the full prompt every turn and retain no reusable prefix state |
| `--threads N` | `20` | Max CPU inference threads (`1..512`; pool can also be capped via `BLOOD_THREADS`) |

If other Vulkan drivers print discovery errors, select the NVIDIA ICD explicitly:

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json ./bloody-tokens --device gpu
```

## Prefix caching

Chat and the HTTP server reuse matching prompt prefixes in memory by default. Qwen4 supports prefix caching on CPU and NVIDIA Vulkan, including the subgroup fallback. Dense Qwen3 and Qwen3.5 support it on CPU and tiled NVIDIA GPUs. Use `--no-prefix-cache` to process the full prompt on every turn.

- Keep sending the full conversation history. Blood tokenizes it with the chat template, matches every token ID against saved checkpoints in [src/api/prefix.blood](src/api/prefix.blood), and processes only the new tail.
- Each slot holds one rolling checkpoint in memory. The server picks the longest matching idle slot, falling back to an empty or least-recently-used idle slot (shared across all clients of the process).
- Responses report `usage.input_tokens_details.cached_tokens` (skipped tokens) and `cache_write_tokens` (newly retained tokens), both counted in `usage.input_tokens`. A few tokens at the boundary are normally replayed as the previous reply enters history.
- Prefix reuse works with both cache formats. The default `fp32` keeps full-precision attention rows. The optional `sealkv4` compresses older rows and can change the reply.
- Qwen4 checkpoints end at a complete attention index group and preserve the two preceding token IDs and lexical convolution history. Switching between short and tiled GPU prefill can cause a cache miss. See the [Qwen4 measurements](QWEN4.md#prefix-caching).

## Benchmarks (NVIDIA GB10)

Measured with the release build serving the official Qwen3.5-4B BF16 checkpoint over loopback streaming HTTP (`--device gpu --context 8192 --mtp-steps 3`, greedy, 8 output tokens). See [QWEN4.md](QWEN4.md#measurements-on-nvidia-gb10) for Qwen4-35B-A3B benchmarks (29.3 tok/s decode on Vulkan, 7.2× grouped-expert prefill speedup).

### Follow-up turns (prefix reuse)

Median of turns 2 and 3 across three 3-turn conversations (`--parallel 1`), toggling only `--no-prefix-cache`. All 45 replies matched byte-for-byte.

| First input | First text (off) | First text (on) | Speedup | Total (off) | Total (on) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 tokens | 64 ms | 48 ms | **1.3×** | 207 ms | 189 ms |
| 1,024 tokens | 292 ms | 78 ms | **3.7×** | 438 ms | 223 ms |
| 4,096 tokens | 1,076 ms | 121 ms | **8.9×** | 1,230 ms | 282 ms |
| 4,997 tokens (source code) | 1,255 ms | 69 ms | **18.3×** | 1,453 ms | 250 ms |
| 7,936 tokens | 2,112 ms | 80 ms | **26.4×** | 2,300 ms | 248 ms |

In a separate full-window check (262,140 input tokens → 4 output tokens = 262,144 total), end-to-end time dropped from **131.4 s** cold to **0.77 s** cached (262,128 tokens reused, identical reply).

### Cold time-to-first-text vs. SGLang

Both Blood (`--no-prefix-cache --parallel 4`) and SGLang `1.0.1+g9aa213f253d3` (BF16, 4 slots, 3 NEXTN steps, radix cache off) resident on the same GB10, interleaved per trial, median of 3 warm runs:

| Input tokens | Prompt | Blood (baseline `ae35a8d`) | Blood (current) | SGLang | Blood time saved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Repeated word | 62 ms | **61 ms** | 98 ms | 1.8% |
| 512 | Repeated word | 85 ms | **80 ms** | 113 ms | 5.7% |
| 1,024 | Repeated word | 160 ms | **151 ms** | 171 ms | 5.3% |
| 2,048 | Repeated word | 322 ms | **302 ms** | 320 ms | 6.0% |
| 4,096 | Repeated word | 651 ms | **601 ms** | 621 ms | 7.8% |
| 8,128 | Repeated word | 1,455 ms | 1,252 ms | **1,180 ms** | 13.9% |
| 4,032 | Source code | 691 ms | **605 ms** | 615 ms | 12.4% |
| 8,064 | Source code | 1,486 ms | 1,243 ms | **1,170 ms** | 16.4% |

<details>
<summary>More benchmarks: decode throughput, concurrent batching, earlier kernel comparisons & methodology</summary>

#### Single-stream decode & 4-stream batching (vs. SGLang)

Warm release build (`--device gpu --context 8192 --parallel 4`, greedy, no prefix cache) vs. SGLang `1.0.1+g9aa213f253d3` on the same GB10 (3 draft steps single-stream; 1 step batched in Blood):

| Workload | Earlier Blood (1 draft) | Blood | SGLang |
| --- | ---: | ---: | ---: |
| Single-stream decode (tokens/s) | 38.5 | **51.8** | 43.9 |
| Four concurrent streams (total tokens/s) | 35.4 | **135.4** | 133.5 |
| First text, 18–25 input tokens | 141 ms | **48 ms** | 115 ms |
| First text, 1,024 input tokens | 2,996 ms | 316 ms | **164 ms** |

Single-stream speed by prompt (128 output tokens, varies with draft acceptance):
- `Write a story about puppies.` — **41.1 tok/s**
- `Write a python program to generate all permutations. Explain.` — **52.0 tok/s**
- `Count from 1 to 200 separated by commas.` — **69.9 tok/s**

Earlier runs of the same workload reached **43.0 tok/s** with `--mtp-steps 1` and **26.4 tok/s** with `--no-mtp` (all 24 replies matched across configs). Earlier CPU runs on 20 Arm cores measured **9.9–11.1 tok/s**.

#### Tiled attention, block DeltaNet & fused SwiGLU (solo Blood builds, without SGLang loaded)

| Input tokens | Prompt | Before | After | Time saved |
| ---: | --- | ---: | ---: | ---: |
| 256 | Repeated word | 85 ms | 71 ms | 16.6% |
| 512 | Repeated word | 158 ms | 123 ms | 22.3% |
| 1,024 | Repeated word | 316 ms | 239 ms | 24.3% |
| 2,048 | Repeated word | 703 ms | 482 ms | 31.4% |
| 4,096 | Repeated word | 1,621 ms | 992 ms | 38.8% |
| 8,128 | Repeated word | 4,038 ms | 2,150 ms | 46.7% |
| 4,032 | Source code | 1,605 ms | 988 ms | 38.5% |
| 8,064 | Source code | 4,003 ms | 2,125 ms | 46.9% |

With a 4,096-token prompt and 128-token reply, median end-to-end time dropped from 5.99 s to 4.74 s.

#### Earlier Vulkan GEMM progression

| Input tokens | `68e11ea` | Previous GEMM | Shared-memory GEMM | Time saved vs. previous |
| ---: | ---: | ---: | ---: | ---: |
| 32 | — | 49 ms | 48 ms | 2.2% |
| 64 | 69 ms | 67 ms | 53 ms | 20.6% |
| 128 | — | 78 ms | 64 ms | 17.7% |
| 192 | — | 90 ms | 74 ms | 17.7% |
| 256 | 117 ms | 102 ms | 86 ms | 15.2% |
| 320 | — | 124 ms | 109 ms | 11.9% |
| 384 | — | 139 ms | 121 ms | 13.5% |
| 512 | 203 ms | 173 ms | 156 ms | 9.5% |
| 513 | 328 ms | 188 ms | 174 ms | 7.6% |
| 768 | 368 ms | 267 ms | 237 ms | 11.3% |
| 1,024 | 415 ms | 342 ms | 316 ms | 7.6% |
| 1,536 | 697 ms | 564 ms | 521 ms | 7.7% |
| 2,048 | 945 ms | 754 ms | 698 ms | 7.3% |
| 4,096 | 2,328 ms | 1,737 ms | 1,625 ms | 6.4% |
| 8,128 | 6,317 ms | 4,268 ms | 4,045 ms | 5.2% |

Vulkan timestamps put matrix multiplication at 199.6 ms before vs. 172.0 ms after for 1,024 input tokens; all 45 replies matched byte-for-byte.

#### Prompt & storage notes

- **Repeated-word prompt:** `Read these words.`, repeated ` blue`, then `Write a story about puppies.` (24 fixed/template tokens).
- **Source prompts:** excerpts from [src/api](src/api) asking about speculative decoding / draft selection / socket writes.
- **KV storage check:** 1,024 tokens of FP32 KV across 8 attention layers + predictor = 72 MiB raw (67.0 MiB Zstd-1; 60.8 MiB with separated exponent bytes). Reusing live buffers adds no KV storage or decompression overhead.

</details>

## Architecture & source layout

[src/main.blood](src/main.blood) parses CLI options and launches either the terminal chat loop or the HTTP server. All source files share the `bloody_tokens` namespace, with unit tests alongside code in `*_tests.blood`.

| Directory | Responsibility |
| --- | --- |
| [src/cli](src/cli) | Interactive terminal input, conversation state, slash commands, streamed output |
| [src/api](src/api) | HTTP routes, Responses parsing, [generation](src/api/generation.blood), [request batching](src/api/batch.blood), [prefix matching](src/api/prefix.blood), JSON/SSE |
| [src/tokenizer](src/tokenizer) | Vocabulary loading, Unicode normalization, byte-pair encoding |
| [src/model](src/model) | Config, safetensors reader, shared decoder blocks, per-request state |
| [src/model/qwen](src/model/qwen) | Qwen3 / Qwen3.5 / Qwen4 config, tensor mapping, chat templates, MoE/sparse layers, MTP predictor |
| [src/backends](src/backends) | Shared [Backend service](src/backends/backend.blood) and tensor helpers |
| [src/backends/cpu](src/backends/cpu) | SIMD CPU kernels, worker-pool execution, sampling |
| [src/backends/vulkan](src/backends/vulkan) | Vulkan FFI, memory/cache management, command planner, [SPIR-V shader generator](src/backends/vulkan/shaders) |

<details>
<summary>GPU kernels, memory footprint & extending the decoder</summary>

### Vulkan execution details

Vulkan executes projections, residuals, normalization, SwiGLU, RoPE, causal GQA, DeltaNet convolution/recurrence, and GPU-side greedy / top-20 / nucleus sampling (returning only token IDs). The CPU handles HTTP, tokenization, embedding lookup, final pre-vocab norm, and speculative scheduling.

- **Device requirements:** NVIDIA Vulkan 1.1 with 32-lane arithmetic subgroups and sufficient storage buffer range (the 4B vocab head needs 1,271,398,400 bytes). Tiled kernels require input widths divisible by 256, head dims divisible by 32, and rotary widths divisible by 64.
- **Cooperative-matrix prefill:** on GPUs supporting 16×16×16 BF16 cooperative matrices with FP32 accumulation, Blood reorders weights once and processes up to 1,024 prompt tokens per pass (64-row padding above 64 tokens; fallback subgroup kernels handle up to 32 tokens; CPU handles up to 4).
- **Kernel optimizations** (inspired by [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/prefill.cuh) shared KV tiling and [Triton](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) workgroup ordering, generated directly as SPIR-V):
  - [Projection planner](src/backends/vulkan/plan.blood) & [shared-memory GEMM](src/backends/vulkan/shaders/gemm_shared.blood): double-buffered 32-column strips (≤12 KiB workgroup memory) plus fused gate/up SwiGLU packing at ≥256 padded rows.
  - [Fragment layout check](src/backends/vulkan/shaders/fragments.blood): validates GPU matrix layout at startup before enabling tile-element kernels.
  - [Tiled attention](src/backends/vulkan/shaders/flash.blood): 16×16 BF16 query/key tiles, online FP32 softmax, shared KV tiles across 4 query heads, FP32 persistent KV cache (≥128 padded rows/sequence).
  - [Direct tile packing](src/backends/vulkan/shaders/dense.blood) & [block DeltaNet](src/backends/vulkan/shaders/delta_block.blood): 16-token block recurrence updates and direct BF16 packing from norm/[DeltaNet gating](src/backends/vulkan/shaders/delta.blood).
  - [Predictor shortcut](src/backends/vulkan/predictor.blood): skips attention output and FFN on non-final 1,024-token prefill chunks when populating the tied-embedding predictor's KV cache.
- **Scheduler & memory:** with `--parallel > 1`, the GPU scheduler waits up to 2 ms to batch up to 4 compatible requests (greedy and sampled batch separately). Windows above 8,192 tokens allocate [4,096-token KV pages](src/backends/vulkan/cache.blood) on demand via `VK_KHR_buffer_device_address`. For Qwen3.5-4B with MTP, budget **72 KiB per allocated KV token** (288 MiB/page; 18 GiB at full 262K), **201 MiB** for 4-bank DeltaNet rollback state, and **50.25 MiB** for the prefix checkpoint per GPU slot (~827 MiB/slot at 8K context, or ~777 MiB with `--no-prefix-cache`), plus weights and shared workspace.

### Extending the decoder

1. Add an architecture directory under `src/model/` and register its `model_type` and prompt template in [src/model/config.blood](src/model/config.blood) (see [src/model/qwen/config.blood](src/model/qwen/config.blood)).
2. Register the weight loader in [src/model/weights.blood](src/model/weights.blood), reusing [src/model/safetensors.blood](src/model/safetensors.blood) to map tensors into [src/model/decoder.blood](src/model/decoder.blood) blocks (see [src/model/qwen/weights.blood](src/model/qwen/weights.blood)).
3. Reuse existing ops where possible, or add new ones in [src/backends/cpu/execute.blood](src/backends/cpu/execute.blood) and [src/backends/vulkan/plan.blood](src/backends/vulkan/plan.blood) (both backends mirror filenames for `matvec`, `gqa`, `delta`, and `sampling`).

</details>

## Development & testing

```sh
make test      # Unit tests (no weights or GPU required)
make check     # Type check and lint
make shaders   # Validate generated SPIR-V against Vulkan 1.1 (requires spirv-val)
```

To run end-to-end inference tests against a local checkpoint under `models/`:

```sh
make smoke MODEL=Qwen3.5-4B DEVICE=gpu
# Or exercise subgroup fallback kernels without cooperative matrices:
QWEN_TEST_FALLBACK=1 make smoke MODEL=Qwen3.5-4B DEVICE=gpu
```

The smoke suite validates multilingual tokenization, logits against float32 Transformers, seeded top-p sampling, forced MTP draft rejection/rollback, causal masking, slot reuse, bit-exact prefix replay, and tiled-vs-FP32 hidden-state cosine similarity (>0.995).

---

The Unicode category and NFC tables in [src/tokenizer/unicode_data.blood](src/tokenizer/unicode_data.blood) are derived from [Unicode 16.0](https://www.unicode.org/Public/16.0.0/ucd/) under the [Unicode license](UNICODE-LICENSE.txt).
