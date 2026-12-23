![A smug kangaroo leans on a computer with the Blood logo. The prompt says “One word only.” The reply is “Yeah, nah.”](assets/header.png)

# bloody-tokens

A local terminal chat and OpenAI Responses server for dense Qwen3 and Qwen3.5 text models. The default checkpoint is the official [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). The chat interface, server, tokenizer, model, CPU kernels and Vulkan compute shader generator are written in [Blood](https://github.com/anomalyco/blood). The executable calls the system Vulkan loader and libc directly. It needs no CUDA toolkit or runtime, C adapter, inference service, shader compiler, or Python environment.

## Start

On 64-bit little-endian Linux, install Blood 0.0.19, Clang 16 or newer, Git, Make, curl and the Vulkan development library. The single binary links the Vulkan loader even in CPU mode. Only GPU mode opens a device.

On Ubuntu, with the NVIDIA Vulkan driver already installed for GPU use, run

```sh
sudo apt-get install clang git make curl ca-certificates libvulkan-dev
git clone --depth 1 --branch v0.0.19 https://github.com/anomalyco/blood.git .deps/blood
sh .deps/blood/tools/install/install.sh --version 0.0.19
export PATH="$HOME/.blood/bin:$PATH"
make build
```

Place the [official Qwen3.5-4B checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) in `models/Qwen3.5-4B/` or pass `--model /path/to/Qwen3.5-4B` to use an existing copy. The checkpoint takes about 8.8 GiB of disk space. Both CPU and GPU modes read the two original BF16 safetensors shards directly, use FP32 accumulation and run offline.

## Chat in the terminal

Run `./bloody-tokens` to chat on the GPU. It loads the model locally and opens no listening socket. Type a message and press Enter. Replies stream as the model generates them. The conversation stays in memory until you clear it or exit.

| Command | Action |
| --- | --- |
| `/paste` | Enter multiple lines, then type `/send` on its own line |
| `/clear` or `/reset` | Start a new conversation without reloading the model |
| `/help` | Show the chat commands |
| `/quit`, `/exit` or Ctrl+D | Quit |

Each turn includes the conversation history in the prompt. Chat automatically [reuses matching prompt tokens](#prompt-reuse) across turns. `/clear` and `/reset` discard both the history and its checkpoint. A reply can use the rest of the checkpoint’s context window. The official Qwen3.5-4B checkpoint allows 262,144 tokens in total, including the chat template, history and reply. Use `./bloody-tokens --context 8192` for a smaller window. If a message leaves no room for a reply, chat keeps the previous history and asks you to shorten it or clear the conversation.

After each reply, the dim footer shows output count, decode speed and how many input tokens came from the prefix cache. For example, `└ 128 tok / 59.5 tok/s · 512/548 input tokens cached` means Blood processed 36 new prompt tokens. The rate excludes the first token and prompt processing. For a one-token reply it uses the full turn time. Set `NO_COLOR=1` to disable dimming. Redirected standard error gets the same stats in plain text.

Piped input works too. Each nonempty line is a turn. Only the replies go to standard output.

```sh
printf '%s\n' 'What is 17+24? Give only the number.' 'Double that number.' | ./bloody-tokens
```

To chat on the CPU, run

```sh
./bloody-tokens --device cpu --threads 20
```

## Choose a checkpoint

Each process loads one checkpoint. Set `--model` to its directory. The loader reads `config.json` to choose the architecture, dimensions, layer order, attention parameters, vocabulary size, embedding tying and optional predictor. It accepts a single `model.safetensors` file or the shards listed in `model.safetensors.index.json`. The tokenizer reads `vocab.json`, `merges.txt` and `tokenizer_config.json`.

| Verified official checkpoint | Decoder | Local directory |
| --- | --- | --- |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | 32 layers, Gated DeltaNet and gated grouped-query attention | `models/Qwen3.5-4B/` |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 24 layers, Gated DeltaNet and gated grouped-query attention | `models/Qwen3.5-0.8B/` |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | 28 layers, grouped-query attention throughout | `models/Qwen3-0.6B/` |

For example, start the smaller full-attention model on another port with

```sh
./bloody-tokens --model models/Qwen3-0.6B --device gpu --serve 8081
```

The directory name supplies the default API ID. Directories named `Qwen*` get the `Qwen/` prefix. Use `--model-id` to override it, for example when working with a snapshot directory. Requests accept the full ID or its final component, ignoring case. Other IDs return HTTP 404.

The adapters recognize `qwen3`, nested `qwen3_5` and `qwen3_5_text` configurations. Other sizes with matching BF16 tensor layouts and supported dimensions can be loaded from disk. Unsupported model types, mixtures of experts, scaled RoPE and sliding-window variants require additional implementation. The vision encoder is skipped.

## Serve the Responses API

Start the HTTP server by specifying a loopback port.

```sh
./bloody-tokens --serve 8080
```

The server listens on `127.0.0.1:8080`. Stop it with Ctrl+C or SIGTERM. It has no authentication or TLS. Keep it local.

Send a request from another terminal.

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-4B","input":"What is 17+24? Give only the number.","max_output_tokens":16}'
```

For server-sent events, use `curl -N` and set `"stream":true`. In an OpenAI SDK, set the base URL to `http://127.0.0.1:8080/v1`, use any nonempty local API key, and call `responses.create`. The text is available as `response.output_text` in the SDK and `output[0].content[0].text` on the wire.

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports the ready model and device |
| `GET /v1/models` | Lists the local model |
| `POST /v1/responses` | Generates text as JSON or a stream of [Responses events](https://developers.openai.com/api/reference/resources/responses/streaming-events) |

This implements the stateless text subset of Responses. Send `input` as a string or an array of messages. Put system and developer messages first. User and assistant content can be plain strings or arrays of `input_text` and `output_text` parts. Use `instructions` for a system instruction. Include the conversation history on each call.

The default is greedy decoding with thinking disabled. Positive `temperature` enables sampling with the top 20 tokens and optional `top_p`. Omit `max_output_tokens` or send `null` to let the model generate until it stops or fills the context. The response reports the available output budget in `max_output_tokens`. Cached input still counts toward the window. An explicit limit that exceeds the remaining context returns HTTP 400. Reaching the output limit produces an `incomplete` response with usage and reason `max_output_tokens`.

Images, audio, tools, structured output, reasoning mode, background requests and stored responses are outside this API subset. The HTTP request body limit is 1 MiB.

## Prompt reuse

Dense Qwen3 and Qwen3.5 models reuse prompt state by default on CPU and on NVIDIA GPUs with tiled attention and the required DeltaNet kernels. Keep sending the full message history. Blood tokenizes it with the model's chat template and checks every ID in the saved prefix. The model only processes the remaining tail and new input on a hit. The context limit still applies to the whole conversation.

Each slot holds one rolling checkpoint in memory. The HTTP server selects the longest matching idle prefix, then prefers an empty slot or evicts the least recently used idle entry. All clients of the same process share this cache. Use `--no-prefix-cache` to disable reuse in chat or the server. Nothing is written to disk.

JSON replies and the final streaming event include `usage.input_tokens_details.cached_tokens` for the number of input tokens skipped and `cache_write_tokens` for the number newly retained. Both are included in `usage.input_tokens`. A hit normally leaves a few tokens to replay because the chat template changes when a reply becomes history. Blood also reprocesses the previous answer. This keeps generated and speculative tokens out of the saved prefix.

The [prefix matcher](src/api/prefix.blood) checks the predictor's extra input token when using MTP. An incompatible predictor, a change between short and tiled GPU prefill, or an edit inside the saved prefix can cause a miss. Indexed attention, lexical state, mixture-of-experts models and the subgroup-only Vulkan path currently run a full prefill.

## Execution and configuration

- `--device gpu` selects an NVIDIA Vulkan 1.1 device with 32-lane arithmetic subgroups and sufficient storage buffer range for each matrix and cache. The 4B vocabulary head needs 1,271,398,400 bytes. The tiled kernels require matrix input widths divisible by 256, head dimensions divisible by 32 and rotary widths divisible by 64. Unsupported shapes fail at startup.
- `--device cpu --threads 20` uses SIMD and the Blood worker pool. The thread count is a maximum. The runtime pool can also be limited with `BLOOD_THREADS`.
- `--context TOKENS` overrides the combined input and output budget for chat and the server. The default and maximum come from `max_position_embeddings` in the checkpoint’s text configuration. Choose a positive value that leaves room for the formatted prompt and a reply. For example, `./bloody-tokens --serve 8080 --context 32768` limits each request to 32,768 tokens.
- `--parallel 1` reserves one request slot by default. Choose up to 32. Use `--parallel 4` to batch four concurrent GPU requests. Requests beyond the configured limit receive HTTP 503. Disconnecting releases the slot.
- `--mtp-steps 3` allows up to three draft tokens for a single greedy GPU request when the checkpoint includes a predictor. The main decoder verifies each proposed prefix in one pass. Use `--mtp-steps 1` for one draft. Concurrent batches and CPU requests use at most one. Positive temperature disables speculation.
- `--full-draft-head` uses the original BF16 vocabulary projection for proposals. By default the tiled GPU path also builds a shared INT8 copy of that projection at startup with one scale per 128 weights. It saves bandwidth on draft tokens and takes about 625 MiB for 4B. The main decoder always scores the full vocabulary with the original BF16 weights. `--no-mtp` skips both the predictor and the extra copy.
- `--serve PORT` starts the loopback HTTP server. Use `--serve 0` to choose an available port. The older `--port PORT` spelling is an alias.

Blood generates SPIR-V at startup. No external kernel collection is needed. Vulkan executes the projections, residuals, block normalization, SwiGLU, rotary embeddings, causal grouped-query attention, DeltaNet convolution and recurrence. GPU sampling performs greedy selection or top-20 reduction, temperature scaling, nucleus truncation and the random draw. Only the selected token IDs cross back from the sampler. The CPU handles HTTP, tokenization, main model embedding lookup, normalization before the vocabulary projection and speculative scheduling.

On devices supporting 16×16×16 BF16 cooperative matrices with FP32 accumulation, Blood reorders the weights once and processes up to 1,024 prompt tokens per pass. Above 64 tokens, each sequence rounds up to the next 64-row tile. A 513-token prompt uses 576 rows. Only real tokens advance the cache. Other supported NVIDIA devices use the subgroup kernels with up to 32 tokens. CPU prompt batches contain up to four tokens. BF16 rounding and the order of floating-point reductions can change close token decisions between backends or batch sizes.

The [projection planner](src/backends/vulkan/plan.blood) chooses matrix tiles from the prompt batch and output dimensions. Short prompts use small tiles so more workgroups can run at once. For larger projections, [two subgroups share a 32-column strip](src/backends/vulkan/shaders/gemm_shared.blood) of the activations and weights. They start loading the next strip while multiplying the current one. The kernel uses up to 12 KiB of workgroup memory and the same BF16 weights as decoding.

For dense models, Blood [checks the GPU’s matrix layout](src/backends/vulkan/shaders/fragments.blood) at startup before using kernels that access individual tile elements. The planner selects kernels automatically based on head dimensions, subgroup support and available storage buffer range.

- At a padded width of 128 rows per sequence, [tiled attention](src/backends/vulkan/shaders/flash.blood) starts processing 16 queries and 16 keys at a time. It uses temporary BF16 tiles, an online FP32 softmax and FP32 accumulators. Four query heads sharing a KV head can read a single tile from workgroup memory. The persistent key/value cache stays FP32.
- With at least 128 padded rows across a dense batch, [normalization](src/backends/vulkan/shaders/dense.blood) and [DeltaNet gating](src/backends/vulkan/shaders/delta.blood) pack the next matrix’s BF16 input tiles directly. This skips an FP32 write and a separate packing pass.
- At 128 padded rows per sequence, [DeltaNet](src/backends/vulkan/shaders/delta_block.blood) solves the dependencies within each 16-token block, then updates the FP32 recurrent state once per block. Two BF16 terms retain more of the state’s precision in the matrix products.
- With at least 256 padded rows across a batch, the [fused gate and up projection](src/backends/vulkan/shaders/gemm_shared.blood) applies SwiGLU in registers and writes packed BF16 tiles directly for the down projection.
- When a single request uses Qwen’s tied-embedding predictor, [full 1,024-token chunks before the last chunk](src/backends/vulkan/predictor.blood) only need to populate its key/value cache. The GPU gathers and normalizes the predictor inputs and skips the attention result and feed-forward layer. The final chunk runs the full predictor when a draft is needed.

The native Blood kernels draw on [FlashInfer’s shared KV tiling](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/prefill.cuh) and [Triton’s workgroup ordering for cache reuse](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html). Blood generates SPIR-V directly and has no runtime dependency on either library.

With multiple slots, the GPU scheduler allows up to 2 ms for simultaneous requests to arrive. It batches up to four compatible requests, keeps their caches and sampling parameters separate, and skips clients waiting for a socket write. Greedy and sampled requests form separate groups. If the combined recurrent state exceeds the device storage buffer range, the scheduler interleaves individual requests. On the paged path, prompts longer than one quarter of the window use the whole attention workspace for prefill and can batch again during decode.

Each slot has its own FP32 key/value cache. For windows above 8,192 tokens, GPUs supporting `VK_KHR_buffer_device_address` allocate [4,096-token pages](src/backends/vulkan/cache.blood) as needed. A slot retains its allocated pages for later requests. Smaller windows and devices without this extension reserve the whole KV cache up front. On those devices each layer’s cache must fit in one storage buffer.

Each GPU slot also holds four banks of DeltaNet state for draft verification. A rejected draft rolls back to the last accepted state. Prompt reuse keeps the existing keys and values in place and saves one separate FP32 checkpoint of the recurrent state and convolution history. The CPU grows its key/value vectors on demand and truncates them to the matching checkpoint.

For Qwen3.5-4B with MTP, allow 72 KiB per allocated KV token (288 MiB per page or 18 GiB for a full 262,144-token slot), 201 MiB for verification and 50.25 MiB for the prompt checkpoint per GPU slot. At 8,192 tokens this is about 827 MiB per slot, or 777 MiB with `--no-prefix-cache`, in addition to weights and shared workspace. Matching uses four bytes per saved token ID on the host.

If other Vulkan drivers print discovery errors, select the NVIDIA driver explicitly. On the tested GB10 the command is

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json ./bloody-tokens --device gpu
```

## Source layout

[src/main.blood](src/main.blood) parses the CLI and starts the selected backend. All source files share the `bloody_tokens` namespace. Tests live beside the code they cover in `*_tests.blood` files.

| Directory | Responsibility |
| --- | --- |
| [src/cli](src/cli) | Terminal input, conversation history, commands and streamed text |
| [src/api](src/api) | HTTP routes, Responses request parsing, [generation](src/api/generation.blood), [request batching](src/api/batch.blood), JSON and SSE output |
| [src/tokenizer](src/tokenizer) | Vocabulary loading, Unicode normalization and byte-pair encoding |
| [src/model](src/model) | Checkpoint configuration, safetensors loading, shared decoder blocks and per-request state |
| [src/model/qwen](src/model/qwen) | Qwen3 and Qwen3.5 configuration, tensor mapping, prompt templates and multi-token prediction |
| [src/backends](src/backends) | The shared [Backend service](src/backends/backend.blood) and tensor helpers |
| [src/backends/cpu](src/backends/cpu) | CPU execution, SIMD kernels and sampling |
| [src/backends/vulkan](src/backends/vulkan) | Vulkan bindings, device memory, command recording and [SPIR-V shader generation](src/backends/vulkan/shaders) |

## Extending the decoder

1. Add a directory under `src/model/` for the new architecture. Register its `model_type` and prompt renderer in [model/config.blood](src/model/config.blood). Use [Qwen’s config reader](src/model/qwen/config.blood) as an example of how to translate checkpoint fields into attention shapes and a layer schedule.
2. Register the loader in [model/weights.blood](src/model/weights.blood). Reuse the [safetensors reader](src/model/safetensors.blood) and map checkpoint tensors to [decoder blocks](src/model/decoder.blood) as in [Qwen’s loader](src/model/qwen/weights.blood). Each block applies normalization, an input projection, an operation and an output projection before adding the residual.
3. Compose existing operations where possible. For a new operation, implement it in [CPU execution](src/backends/cpu/execute.blood) and the [Vulkan command plan](src/backends/vulkan/plan.blood). The CPU and shader directories use matching filenames for `matvec`, `gqa`, `delta` and `sampling`.

## Measured on an NVIDIA GB10

### Follow-up turns

The release build served the official Qwen3.5-4B BF16 checkpoint with `--serve 0 --device gpu --context 8192 --parallel 1 --mtp-steps 3`. Each comparison toggled only `--no-prefix-cache`. The client sent three-turn conversations, appending each actual answer before asking the next question. Each turn requested up to eight greedy tokens over streaming HTTP.

Times are medians of the second and third turns across three conversations after warmup, six samples per row per mode. First text is the first nonempty text delta. Total time ends at the terminal response event. All 45 measured replies, including first turns, matched byte for byte between modes.

| First input | First text, reuse off | First text, reuse on | Speedup | Total, reuse off | Total, reuse on |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 tokens | 64 ms | 48 ms | 1.3× | 207 ms | 189 ms |
| 1,024 tokens | 292 ms | 78 ms | 3.7× | 438 ms | 223 ms |
| 4,096 tokens | 1,076 ms | 121 ms | 8.9× | 1,230 ms | 282 ms |
| 4,997 tokens of source and instructions | 1,255 ms | 69 ms | 18.3× | 1,453 ms | 250 ms |
| 7,936 tokens | 2,112 ms | 80 ms | 26.4× | 2,300 ms | 248 ms |

The repeated-word prompt described below was followed by “Continue the story with one more sentence.” and “What is the main topic of this story? Answer briefly.” The source prompt included the generation, batching and HTTP server code. Follow-ups asked about draft selection and socket writes. The 4,096-token case crossed a 1,024-token boundary, so the second turn had two passes to preserve the original arithmetic. The 7,936-token case reused 7,920 and 7,952 tokens and needed one pass per follow-up. Its initial cold prompt took 2,060 ms with reuse off and 2,066 ms with it on.

For a storage comparison, the first 1,024 tokens of a documentation prompt occupied 72 MiB of FP32 keys and values across the eight attention layers and the predictor. Lossless Zstandard level 1 produced 67.0 MiB. Separating the exponent bytes first produced 60.8 MiB. These were offline round-trip tests. Reusing the live buffers costs no additional KV storage or decompression. [SealKV](https://arxiv.org/abs/2612.02036) uses low-bit quantization and measures model quality, so it cannot guarantee bit-exact recovery.

A separate full-window check used the official 4B model, a single GPU slot and the repeated-word prompt below. With 262,140 input tokens and no explicit output cap, the server generated four tokens and reached exactly 262,144 total. Repeating the request reused 262,128 input tokens and produced the same reply. These two requests took 131.4 s and 0.77 s end to end. This was a single check of the context boundary.

### Time to first text

These measurements use the official Qwen3.5-4B BF16 checkpoint, an 8,192-token context and a single streaming client over loopback. Blood ran with `--serve 0 --device gpu --context 8192 --parallel 4 --mtp-steps 3`. Each entry is the median of three warm requests, timed from sending the request to receiving the first nonempty text delta. Each request asked for eight greedy tokens with thinking disabled and no cross-request prefix reuse. Use `--no-prefix-cache` to repeat this comparison.

The synthetic prompt starts with `Read these words.`, repeats ` blue` on the second line and ends with `Write a story about puppies.` on the third. The chat template and fixed text take 24 tokens. The code prompts ask the model to explain speculative decoding and include excerpts from this server’s [API source](src/api). Input counts include the chat template.

#### Earlier Blood builds without SGLang loaded

This earlier comparison measured the introduction of tiled attention, block DeltaNet, fused SwiGLU and the predictor prefill shortcut. Both builds used the same shared-memory GEMM planner.

| Input tokens | Prompt | Before | After | Less time waiting |
| ---: | --- | ---: | ---: | ---: |
| 256 | Repeated word | 85 ms | 71 ms | 16.6% |
| 512 | Repeated word | 158 ms | 123 ms | 22.3% |
| 1,024 | Repeated word | 316 ms | 239 ms | 24.3% |
| 2,048 | Repeated word | 703 ms | 482 ms | 31.4% |
| 4,096 | Repeated word | 1,621 ms | 992 ms | 38.8% |
| 8,128 | Repeated word | 4,038 ms | 2,150 ms | 46.7% |
| 4,032 | Source code | 1,605 ms | 988 ms | 38.5% |
| 8,064 | Source code | 4,003 ms | 2,125 ms | 46.9% |

The two builds produced identical eight-token replies on both code prompts and at eight of nine synthetic lengths tested, including 64, 128 and 768 tokens. They chose different story openings at 4,096 tokens. With the same 4,096-token prompt and a 128-token reply, median end-to-end time fell from 5.99 s to 4.74 s. Generated text and draft acceptance can affect this second measurement.

#### Blood and SGLang on the same GPU

This run kept both Blood builds and SGLang resident on one NVIDIA GB10. The client sent requests one at a time and rotated the engine order for each trial. Both Blood builds ran with `--context 8192 --no-prefix-cache --parallel 4 --mtp-steps 3`. The baseline is commit `ae35a8d`. The new build shares KV tiles between query heads and packs normalized activations directly for matrix multiplication.

Blood used `/v1/responses`. SGLang 1.0.1+g9aa213f253d3 used `/generate` with the same rendered prompt, BF16, an 8,192-token window, four slots, three NEXTN steps, top-k 1, four draft tokens and the radix cache disabled. The client checked the token counts and zero cache hits on every request. Times are medians of three warm trials after a warmup for each prompt. GPU clocks were free to vary. Compare builds within this run.

| Input tokens | Prompt | Blood before | Blood now | SGLang | Blood time saved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Repeated word | 62 ms | 61 ms | 98 ms | 1.8% |
| 512 | Repeated word | 85 ms | 80 ms | 113 ms | 5.7% |
| 1,024 | Repeated word | 160 ms | 151 ms | 171 ms | 5.3% |
| 2,048 | Repeated word | 322 ms | 302 ms | 320 ms | 6.0% |
| 4,096 | Repeated word | 651 ms | 601 ms | 621 ms | 7.8% |
| 8,128 | Repeated word | 1,455 ms | 1,252 ms | 1,180 ms | 13.9% |
| 4,032 | Source code | 691 ms | 605 ms | 615 ms | 12.4% |
| 8,064 | Source code | 1,486 ms | 1,243 ms | 1,170 ms | 16.4% |

Blood reached first text sooner at all tested lengths through 4,096 tokens. At about 8K, Blood took 6.1% longer than SGLang on the repeated word and 6.2% longer on code. The Blood builds returned identical eight-token replies on every trial. A separate comparison of every FP32 hidden state from the two builds matched bit for bit at 129, 256, 513, 1,024, 1,025, 4,096 and 8,128 tokens.

<details>
<summary>Earlier decode, batching and GEMM measurements</summary>

Both engines loaded the same official Qwen3.5-4B BF16 checkpoint with an 8,192-token context, four request slots and greedy decoding. The comparison uses a warm Blood release build with `--serve 0 --device gpu --context 8192 --parallel 4` and earlier SGLang 1.0.1+g9aa213f253d3 measurements on the same machine. Both allow three draft steps on a single request. Blood uses one step for batched requests. The first column of results is from an earlier Blood release that used one step throughout.

| Workload | Earlier Blood, one draft | Blood | SGLang |
| --- | ---: | ---: | ---: |
| Single-stream decode, tokens/s | 38.5 | 51.8 | 43.9 |
| Four concurrent streams, total tokens/s | 35.4 | 135.4 | 133.5 |
| First text, 18–25 input tokens | 141 ms | 48 ms | 115 ms |
| First text, 1,024 input tokens | 2,996 ms | 316 ms | 164 ms |

The client streamed over loopback using Blood’s Responses endpoint and SGLang’s native generate endpoint with the same rendered prompts. Each engine ran three trials per workload with no cross-request prompt cache. Single-stream decode pools the tokens after the first text delta and divides by their total generation time. The other rows report medians. Four-stream throughput includes prompt processing and runs from the first request until all four finish. It covers four 64-token replies per trial.

Single-stream results varied with draft acceptance. Each prompt requested 128 tokens.

| Prompt | Blood tokens/s |
| --- | ---: |
| `Write a story about puppies.` | 41.1 |
| `Write a python program to generate all permutations. Explain.` | 52.0 |
| `Count from 1 to 200 separated by commas.` | 69.9 |

The concurrent trials add `Write a story about a trip to the moon.` The long prompt has three lines consisting of `Read these words.`, 1,000 repetitions of ` blue` and the first story prompt. It requests eight output tokens.

In earlier runs of the same single-stream workload, `--mtp-steps 1` reached 43.0 tokens/s and `--no-mtp` reached 26.4 tokens/s. All 24 measured replies matched across the three Blood configurations. Generated text can differ between engines. Earlier CPU measurements with 20 Arm cores ranged from 9.9 to 11.1 tokens/s on the short prompts.

### Earlier Vulkan matrix multiplication comparison

The last two builds differ only in matrix multiplication. The earlier baseline predates the prompt batching, attention and DeltaNet changes. Each entry is the median time to first text over three warm requests with the settings above. Repeat ` blue` once per input token beyond the 24 tokens in the rest of the prompt and chat template. Each request asked for eight output tokens. All 45 replies matched byte for byte between the two matrix implementations.

| Input tokens | 68e11ea | Previous GEMM | Shared-memory GEMM | Time saved vs previous GEMM |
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

Separate Vulkan timestamp measurements put the total time spent in matrix multiplication at 199.6 ms before and 172.0 ms after the change for 1,024 input tokens. The table includes all prompt processing and the first streamed text delta.

</details>

## Verification

```sh
make test
make check
make shaders
```

The regular tests run without weights. The optional `make shaders` target uses `spirv-val` from SPIRV-Tools to validate generated SPIR-V against Vulkan 1.1. It needs no GPU or weights.

To test inference with a local checkpoint, run

```sh
QWEN_TEST_MODEL=Qwen3.5-4B QWEN_TEST_DEVICE=gpu BLOOD_NO_VERDICT_CACHE=1 \
  blood test --release --timeout 180 --show-output -k 'official checkpoint inference'
```

Set `QWEN_TEST_MODEL` to the directory name under `models/` and `QWEN_TEST_DEVICE` to `cpu` or `gpu`. The test compares multilingual token IDs, next-token predictions and the final logit against float32 Transformers, then checks generation, seeded top-p sampling, ties and forced draft rejection. GPU tests also check causal masking across prompt widths, independent sampling, rollback after partial acceptance and slot reuse.

Prefix replay tests compare FP32 hidden states bit for bit with a fresh pass. They cover CPU state restoration, short and tiled GPU prompts, speculative writes after capture, simultaneous slots, a second checkpoint during replay and the following decode step.

On dense models with tiled prefill, every hidden state in a 513-token prompt and the following decode step must match exactly when split across solo and batched execution. The test also checks cosine similarity above 0.995 for each 64-token section against FP32 attention and sequential recurrence, including the final partial section and the next decode step. Where available, it compares the predictor cache shortcut with a full pass. Run `QWEN_TEST_FALLBACK=1 make smoke` to exercise subgroup kernels without cooperative matrices or shuffles.

The tokenizer uses the checkpoint's vocabulary, merge list, added tokens and non-thinking text template. The Unicode category and NFC tables in [unicode_data.blood](src/tokenizer/unicode_data.blood) are derived from [Unicode 16.0](https://www.unicode.org/Public/16.0.0/ucd/) under the [Unicode license](UNICODE-LICENSE.txt).
