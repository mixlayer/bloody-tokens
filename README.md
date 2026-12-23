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

Each turn includes the conversation history in the prompt. The reply limit is 512 tokens or the remaining context, whichever is smaller. If a message leaves no room for a reply, chat keeps the previous history and asks you to shorten it or clear the conversation.

After each reply, the dim footer shows output count and decode speed, for example `└ 128 tok / 59.5 tok/s`. The rate excludes the first token and prompt processing. For a one-token reply it uses the full turn time. Set `NO_COLOR=1` to disable dimming. Redirected standard error gets plain `128 tok / 59.5 tok/s` lines.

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

The default is greedy decoding with thinking disabled. Positive `temperature` enables sampling with the top 20 tokens and optional `top_p`. The output limit defaults to 512 tokens or the remaining context, whichever is smaller. An explicit limit that exceeds the remaining context returns HTTP 400. Reaching the output limit produces an `incomplete` response with usage and reason `max_output_tokens`.

Images, audio, tools, structured output, reasoning mode, background requests and stored responses are outside this API subset. The HTTP request body limit is 1 MiB.

## Execution and configuration

- `--device gpu` selects an NVIDIA Vulkan 1.1 device with 32-lane arithmetic subgroups and sufficient storage buffer range for each matrix and cache. The 4B vocabulary head needs 1,271,398,400 bytes. The tiled kernels require matrix input widths divisible by 256, head dimensions divisible by 32 and rotary widths divisible by 64. Unsupported shapes fail at startup.
- `--device cpu --threads 20` uses SIMD and the Blood worker pool. The thread count is a maximum. The runtime pool can also be limited with `BLOOD_THREADS`.
- `--context 8192` sets the combined input and output budget, including chat history. Valid values range from 512 to the smaller of 262144 and the checkpoint’s position limit.
- `--parallel 1` reserves one request slot by default. Choose up to 32. Use `--parallel 4` to batch four concurrent GPU requests. Requests beyond the configured limit receive HTTP 503. Disconnecting releases the slot.
- `--mtp-steps 3` allows up to three draft tokens for a single greedy GPU request when the checkpoint includes a predictor. The main decoder verifies each proposed prefix in one pass. Use `--mtp-steps 1` for one draft. Concurrent batches and CPU requests use at most one. Positive temperature disables speculation.
- `--full-draft-head` uses the original BF16 vocabulary projection for proposals. By default the tiled GPU path also builds a shared INT8 copy of that projection at startup with one scale per 128 weights. It saves bandwidth on draft tokens and takes about 625 MiB for 4B. The main decoder always scores the full vocabulary with the original BF16 weights. `--no-mtp` skips both the predictor and the extra copy.
- `--serve PORT` starts the loopback HTTP server. Use `--serve 0` to choose an available port. The older `--port PORT` spelling is an alias.

Blood generates SPIR-V at startup. No external kernel collection is needed. Vulkan executes the projections, residuals, block normalization, SwiGLU, rotary embeddings, causal grouped-query attention, DeltaNet convolution and recurrence. GPU sampling performs greedy selection or top-20 reduction, temperature scaling, nucleus truncation and the random draw. Only the selected token IDs cross back from the sampler. The CPU handles HTTP, tokenization, embedding lookup, normalization at the vocabulary and predictor boundaries, and speculative scheduling.

On devices supporting 16×16×16 BF16 cooperative matrices with FP32 accumulation, Blood reorders the weights once and processes up to 1,024 prompt tokens per pass. Other supported NVIDIA devices use the subgroup kernels with up to 32 tokens. CPU prompt batches contain up to four tokens. BF16 rounding and the order of floating-point reductions can change close token decisions between backends or batch sizes.

With multiple slots, the GPU scheduler allows up to 2 ms for simultaneous requests to arrive. It batches up to four compatible requests, keeps their caches and sampling parameters separate, and skips clients waiting for a socket write. Greedy and sampled requests form separate groups. If a combined cache exceeds the device storage buffer range, the scheduler interleaves individual requests.

Each GPU slot reserves its own key/value cache and four banks of DeltaNet state. If the main decoder rejects a draft, it resumes from the last accepted state and overwrites the rejected cache entries. For 4B with the predictor enabled, allow about 201 MiB of recurrent storage plus 72 KiB per configured context token per slot. At 8,192 tokens that is about 777 MiB per slot, in addition to weights and shared workspace. The CPU grows its key/value cache on demand.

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

Both engines loaded the same official Qwen3.5-4B BF16 checkpoint with an 8,192-token context, four request slots and greedy decoding. The comparison uses a warm Blood release build with `--serve 8080 --device gpu --parallel 4` and earlier SGLang 1.0.1+g9aa213f253d3 measurements on the same machine. Both allow three draft steps on a single request. Blood uses one step for batched requests. The previous Blood release used one step throughout.

| Workload | Previous Blood | Blood | SGLang |
| --- | ---: | ---: | ---: |
| Single-stream decode, tokens/s | 38.5 | 51.7 | 43.9 |
| Four concurrent streams, total tokens/s | 35.4 | 133.4 | 133.5 |
| First text, 18–25 input tokens | 141 ms | 49 ms | 115 ms |
| First text, 1,024 input tokens | 2,996 ms | 415 ms | 164 ms |

The client streamed over loopback using Blood’s Responses endpoint and SGLang’s native generate endpoint with the same rendered prompts. Each engine ran three trials per workload with no cross-request prompt cache. Single-stream decode pools the tokens after the first text delta and divides by their total generation time. The other rows report medians. Four-stream throughput includes prompt processing and runs from the first request until all four finish. It covers four 64-token replies per trial.

Single-stream results varied with draft acceptance. Each prompt requested 128 tokens.

| Prompt | Blood tokens/s |
| --- | ---: |
| `Write a story about puppies.` | 40.9 |
| `Write a python program to generate all permutations. Explain.` | 51.2 |
| `Count from 1 to 200 separated by commas.` | 71.3 |

The concurrent trials add `Write a story about a trip to the moon.` The long prompt has three lines consisting of `Read these words.`, 1,000 repetitions of ` blue` and the first story prompt. It requests eight output tokens.

For the same single-stream workload, `--mtp-steps 1` reached 43.0 tokens/s and `--no-mtp` reached 26.4 tokens/s. All 24 measured replies matched across the three Blood configurations. Generated text can differ between engines. Longer prompts still take more time to reach the first token in Blood. Earlier CPU measurements with 20 Arm cores ranged from 9.9 to 11.1 tokens/s on the short prompts.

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

Set `QWEN_TEST_MODEL` to the directory name under `models/` and `QWEN_TEST_DEVICE` to `cpu` or `gpu`. The test compares multilingual token IDs, 26 next-token predictions and the final logit against float32 Transformers, then checks generation, seeded top-p sampling, ties and forced draft rejection. GPU tests also check causal masking across prompt widths, independent sampling, rollback after partial acceptance and slot reuse. Set `QWEN_TEST_FALLBACK=1` to exercise the subgroup path.

The tokenizer uses the checkpoint's vocabulary, merge list, added tokens and non-thinking text template. The Unicode category and NFC tables in [unicode_data.blood](src/tokenizer/unicode_data.blood) are derived from [Unicode 16.0](https://www.unicode.org/Public/16.0.0/ucd/) under the [Unicode license](UNICODE-LICENSE.txt).
