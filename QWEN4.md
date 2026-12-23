# Qwen4-35B-A3B text inference

Run the official [Qwen/Qwen4-35B-A3B checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) in terminal chat or through the local OpenAI Responses endpoint. Qwen3.5-4B remains the default. Use the [project prerequisites](README.md#quick-start) and run from the project root.

Place the checkpoint in `models/Qwen4-35B-A3B/` or pass its existing directory to `--model`. The 33 original safetensors shards occupy 105.8 GiB.

```sh
make build
./bloody-tokens --model models/Qwen4-35B-A3B
```

For CPU inference, add `--device cpu --threads 20`. For NVIDIA Vulkan, the default is `--device gpu`. On the GB10 with four 8,192-token slots the Vulkan process used about 67 GiB of device memory. Allow additional system memory for embeddings, file cache and loading. The CPU maps expert weights on demand, so the first request can be slower while pages are read from storage. Longer contexts and more simultaneous requests require additional cache space. The checkpoint specifies a shared window of 1,048,576 tokens including the reply. Use `--context 8192` to reproduce the window used below. The full window on Vulkan requires buffer device addresses, and filling it requires enough memory for all the KV pages.

## Responses API

Run the server in one terminal.

```sh
./bloody-tokens --model models/Qwen4-35B-A3B --serve 8080 --parallel 4
```

Send a request from another terminal. Add `"stream":true` to the JSON for server-sent events.

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","input":"What is 17+24? Give only the number.","max_output_tokens":8}'
```

The same [text request format](README.md#responses-api-server) works for multi-turn conversations. The [Qwen4 chat encoding](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py) uses reasoning effort off. Blood reads the official `tokenizer-compat` vocabulary and merges, then encodes message content separately from protocol delimiters. Literal control strings inside a message remain ordinary text. No checkpoint code is executed.

## Prompt reuse

Chat and the Responses API reuse matching prompt prefixes by default on CPU and Vulkan. Send the full history on each request. For example, repeat the request above on an idle server. The first response records the saved prefix in `usage.input_tokens_details.cache_write_tokens`. The second reports 28 of 37 input tokens in `cached_tokens` on CPU or 16 of 37 on Vulkan. The chat footer shows the same hit count. Use `--no-prefix-cache` to process the full prompt every time.

Each slot keeps one [rolling checkpoint](README.md#prefix-caching). Qwen4 saves the previous two token IDs, lexical convolution history and DeltaNet state at a complete index group. The matching KV rows and compressed keys stay in place. The extra recurrent and convolution state costs about 63 MiB per Vulkan slot.

## SealKV

On NVIDIA Vulkan devices with subgroup shuffles, use `--kv-cache sealkv4` in chat or server mode to reduce memory use for long conversations.

```sh
./bloody-tokens --model models/Qwen4-35B-A3B --device gpu --kv-cache sealkv4 --serve 8080
```

[SealKV](benchmarks/sealkv.md) compresses older attention keys and values to 4 bits. Qwen4 keeps the selection index in FP32, with one vector per four tokens. Each query looks up the selected token positions before reading the compressed rows or the protected BF16 rows. Prefix reuse stays enabled by default. Add `--no-prefix-cache` to turn off reuse while keeping compression.

Across all ten indexed attention layers, a 4,096-token page uses **27.03 MiB** with SealKV and **165 MiB** with FP32, including the selection index. These figures come from the allocation layout. They exclude the fixed buffers, weights, recurrent state and scratch space. SealKV is lossy and can change the generated text. The benchmarks below used the default `fp32` cache.

## Execution

The [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) selects 30 Gated DeltaNet layers and 10 indexed attention layers. Each layer mixes four residual streams, runs eight of 256 routed experts and gates a shared expert. On Vulkan, the router, expert projections, attention, token selection and sampling run on the GPU. During prompt processing, the GPU groups tokens by expert so cooperative matrix operations can reuse the weights. Decoding uses BF16 matrix-vector products with FP32 accumulation.

The loader maps the original shards, uploads one expert bank at a time and releases the associated source pages. The n-gram embedding table stays file-backed across 128 parts. Blood uses the current token and its two predecessors to gather 16 rows per position. Indexed attention scores completed groups of four tokens, keeps up to 512 groups and includes the incomplete tail. Each request has its own history.

This implementation covers text. Vision, tool calls, thinking mode and the separate Qwen4 multi-token predictor are outside this path. Qwen3.5 retains its existing predictor.

## Measurements on NVIDIA GB10

### Prefix caching

For a code review that started with 5,177 input tokens, the client received the first text of the follow-up in **421 ms** with caching and **5,897 ms** without it. Both runs produced the same eight tokens. The first request had no matching prefix. Across all six workloads, median time to first text on that initial request differed by at most 0.5% between modes.

The same release binary ran with `--model models/Qwen4-35B-A3B --device gpu --serve 0 --parallel 1 --context 8192`. The second run added `--no-prefix-cache`. A single loopback client sent a fresh prompt, repeated it exactly, then asked two follow-up questions. Each follow-up included the full conversation with the model's actual replies. Each request used streaming, temperature zero and up to eight output tokens.

These are medians of three trials per workload after warmup. The [individual timings](benchmarks/qwen4-prefix-gb10.csv) include cache counts and end-to-end latency for both GPU and CPU runs. Times run from sending the request to receiving the first nonempty text delta. Speedups use the unrounded medians. The last three columns measure the first follow-up, which adds a question to the original conversation.

| First input | Repeat off | Repeat on | Speedup | Follow-up off | Follow-up on | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 tokens, garden guide | 267 ms | 143 ms | 1.9× | 326 ms | 326 ms | 1.0× |
| 481 tokens, repeated word | 556 ms | 176 ms | 3.2× | 625 ms | 291 ms | 2.1× |
| 1,024 tokens, repeated word | 884 ms | 177 ms | 5.0× | 1,137 ms | 428 ms | 2.7× |
| 2,112 tokens, number recall | 2,026 ms | 267 ms | 7.6× | 2,075 ms | 313 ms | 6.6× |
| 5,177 tokens, source code | 5,841 ms | 363 ms | 16.1× | 5,897 ms | 421 ms | 14.0× |
| 7,936 tokens, number recall | 6,980 ms | 169 ms | 41.2× | 7,040 ms | 252 ms | 27.9× |

In the longest conversation, the first follow-up reused 7,920 of 7,960 input tokens. Its median time to the terminal response event fell from 7,195 ms to 404 ms. The next turn reused 7,952 of 7,988 tokens and finished in 402 ms with caching and 7,244 ms without it.

The 43-token prompt reused 32 tokens on an exact repeat. Its first follow-up grew to 68 tokens and switched GPU kernels at the 64-token threshold, so the server recomputed the full prompt. The next turn reused 48 tokens.

All 72 measured GPU replies matched byte for byte between modes. The client checked the token counts and confirmed zero cache reads and writes with caching disabled. The host was shared. Trials with detected GPU contention were rerun. One uncached first request for source code took 8.95 seconds and remains in the sample.

The 43-, 481- and 2,112-token inputs are listed below. The 1,024-token prompt repeated ` garden` 993 times. The 7,936-token prompt used the number 8639 and 7,884 repetitions. The code review included [generation](src/api/generation.blood), [batching](src/api/batch.blood) and [HTTP serving](src/api/server.blood), then asked about speculative drafts and pending socket writes. These short replies emphasize prompt processing. Longer replies spend more time generating new tokens.

#### CPU prefix caching

The same client ran two smaller workloads with `--device cpu --threads 20`, starting with caching disabled. Times below are medians to first text over three trials after warmup. All 24 paired replies matched. The arithmetic request above reused 28 tokens on repeat. The other input repeated ` garden` 97 times and reused 120 tokens.

| First input | Repeat off | Repeat on | Speedup | Follow-up off | Follow-up on | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 tokens, arithmetic | 2,948 ms | 732 ms | 4.0× | 4,712 ms | 2,490 ms | 1.9× |
| 128 tokens, repeated word | 10,087 ms | 646 ms | 15.6× | 12,777 ms | 3,425 ms | 3.7× |

### Grouped experts

The release binary served one streaming request at a time over loopback with four slots, an 8,192-token context and greedy decoding. Times start when the client sends the request and end on the first text delta. They exclude loading the model, which took 56 seconds on the final server run. The initial implementation evaluated routed tokens with separate matrix-vector products. The optimized implementation groups prompt tokens by expert. Values are medians of three warm runs for the optimized path. The initial measurements used three runs at 43 tokens and one at each longer length.

| Input tokens | Initial first token | Grouped first token | Speedup |
| ---: | ---: | ---: | ---: |
| 43 | 0.604 s | 0.302 s | 2.0× |
| 481 | 4.207 s | 0.618 s | 6.8× |
| 2,112 | 16.700 s | 2.309 s | 7.2× |

The 43-token prompt asked for a gardening guide. Three warm 128-token responses decoded at a median of **29.3 tokens/s** on Vulkan, excluding the first token. The CPU with 20 threads decoded at **8.4–8.8 tokens/s** on two warm 64-token runs. The longer inputs repeated the word “garden” to exercise expert reuse. The 2,112-token case asked the model to recover a number placed at the beginning and returned the correct four digits. Repetition affects routing and cache reuse, so these times are workload-specific.

To reproduce the full-prefill measurements, start the server with `--no-prefix-cache`. Use these strings in `input` with `stream` enabled and output limits of 128, 8 and 12 tokens respectively. The last two lines use string concatenation and repetition.

```text
"Write an extensive guide to gardening for beginners. Cover soil, watering, seasons, and common mistakes."
"Read this text." + " garden" * 450 + " What word repeats?"
"Memorize the number 5723. Ignore the following repeated words." + " garden" * 2060 + "\nWhat is the number? Answer with only the number."
```

## Verification

```sh
make test
make shaders
make smoke MODEL=Qwen4-35B-A3B DEVICE=gpu
QWEN_TEST_FALLBACK=1 make smoke MODEL=Qwen4-35B-A3B DEVICE=gpu
make smoke MODEL=Qwen4-35B-A3B DEVICE=cpu
```

The [checkpoint test](src/model/checkpoint_tests.blood) compares the 37 prompt token IDs and all 37 single-step predictions with a float32 Transformers 5.27.1 reference using the original BF16 weights. It also checks the final logit, seeded sampling, batched prefill, generation and GPU slot isolation. In this prompt two experts near the selection boundary differ by about 0.0000024 in a late layer. FP32 reduction order can change the selection and final logit. The test allows a 0.25 logit difference and requires exact predicted IDs. On other prompts BF16 rounding during cooperative matrix operations can also change which experts or tokens win close comparisons.
