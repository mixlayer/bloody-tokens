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

## Execution

The [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) selects 30 Gated DeltaNet layers and 10 indexed attention layers. Each layer mixes four residual streams, runs eight of 256 routed experts and gates a shared expert. On Vulkan, the router, expert projections, attention, token selection and sampling run on the GPU. During prompt processing, the GPU groups tokens by expert so cooperative matrix operations can reuse the weights. Decoding uses BF16 matrix-vector products with FP32 accumulation.

The loader maps the original shards, uploads one expert bank at a time and releases the associated source pages. The n-gram embedding table stays file-backed across 128 parts. Blood uses the current token and its two predecessors to gather 16 rows per position. Indexed attention scores completed groups of four tokens, keeps up to 512 groups and includes the incomplete tail. Each request has its own history.

This implementation covers text. Vision, tool calls, thinking mode and the separate Qwen4 multi-token predictor are outside this path. Qwen3.5 retains its existing predictor.

## Measurements on NVIDIA GB10

The release binary served one streaming request at a time over loopback with four slots, an 8,192-token context and greedy decoding. Times start when the client sends the request and end on the first text delta. They exclude loading the model, which took 56 seconds on the final server run. The initial implementation evaluated routed tokens with separate matrix-vector products. The optimized implementation groups prompt tokens by expert. Values are medians of three warm runs for the optimized path. The initial measurements used three runs at 43 tokens and one at each longer length.

| Input tokens | Initial first token | Grouped first token | Speedup |
| ---: | ---: | ---: | ---: |
| 43 | 0.604 s | 0.302 s | 2.0× |
| 481 | 4.207 s | 0.618 s | 6.8× |
| 2,112 | 16.700 s | 2.309 s | 7.2× |

The 43-token prompt asked for a gardening guide. Three warm 128-token responses decoded at a median of **29.3 tokens/s** on Vulkan, excluding the first token. The CPU with 20 threads decoded at **8.4–8.8 tokens/s** on two warm 64-token runs. The longer inputs repeated the word “garden” to exercise expert reuse. The 2,112-token case asked the model to recover a number placed at the beginning and returned the correct four digits. Repetition affects routing and cache reuse, so these times are workload-specific.

To reproduce the three inputs, use these strings in `input` with `stream` enabled and output limits of 128, 8 and 12 tokens respectively. The last two lines use string concatenation and repetition.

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
