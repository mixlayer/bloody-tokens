# SealKV on Vulkan

Use `--kv-cache sealkv4` to compress keys **and** values on the NVIDIA GPU. FP32 remains the default. The weights stay in the official checkpoint format. SealKV is lossy and can change the reply, including with greedy decoding.

```sh
make build
./bloody-tokens --kv-cache sealkv4
./bloody-tokens --kv-cache sealkv4 --serve 8080
```

The same option works with prefix reuse, multiple HTTP slots and verified MTP on models that support it. It requires Vulkan subgroup shuffles and 128- or 256-channel attention heads. Dense Qwen3 and Qwen3.5 models and [Qwen4 indexed attention](../QWEN4.md#sealkv) are supported. CPU inference uses FP32. No CUDA build, model conversion or external codebook is needed.

## Qwen3.5-4B on NVIDIA GB10

For a fresh 32,704-token prompt and a 64-token reply, SealKV saved **1,924 MiB** of GPU process memory and increased decode speed by **15.5%**. The first token took **1.08 s longer**. The complete response took 12.59 s with SealKV and 11.83 s with FP32. Prompt reuse brought the first token below 100 ms with SealKV.

| Input tokens | FP32 first token | SealKV first token | FP32 tok/s | SealKV tok/s | FP32 cached first token | SealKV cached first token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 960 | 231 ms | 250 ms | 33.98 | 35.93 | 47.5 ms | 46.6 ms |
| 8,128 | 1.926 s | 2.202 s | 30.98 | 32.24 | 59.5 ms | 58.9 ms |
| 32,704 | 9.404 s | 10.483 s | 25.94 | 29.97 | 104.6 ms | 97.7 ms |

A separate 32,704-token comparison with `--no-mtp` measured **17.97 tok/s with FP32** and **23.93 tok/s with SealKV** (+33.2%). This isolates decode from changes in draft acceptance. The [individual timings](sealkv-gb10.csv) include the first three paired trials after another model finished loading. Process memory was sampled only in the default MTP run.

### What the memory figures include

| Context used | FP32 cache | SealKV cache | FP32 process | SealKV process |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 288 MiB | 99.9 MiB | 10,620 MiB | 10,434 MiB |
| 8,192 | 576 MiB | 139.5 MiB | 10,908 MiB | 10,473 MiB |
| 32,768 | 2,304 MiB | 377.5 MiB | 12,636 MiB | 10,712 MiB |
| 262,144, projected | 18 GiB | 2.54 GiB | — | — |

Cache sizes come from the allocation layout for one slot at the checkpoint's default context limit. They include the eight full-attention layers and MTP, 4,096-token pages rounded up, page tables, the SealKV codebooks and dense buffers. A slot retains its high-water allocation. The process columns are per-PID readings from `nvidia-smi` after the first request at each size, including weights, DeltaNet state, driver allocations and shared prefill scratch. The full-window row is an estimate.

### How the timings were measured

The same release binary served both formats over loopback, with driver 580.196.07, a 262,144-token limit and one slot per process. The main comparison used the default three MTP steps. Both servers stayed loaded. After warmup the client alternated formats, with only one request in flight. Timings are medians of three trials.

Send a streaming `POST /v1/responses` with temperature zero. Construct the input by concatenating `Read these words.\n`, the string ` blue` repeated 936, 8,104 or 32,680 times, and `\nWrite a story about puppies.` The counts above include the chat template. Check that `usage.input_tokens_details.cached_tokens` is zero for each fresh request. Use a different unrelated prompt between trials to evict the previous prefix if needed.

Request 64 output tokens. Time to first token runs from request start to the first nonempty text delta. Decode rate is 63 divided by the seconds from that delta to the terminal event. Immediately repeat with a 16-token output limit to measure cached first-token latency. These repeats reused all but 16 input tokens and matched the beginning of the original reply within each format. Generated text differed across formats, so MTP acceptance can affect the comparison.

## Quality and tests

Using the [WikiText-2 raw test file pinned by SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/benchmarks/kld/datasets.json), the official Qwen3.5-4B checkpoint produced perplexity **4.6853 with FP32** and **4.6613 with SealKV**. The same token ranked first at **1,010 of 1,024 positions** (98.63%). This is a single excerpt. The small difference does not establish a quality improvement.

The test tokenizes the raw text without a chat template, prefills 8,192 tokens and feeds the next 1,024 true tokens one at a time. Each step scores the following token over the full vocabulary. This holds the history fixed even when the best prediction changes. The GPU codec test separately measured 0.00475 mean squared error on synthetic unit-variance noise with per-channel offsets.

```sh
make shaders
QWEN_TEST_DEVICE=gpu BLOOD_NO_VERDICT_CACHE=1 blood test --release --timeout 180 --show-output -k SealKV
QWEN_TEST_DEVICE=gpu QWEN_TEST_MODEL=Qwen4-35B-A3B BLOOD_NO_VERDICT_CACHE=1 blood test --release --timeout 300 --show-output -k 'SealKV checkpoint replay'
data=$(mktemp -d)
curl -fL https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip -o "$data/wiki.zip"
unzip -p "$data/wiki.zip" wikitext-2-raw/wiki.test.raw > "$data/wiki.test.raw"
echo "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08  $data/wiki.test.raw" | sha256sum -c -
SEALKV_CORPUS="$data/wiki.test.raw" BLOOD_NO_VERDICT_CACHE=1 blood test --release --timeout 300 --show-output -k teacher-forced
```

## Implementation

This is a native Blood implementation of [SealKV K4V4](https://arxiv.org/html/2612.02036v1) adapted to our SPIR-V generator. The [authors' reference](https://github.com/Dao-AILab/sealkv-kv-quant-inference/tree/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1) supplies the codec specification and a reference for checking the 1,024-entry table. The numerical search and storage layout are specific to this backend.

* The key and query kernels apply a signed, normalized Hadamard transform after RoPE. Values use the same basis. Each 256-channel head uses two independent 128-channel transforms. The output returns to the model's basis before gating.
* A 16-row block stores a 4-bit channel mean, scales and 4-bit residual codes. A two-pass Viterbi search in FP32 fits each circular row of codes using overlapping 10-bit windows. Including metadata and alignment, the packed region costs **4.40625 bits per scalar**.
* The first 128 tokens and most recent 225–256 tokens stay in BF16 during decode. The encoder advances in groups of 32. Separate prompt and reply buffers keep the last prefill chunk available across long replies and rejected drafts. Prefill only reads compressed blocks from before the current chunk, keeping the block mean causal.
* Decode reconstructs values directly in the attention kernel and shares them across query heads. Flash prefill reconstructs into the existing layer scratch buffer. The compressed format adds work during prefill and saves memory traffic during long-context decode.
