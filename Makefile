BLOOD ?= blood
DEVICE ?= gpu
MODEL ?= Qwen3.5-4B

.PHONY: build setup fetch test check smoke shaders

build: fetch
	$(BLOOD) build --release -o bloody-tokens

setup: build

fetch:
	$(BLOOD) pkg fetch

test: fetch
	$(BLOOD) test

check: fetch
	$(BLOOD) check
	$(BLOOD) lint

smoke: fetch
	QWEN_TEST_MODEL="$(MODEL)" QWEN_TEST_DEVICE=$(DEVICE) BLOOD_NO_VERDICT_CACHE=1 $(BLOOD) test --release --timeout 180 --show-output -k 'official checkpoint inference'

shaders: fetch
	@set -eu; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	BLOOD_SPIRV_DIR="$$dir" BLOOD_NO_VERDICT_CACHE=1 $(BLOOD) test -k 'Vulkan shader generation'; \
	for file in "$$dir"/*.spv; do spirv-val --target-env vulkan1.1 "$$file"; done
