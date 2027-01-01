# vLLM Ascend for 310P

**English** · [简体中文](README.zh.md)

Community-driven vLLM-Ascend enhancements for Ascend 310P, focusing on extended model support, performance optimization and practical deployment.

This repository contains the 310P overlay. The default Docker image supplies both vLLM Ascend and vLLM. [versions.toml](versions.toml) records the image digests and both Git revisions. The default image needs no upstream checkout. For the [release image](docs/deployment.md#release), `prepare.sh` reuses verified local sources or fetches the pinned vLLM-Ascend archive directly from GitHub. For offline deployments, see [the pinned source download and directory layout](docs/deployment.md#release-source).

## Qwen4-35B-A3B W8A8 demo

The default setup runs one text request at a time on two 310P3 chips in one Atlas 300I Duo. It uses ACLGraph for target-model decode and MTP K=1, with prefix caching disabled.

[Docker setup and weights](docs/deployment.md) · [Performance and limitations](docs/performance.md) · [Source map](docs/architecture.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

| Deployment | Selection | Validation |
|---|---|---|
| x86-64, two chips | Dedicated TP2 with P96 by default | Inference and throughput measured on the default image |
| [Generic multi-chip](docs/deployment.md#multi-chip) | Set `QWEN4_TP` to `4`, `8` or `16`. TP counts chips. | Offline checks passed on both images. Hardware testing used only TP2 with `QWEN4_PATH=generic` |
| [ARM64](docs/deployment.md#主机架构) | Select the native image automatically and compare two clean builds on the target host. | [Huawei TaiShan 2280, dual 310P3](docs/taishan-2280-arm64.md) with an offline release snapshot. The original TP2 path reached 27.60 tok/s median decode on a 46-token prompt with 256 output tokens. |
| [nightly-releases-v0.34.0-310p](docs/deployment.md#release) | Run `export QWEN4_IMAGE=release` before preparation. Source setup is automatic | Generic TP2 on x86-64 with K=1, separate 64K and four-request runs. An earlier revision also tested K=3 |

### Quick start

From the repository root on Linux, select your image and TP settings in the same shell you will use for startup. `./scripts/prepare.sh --image-ref` only prints the native image reference. Follow the [deployment guide](docs/deployment.md) to obtain the image and weights, then run

```bash
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
./scripts/prepare.sh "$MODEL_DIR"
```

Preparation uses no NPU. After `Preparation passed`, confirm that all selected chips are idle and the host has enough free memory. Then start the service.

```bash
./scripts/serve.sh "$MODEL_DIR"
```

From the repository root in a second terminal, run `python3 scripts/smoke.py` and expect `OK: qwen4 answered 42`. The service listens on `http://127.0.0.1:8000`. See the [API examples and shutdown steps](docs/deployment.md#验证接口与停止).

Repeat preparation after upgrading. The generic path defaults to 9,216 tokens per request, 256 tokens per scheduling step and one sequence. [Configure context, prefill and concurrency](docs/deployment.md#scheduling) with environment variables. Multi-request batches run in eager mode. Optional [P101 kernels](docs/deployment.md#选择运行模式) require dedicated TP2 on the default image and additional CANN sources.

Both paths now [restore PLE lookup indices and prefetch small batches](docs/deployment.md#ple-indices) by default. The pinned W8A8 checkpoint lost precision in 34 of 35 integers. Each worker reconstructs and checks them at startup using the existing model configuration. No extra weights are needed. Outputs and first-request disk reads can change. To prefetch rows for long prompts as well, set `QWEN4_PLE_LOOKUP=window`. To disable prefetching while keeping exact indices, use `QWEN4_PLE_LOOKUP=mapped`. Use `QWEN4_PLE_INDICES=checkpoint QWEN4_PLE_LOOKUP=legacy` only to reproduce the previous lookup behavior.

The generic path defaults to MTP K=1. To try two draft tokens, prepend `QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2` to the serve command. [K=2 through 7](docs/deployment.md#解码模式) are experimental. Measure with your own prompts since extra drafts cost compute. You can [test inter-chip communication](docs/deployment.md#单独检查多芯通信) before loading the model.

The generic path also has experimental [expert parallelism](docs/deployment.md#generic-ep) and [prefix caching](docs/deployment.md#generic-prefix). Both are off by default. Leave EP off for accuracy comparisons. On two 310P3 chips we checked [prefix reuse](docs/performance.md#prefix-validation) with Eager, ACLGraph and ACLGraph with MTP K=1. EP defaults to `graph` and cannot run with MTP in this release.

To [accelerate the generic path](docs/deployment.md#generic-fast), run `QWEN4_GENERIC_FAST=1 ./scripts/serve.sh "$MODEL_DIR"`. This selects the generic path, keeps its default 9,216-token context and uses a 2,048-token prefill budget. Explicit settings take precedence. Two chips still use the dedicated path by default.

### Measurements and limitations

#### December 25 · Optional GDN tail fusion

Run `./scripts/prepare.sh "$MODEL_DIR"` again after upgrading. The HC kernel interface has changed. Both dedicated TP2 and the generic path support [`QWEN4_GDN_TAIL=1`](docs/deployment.md#gdn-tail). It defaults to off. See the [ARM64 comparison](docs/taishan-2280-arm64.md#常规算子对照) for the later TP2 measurements.

On two 310P3 chips at [`750a5cd57`](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/750a5cd5791ce5bd3f659d9a90a6af472f003266), enabling fusion reduced time to first token from 0.435 s to 0.349 s for a 103-token prompt and from 0.862 s to 0.463 s on average for four concurrent 52-token prompts. Outputs matched across all 103 request pairs on the two paths. Dedicated TP2 decode throughput was 0.57%–1.82% lower than in the previous public revision. [Full comparison and known accuracy issues](docs/performance.md#gdn-tail)

#### Earlier results

[December 23 paired results](docs/performance.md#generic-pipe) · [`7a86bc360`](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/7a86bc3605fd46c2f2a3122aed3ba73bbab13b7c) · [Public baseline](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/33df518625b80134be935a2998449b7623ea6ca5)

One Atlas 300I Duo with two 310P3 chips, x86-64, main image, target ACLGraph, MTP K=1, one stream and no prefix caching. Both generic runs used a 2,048-token prefill budget, a single sequence and a 64K context. The dedicated run kept the default P96 configuration.

| Path | Natural text decode | 8K fixed continuation decode | 64K retrieval TTFT |
|---|---:|---:|---:|
| Dedicated TP2, local run | 27.66 tokens/s | 29.96 tokens/s | 50.90 s |
| Generic TP2, public baseline | 24.91 tokens/s | 27.29 tokens/s | 111.53 s |
| Generic TP2, fast preset | 29.10 tokens/s | 32.27 tokens/s | 79.06 s |

The generic preset improved 8K decode throughput by 18.25% and reduced 64K TTFT by 29.12%. Token IDs, top-5 log probabilities and stop reasons matched the baseline for all 92 requests. The 16K and 64K answers contained all three codes in order with two extra spaces. The [256K result](docs/performance.md#generic-256k) comes from an earlier revision. This run did not cover ARM hardware or inference on four or more chips.

Use the chat template for questions. An 8K raw completion repeated its answer. Shutdown can still log `EngineDeadError`. Check that the devices have been released.

### Acknowledgements

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
