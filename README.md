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
| [ARM64](docs/deployment.md#主机架构) | Select the native image automatically and compare two clean builds on the target host. | Release image tested in an ARM64 VM without NPUs. Inference on ARM hardware remains unverified |
| [nightly-releases-v0.34.0-310p](docs/deployment.md#release) | Run `export QWEN4_IMAGE=release` before preparation. Source setup is automatic | Tested K=3 with target and draft graph replay and four concurrent requests on generic TP2, x86-64 |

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

Both paths now [restore PLE lookup indices and prefetch small batches](docs/deployment.md#ple-indices) by default. The pinned W8A8 checkpoint lost precision in 34 of 35 integers. Each worker reconstructs and checks them at startup using the existing model configuration. No extra weights are needed. Outputs and first-request disk reads can change. To disable prefetching while keeping exact indices, use `QWEN4_PLE_LOOKUP=mapped`. Use `QWEN4_PLE_INDICES=checkpoint QWEN4_PLE_LOOKUP=legacy` only to reproduce the previous lookup behavior.

The generic path defaults to MTP K=1. To try two draft tokens, prepend `QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2` to the serve command. [K=2 through 7](docs/deployment.md#解码模式) are experimental. Measure with your own prompts since extra drafts cost compute. You can [test inter-chip communication](docs/deployment.md#单独检查多芯通信) before loading the model.

The generic path also has experimental [expert parallelism](docs/deployment.md#generic-ep) and [prefix caching](docs/deployment.md#generic-prefix). Both are off by default. Leave EP off for accuracy comparisons. Prefix reuse still needs hardware validation. EP defaults to `graph` and cannot run with MTP in this release.

### Measurements and limitations

[December 23 TP2 results](docs/performance.md#release-ab) · [Tested code `efad15660`](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/efad156609c9fb2e1ea464f21ed9c7effca61716)

On the default image with target ACLGraph, MTP K=1 and one stream, both paths returned identical token IDs and top-5 log probabilities across 92 requests. Both answered all 66 distinct integer questions correctly and retrieved all three codes at 16K and 64K, adding two spaces to the requested format.

| Path | Natural text decode | 8K fixed continuation decode | 64K retrieval TTFT |
|---|---:|---:|---:|
| Dedicated TP2 | 27.57 tokens/s | 30.10 tokens/s | 50.55 s |
| Generic TP2 | 24.76 tokens/s | 27.26 tokens/s | 114.44 s |

The 8K continuation showed lower MTP acceptance and a slower first request than the previous public version. See the [full comparison and test settings](docs/performance.md). This run stopped at 64K. The [256K result](docs/performance.md#generic-256k) comes from an earlier revision.

Use the chat template for questions. An 8K raw completion repeated its answer. Shutdown can still log `EngineDeadError`. Check that the devices have been released.

### Acknowledgements

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
