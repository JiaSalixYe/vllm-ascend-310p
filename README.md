# vLLM Ascend for 310P

**English** · [简体中文](README.zh.md)

Community-driven vLLM-Ascend enhancements for Ascend 310P, focusing on extended model support, performance optimization and practical deployment.

This repository contains the 310P overlay. The default Docker image supplies both vLLM Ascend and vLLM. [versions.toml](versions.toml) records the image digests and both Git revisions. The default image needs no upstream checkout. The [release image option](docs/deployment.md#release) also requires pinned vLLM-Ascend sources.

## Qwen4-35B-A3B W8A8 demo

The default setup runs one text request at a time on two 310P3 chips in one Atlas 300I Duo. It uses ACLGraph for target-model decode and MTP K=1, with prefix caching disabled.

[Docker setup and weights](docs/deployment.md) · [Performance and limitations](docs/performance.md) · [Source map](docs/architecture.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

| Deployment | Selection | Validation |
|---|---|---|
| x86-64, two chips | Dedicated TP2 with P96 by default | Inference and throughput measured on the default image |
| [Generic multi-chip](docs/deployment.md#multi-chip) | Set `QWEN4_TP` to `4`, `8` or `16`. TP counts chips. | Offline checks passed on both images. Hardware testing used only TP2 with `QWEN4_PATH=generic` |
| [ARM64](docs/deployment.md#主机架构) | Native image selected automatically. Rebuild on the target host. | Experimental. Architecture selection and checks were simulated. No ARM hardware run yet |
| [nightly-releases-v0.34.0-310p](docs/deployment.md#release) | Run `export QWEN4_IMAGE=release` before preparation and supply pinned upstream sources | Build and preflight passed on x86-64. The two-chip inference regression predates the latest GDN fix |

### Quick start

From the repository root on Linux, select your image and TP settings in the same shell you will use for startup. `./scripts/prepare.sh --image-ref` only prints the native image reference. Follow the [deployment guide](docs/deployment.md) to obtain the image, weights and any required sources, then run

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

### Measurements and limitations

[45739bf89](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/45739bf892c5b35430fd98adebcd1b6a65257b9f) on the default image passed two separate tests on one Atlas 300I Duo using [generic TP2](docs/deployment.md#generic-tp2-test). Four simultaneous short requests matched their serial outputs token for token. A single 256K retrieval request returned all three codes in 49 min 56 s.

[5f5f355a3](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/5f5f355a344a1aff9170f05e544b822b69da0d83) on the default image, dedicated TP2, 16,128 input and 128 output tokens, median of three runs. Time to first token was 11.924 s. Estimated prefill was 1,352.56 tokens/s and decode was 33.974 tokens/s, down 0.25% and 0.18% from the previous public revision. All 1,920 output token IDs matched across both workloads. See [tested revisions, full results and accuracy checks](docs/performance.md).

Use the chat template for questions. An 8K raw completion repeated its answer. Shutdown can still log `EngineDeadError`. Check that the devices have been released.

### Acknowledgements

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
