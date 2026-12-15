# vLLM Ascend for 310P

**English** · [简体中文](README.zh.md)

Community-driven vLLM-Ascend enhancements for Ascend 310P, focusing on extended model support, performance optimization and practical deployment.

This repository contains the 310P overlay. The pinned Docker image supplies both vLLM Ascend and vLLM. [versions.toml](versions.toml) records the image digests and both Git revisions. No separate upstream checkout or installation is needed.

## Qwen4-35B-A3B W8A8 demo

Run one text request at a time on two 310P3 chips in an Atlas 300I Duo. This branch uses TP2, MTP K=1 and private cache pages with prefix caching disabled.

[Docker setup and weights](docs/deployment.md) · [Performance and limitations](docs/performance.md) · [Source map](docs/architecture.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

### Quick start

Obtain the pinned image and checkpoint as described in the [deployment guide](docs/deployment.md) (Chinese). From the repository root, run

```bash
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
./scripts/prepare.sh "$MODEL_DIR"
```

Preparation uses no NPU. Only after `Preparation passed`, with both chips idle and enough free RAM, start the service separately.

```bash
./scripts/serve.sh "$MODEL_DIR"
```

From the repository root in a second terminal, run `python3 scripts/smoke.py` and expect `OK: qwen4 answered 42`. The service listens on `http://127.0.0.1:8000`. Try the [API examples](docs/deployment.md#验证接口与停止) or run `python3 scripts/benchmark.py` for a single-request measurement.

Run preparation again after upgrading. **P96** is the default and includes GDN tail and MoE routing fixes. See [run modes](docs/deployment.md#选择运行模式) for the control and the optional P101 kernels. P101 requires additional CANN sources and has only been tested up to 64K in development.

**Validation**　All 34 numerical comparisons matched in the P96 development run. Strict answer scores were 4/14 with natural stopping and 14/14 with explicit numeric formatting. Shutdown errors remain unresolved. This packaged revision has only undergone [offline checks](docs/performance.md).

### Acknowledgements

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
