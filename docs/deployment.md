# 在昇腾 310P 上部署 Qwen4-35B-A3B W8A8

本指南适用于 `demo-qwen4-35b-a3b-w8a8` 分支。Docker 服务默认一次处理一个文本请求，使用指定的专家 W8A8 权重和 FP16 计算。一张 Atlas 300I Duo 有两颗 310P3，默认以 TP2 运行。不要混用原始 FP16 或其他量化权重。

[1 环境](#版本和容量) · [2 代码](#获取代码) · [3 镜像](#获取基础镜像) · [手动下载 vLLM-Ascend](#release-source) · [4 权重](#下载模型) · [5 准备](#编译与离线检查) · [6 启动](#启动服务) · [7 验收](#验证接口与停止)

**先确认镜像可用，再下载约 79 GiB 权重。** 已有镜像和权重的用户可以从[编译与离线检查](#编译与离线检查)开始。升级后请重新构建。

| 你的环境 | 准备前的选择 |
|---|---|
| x86-64，一张双芯卡 | 使用默认镜像和专用 TP2，无需设置额外变量。另有[通用路径实测配置](#generic-tp2-test) |
| 只能取得 [nightly-releases-v0.34.0-310p](#release) | 在同一终端导出 `QWEN4_IMAGE=release`，首次准备时自动获取源码，也可以[手动下载](#release-source)。默认 MTP K=1，多步草稿请选[通用路径](#multi-chip) |
| [ARM64](#主机架构) | 用相同命令在目标机选择原生镜像并编译。另见[华为 TaiShan 2280 上的双芯 TP2 实测与离线部署差异](taishan-2280-arm64.md) |
| [通用路径加速](#generic-fast) | 按原步骤准备，启动前设置 `QWEN4_GENERIC_FAST=1`，可按需覆盖分块和并发。 |
| [单机 4、8 或 16 芯](#multi-chip) | 例如四芯执行 `export QWEN4_TP=4`，保持 `QWEN4_PREFILL` 未设置。通用路径仅在双芯上跑过推理 |

架构、镜像、芯片数分别选择。ARM64 和多芯通用路径均为实验性适配。启动前先通过离线检查，启动后再从宿主机[验证接口](#验证接口与停止)。实测范围和已知限制见[验证记录](performance.md)。

### 从上一版升级

先停掉自己启动的旧服务，确认工作目录没有待处理的本地改动。沿用原有镜像和权重，在仓库根目录打开新终端，设置 `MODEL_DIR`，按需设置 `QWEN4_IMAGE=release`。以下命令适用于已检出本分支的用户。

```bash
git pull --ff-only
./scripts/prepare.sh "$MODEL_DIR"
./scripts/serve.sh "$MODEL_DIR" --check
```

本版新增 `hc/steady.o`。两套镜像共用相同的产物校验流程，专用 TP2 升级时也需重新执行准备脚本。缺少这个文件时请重新构建，不要创建空文件或跳过校验。

先按[原有芯片数和调度配置](#scheduling)启动，保留默认 K=1、关闭 EP 和前缀缓存，核对[新的 PLE 索引](#ple-indices)和[问答结果](#验证接口与停止)。确认这组配置可用后，再单独改变一项。旧版输出可能随索引修复而变化。

| 想测试的功能 | 启动时设置 | 注意事项 |
|---|---|---|
| [通用路径加速](#generic-fast) | `QWEN4_GENERIC_FAST=1` | 默认 K=1、2,048 分块。双芯也会走通用路径。 |
| [多步 MTP](#解码模式) | `QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2` | K=2～7 均为实验选项。增加 K 不一定加速。 |
| [专家并行](#generic-ep) | `QWEN4_EP=1 QWEN4_MODE=graph` | 不设置 `QWEN4_MTP_*`。EP 与 MTP 暂不可同时使用。 |
| [前缀缓存](#generic-prefix) | `QWEN4_PREFIX_CACHING=1 QWEN4_MODE=eager` | 先验证相同前缀命中与不同请求隔离。 |
| [通信诊断](#单独检查多芯通信) | 停服后执行 `./scripts/bench_hccl.sh 0,1` | 设备号按实际情况替换，只在设备空闲时执行。 |

## 版本和容量

| 组件 | 复现环境 |
|---|---|
| 加速卡 | 一张 Atlas 300I Duo，2 × 310P3。实测 Device 0、1 的 Memory-Usage 总量分别为 44229、43741 MB。默认使用这两个设备 |
| CPU 与系统 | AMD Ryzen 7 9700X，8 核 16 线程，x86_64，Ubuntu 22.04.5 LTS，内核 6.8.0-149-generic |
| 宿主资源 | 系统可见约 30 GiB RAM。启动前建议至少 22 GiB 可用，优先使用 64 GiB 主机和本地 SSD。建议为镜像、权重和临时文件预留 150 GiB，离线归档另算 |
| 驱动与固件 | 驱动和 npu-smi 26.1.1，固件 9.0.0.9.220 |
| Docker | 客户端与服务端 29.1.3，overlayfs，containerd 镜像存储。实测已注册 runc 和 ascend。部署记录使用 Ascend Docker Runtime 26.2.0 安装包，未独立读取运行时二进制版本 |
| 宿主工具 | Bash、Git、GNU coreutils、tar、Python 3.10.12。release 首次自动获取源码还需 `ip`（iproute2）和系统 CA 证书。使用下载 CLI 还需要 venv 和 pip |
| 容器 | Linux amd64，Ubuntu 22.04.5 LTS，CANN 9.3.0.P253，Python 3.12.13 |
| 容器内 Python 包 | torch 2.13.0+cpu，torch-npu 2.13.0.post1，transformers 5.19.0 |
| vLLM | 0.34.0+empty，提交 [62d4bc3c](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)，另应用 [MTP 补丁](../patches/qwen4-mtp.patch) |
| vLLM Ascend | 0.30.0.post2.dev288+g7cb14fdba，基线 [7cb14fdba](https://github.com/vllm-project/vllm-ascend/commit/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a) |

这是复现记录。其他 CPU、系统、驱动组合没有逐一验证。宿主机需要本地 Docker Engine 及访问权限，远程 Docker 上下文无法直接读取本地挂载目录。容器内的 torch 通过 torch-npu 使用设备，不要单独升级。

Docker 的 CPU 配额会按本机可用逻辑 CPU 数下调。服务最多用 8 核，编译、离线测试和 release 导入检查最多用 2 核，独立通信测试最多用 TP 加 1 核。脚本通过 `nproc` 读取可用核数，读取失败时按 1 核处理。这些是使用上限。调小配额不改变芯片数，也不会把模型算子转给 CPU。

1. 在 Ubuntu 上准备命令行工具。若缺少工具，可执行 `sudo apt-get install git python3 python3-venv python3-pip coreutils tar`。按 [Docker Engine 安装指南](https://docs.docker.com/engine/install/ubuntu/)准备 Docker。
2. 在[昇腾软件下载中心](https://www.hiascend.com/hardware/firmware-drivers/community)按实际板卡和系统选择配套驱动、固件。按厂商说明安装并完成所需重启。已正常运行的机器先核对版本。
3. 驱动就绪后安装 [Ascend Docker Runtime](https://gitcode.com/Ascend/mind-cluster/releases/tag/v26.2.0)，在本机 Docker 中注册 `ascend`。用同一个有 Docker 权限的用户完成后续步骤。

```bash
uname -rm
docker version
docker info --format '{{range $name, $_ := .Runtimes}}{{println $name}}{{end}}'
npu-smi info
cat /usr/local/Ascend/driver/version.info
free -h
df -h .
docker ps
```

确认主机为 Linux `x86_64` 或 `aarch64`，并检查 Docker 服务端版本、`runc` 和 `ascend`。识别芯片时看 **Device** 列，所选芯片的 Health 均应为 OK。检查 Docker 数据盘和模型目标盘各自余量。若设备映射不同，请先确认环境，不要照搬启动命令。

## 获取代码

在宿主机同一个 Bash 终端依次操作。每一步失败后先排查，避免使用之前构建的文件。所有下载均需确认实际出口直连，尤其是 Docker 守护进程和模型下载工具。

```bash
git clone --single-branch --branch demo-qwen4-35b-a3b-w8a8 https://github.com/JiaSalixYe/vllm-ascend-310p.git
cd vllm-ascend-310p
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
```

按需修改 `MODEL_DIR` 指向仓库外的独立模型盘。路径中不要含冒号。后续命令均从仓库根目录运行。

## 获取基础镜像

两条路线任选其一。默认使用原镜像。原摘要不可用时，参见 [release 镜像](#release)。下载前请确认实际下载进程能直连源站和 CDN。Docker daemon 有独立的网络与代理设置，无法确认直连时请使用离线导入。

### 主机架构

`./scripts/prepare.sh --image-ref` 根据当前主机的 CPU 架构和 `QWEN4_IMAGE`，从 [versions.toml](../versions.toml) 读取原生子清单摘要。这里只打印引用，无需联网或启动 Docker。脚本接受对应架构的子清单或固定的多架构索引，实际镜像的系统和架构也必须匹配。请勿设置指向其他架构的 Docker 默认平台或复制另一架构的构建目录。

| Linux 主机 | Docker 平台 | 验证范围 |
|---|---|---|
| x86_64 | linux/amd64 | 两种镜像已在本机断网构建、完成 CPU 测试和挂载预检。双芯推理结果见[验证记录](performance.md) |
| aarch64 | linux/arm64 | 实验性。QEMU 全系统模拟验证构建和挂载，另有 [TaiShan 2280 双 310P3 推理记录](taishan-2280-arm64.md)。 |

ARM64 主机需安装本机架构的驱动及 Ascend Docker Runtime。升级后请在目标机上重新运行 `./scripts/prepare.sh "$MODEL_DIR"`。脚本自动选择架构，release 的原生扩展与目标镜像中的原件核对。镜像仍须包含固定提交的源码和 310P 算子编译树。

- **ARM64 release** 导出源码与原生扩展时，构建容器的 `/out` 临时盘上限提高到 1 GiB，其他配置保持 64 MiB。
- **x86-64** 继续核对未改动目标的固定 SHA-256。只有 [重编清单](../scripts/internal/artifacts.py) 中的内核及对应 GDN 元数据的二进制摘要允许变化。
- **两种架构** 都在两个干净的断网容器中依次编译，检查 AiCore 文件格式和 GDN 元数据，逐文件比较两次摘要。一致后才切换构建目录。启动时按本机构建目录内的 `arm64-*` 或 `amd64-*` 清单与 `.build` 记录核对文件、镜像及源码。`hc_square` 参数和 `row80` 模式已更新，请先重新运行 `./scripts/prepare.sh "$MODEL_DIR"`，不要混用旧二进制或跨机复制记录。

本地记录能检测文件变化和编译结果不稳定，不能证明算子精度或防止产物和记录被同时篡改。请使用可信的源码与构建目录。在其他 ARM 实机部署时仍需验证本机驱动、设备通信和推理。

### 默认镜像

确认可直连 [Quay](https://quay.io/repository/ascend/vllm-ascend?tab=tags) 后按摘要拉取。历史镜像的公网留存状态未重新验证，浮动标签 `nightly-main-310p` 不能替代版本核验。

```bash
unset QWEN4_IMAGE
IMAGE=$(./scripts/prepare.sh --image-ref) &&
docker pull "$IMAGE" &&
./scripts/prepare.sh --image-only
```

若子清单不可用，也可以在目标机使用固定的多架构索引。Docker 应按本机架构选择子镜像。若两种方式都失败，参见下方 release 或离线导入。

```bash
IMAGE=quay.io/ascend/vllm-ascend@sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2
docker pull "$IMAGE" && ./scripts/prepare.sh --image-only
```

<a id="release"></a>
### 可选镜像 nightly-releases-v0.34.0-310p

nightly 标签会变动。请优先使用 `./scripts/prepare.sh --image-ref` 打印的本机镜像引用。已有镜像时，脚本按 [versions.toml](../versions.toml) 的顺序查找本地可用版本，核对架构、镜像摘要和镜像内的 Git 提交。每个版本都有自己的对应关系。下载或导入其他日期的同名标签可能无法匹配。

| 架构 | 子镜像摘要前缀 | 镜像内 vLLM-Ascend | 使用方式 |
|---|---|---|---|
| amd64 | `f5a9e108731e` | `7e13ee90c` | 原 x86-64 版本 |
| arm64 | `8d3b2aedfa9d` | `5ff8a733c` | ARM64 首选，2026-12-17 镜像 |
| arm64 | `8ee151e6aae1` | `7e13ee90c` | 兼容原有本地镜像。旧摘要在本次获取时返回 404，未复测此版 ARM64 镜像 |

这几组镜像都使用 vLLM `62d4bc3c7` 和外部 vLLM-Ascend `7cb14fdba` 的 Python 源码。外部源码用于补齐 Qwen4 依赖的模块，原生库和算子工具链仍取自本机镜像。已有 ARM64 构建会优先使用其记录的原镜像。换镜像后请重新运行准备命令。

本次直接从 Quay 获取的 amd64 镜像使用 Ubuntu 22.04.5、CANN Toolkit 9.3.0.P031 和 vLLM-Ascend 0.34.0rc2.dev165+g7e13ee90c。Python、torch、torch-npu、transformers 和 vLLM 版本同上表。仅提供基础内核，P101 仍需默认镜像。已有旧构建的用户升级后须重新准备，两个版本各自使用完整校验清单。

**验证范围**　x86-64 已完成离线构建。此前在 Atlas 300I Duo 上用此镜像分别跑过专用和通用 TP2 的 K=1 对照，详见[历史验证记录](performance.md)。

2026-12-22 在同一型号的 x86-64 双芯环境中用 `f5a9e108731e` 重测通用 TP2，K=3、上下文上限 3072、Prefill 分块 1024、最大并发 4，设置 `QWEN4_MTP_DRAFT=graph`、`QWEN4_MTP_QSA=batch`、`QWEN4_MTP_ROUTER=rowwise`、`QWEN4_GDN_ALIGN=tail` 和 `QWEN4_BATCH_MODE=stable`。单请求实际回放了目标和草稿图，多请求由 Eager 执行。9 条在窗口末尾结束的请求共 396 个输出 token，与默认镜像的 K=2 对照逐步 ID 和 Top5 对数概率相同。短题和长文两组四并发也均与各自串行结果一致。可用[精度脚本](../tests/accuracy/README.md)的 `mtp-tail`、`concurrent` 和 `mtp-overlap` 复核。这组结果只覆盖上述快照和用例。

**ARM64 无卡环境**　QEMU 虚拟机运行 Linux 5.15.0-208-generic、Docker 29.1.3、overlayfs 和 runc。首选 ARM64 镜像内为 CANN 9.3.0.P031、Python 3.12.13、torch 2.13.0+cpu、torch-npu 2.13.0.post1+dev20261216、transformers 5.19.0、vLLM 0.34.0+empty 和 vLLM-Ascend 0.34.0rc2.dev199+g5ff8a733c。

使用上述 ARM64 镜像从空构建目录执行 `prepare.sh --offline`，21 个权重分片、两轮独立编译、35 项 CPU 测试和 TP2/4/8/16 容器挂载检查通过。测试进程检测到转置矩阵乘法异常，自动关闭了 MKLDNN。TP2 的 CPU/Gloo 测试也通过。另用只缺少 `ascend/__init__.py` 的副本运行 `serve.sh --check`，重建后入口文件与固定源码逐字节相同，再次检查不会重复编译。这次虚拟机验证未接入 NPU。2026-12-31 的真实 ARM 主机使用了不同的 [release 快照](taishan-2280-arm64.md)。

以下是历史测试，当前版本已经禁止 EP 和 MTP 同时开启。2026-12-22 复用上述 ARM64 构建产物，加载覆盖清单 `953c166be915`，默认 TP2 和通用 TP2/4/8/16 的 `--check` 均通过。通用组同时设置 K=2、目标图、草稿图、EP、前缀缓存、最大长度 65536 和并发上限 4，检查了版本、文件完整性与容器内插件入口。另通过 72 项 CPU 测试、`--cache` 和 2、4、8、16 进程 Gloo 测试。虚拟机没有挂载 NPU，未在 ARM 上启动推理服务或验证 HCCL。

随后用覆盖清单 `b3408357186a` 跑了 73 项 CPU 测试，全部通过。通用 TP2 的 Eager 和通用 TP8 的组合配置也通过了 `--check`。在同一虚拟机里另用独立脚本读取指定 W8A8 分片，调用固定版 vLLM 的 PLE 整数生成和加载函数。启用 [`exact`](#ple-indices) 后，35 个查表参数与原始模型相同。这项检查没有加载整张嵌入表。

**已有镜像和权重时**，在仓库根目录执行 `export QWEN4_IMAGE=release`，清除之前设置的 `CANN_OPS_TRANSFORMER`，然后直接进行[准备](#编译与离线检查)。每次开新终端都要重新选择 release。无需手动创建 `__init__.py`。

**还没有镜像时**，按本机架构拉取并验证镜像。没有安装 Ascend 运行时的构建机可以跳过 `--image-only`，按下方离线说明准备源码后运行 `prepare.sh --offline`。

```bash
export QWEN4_IMAGE=release
unset CANN_OPS_TRANSFORMER
IMAGE=$(./scripts/prepare.sh --image-ref) && docker pull "$IMAGE" &&
./scripts/prepare.sh --image-only
```

#### release 源码如何准备

默认镜像（`QWEN4_IMAGE=main`）自带所需源码，可以直接去[下载模型](#下载模型)。使用 release 镜像时，能直连 GitHub 就选自动获取，需要提前下载或离线部署就选[手动准备](#release-source)。

**自动获取**　如果之前手动设置过其他源码目录，先执行 `unset VLLM_ASCEND_SRC`。运行 `./scripts/prepare.sh "$MODEL_DIR"` 时，脚本按以下顺序准备源码。

1. 设置了 `VLLM_ASCEND_SRC` 时，只检查这个路径。它应指向包含 `vllm_ascend/` 的上游仓库根目录，不能指向本补丁仓库。想恢复自动选择，先执行 `unset VLLM_ASCEND_SRC`。
2. 默认复用 `build/vllm-ascend-7cb14fdba/`。已有目录损坏或校验失败时，脚本会停止并保留原文件。将该目录移到别处备份后再运行准备命令。
3. 没有本地源码时，宿主机直连 `codeload.github.com` 获取 [versions.toml](../versions.toml) 指定提交的归档。只提取 `vllm_ascend/` 下构建需要的 Python 和 YAML 文件，按路径与内容校验 SHA-256，成功后才发布到上述目录。第二次准备会再次校验并复用。

自动下载仅适用于可确认直连的 Linux 主机，要求单一物理 IPv4 出口，不使用代理、不跟随重定向。遇到隧道、策略路由或无法确认出口时会停止。企业网络、虚拟机或无法直连的主机可使用下方离线方式。`--offline`、`--image-ref`、`--image-only`、单独构建与服务启动均不会下载源码。请保留已校验的源码，供缺文件时离线重建。

<a id="release-source"></a>
#### 手动下载 vLLM-Ascend 并检查目录

**x86-64 和 ARM64 都下载同一份源码。** 上表的 `7e13ee90c` 和 `5ff8a733c` 是镜像内置版本。手动下载时只用下表中的提交，版本与 [versions.toml 的 vllm-ascend 项](../versions.toml#L1-L3)一致。

| 要确认的内容 | 本版对应值 |
|---|---|
| 上游项目 | [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a) |
| 完整 Git 提交 | `7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a` |
| 下载链接 | [下载固定版本的 tar.gz 源码包](https://github.com/vllm-project/vllm-ascend/archive/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a.tar.gz) |
| 默认解压位置 | 本仓库根目录下的 `build/vllm-ascend-7cb14fdba/` |
| 解压后必须存在的入口 | `build/vllm-ascend-7cb14fdba/vllm_ascend/__init__.py` |

**1. 选择 release。** 在部署机上打开 Bash，进入本仓库根目录（能看到 `scripts/prepare.sh` 和 `versions.toml`）。下面的命令在同一个终端执行。

```bash
export QWEN4_IMAGE=release
unset CANN_OPS_TRANSFORMER VLLM_ASCEND_SRC
```

**2. 放置源码。** 以下两种方式选一种。

**方式 A · 下载压缩包，解压到默认位置。** 在能直连 GitHub 的机器上点击上表的下载链接。将压缩包放到部署机的 `$HOME/Downloads/`，也可以把 `ARCHIVE` 改成实际文件路径。压缩包存放位置不限，脚本读取的是解压后的目录。

```bash
ARCHIVE="$HOME/Downloads/vllm-ascend-7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a.tar.gz"
DEST="$PWD/build/vllm-ascend-7cb14fdba"
ls -lh "$ARCHIVE" &&
mkdir -p build &&
mkdir "$DEST" &&
tar -xzf "$ARCHIVE" --strip-components=1 -C "$DEST"
```

`--strip-components=1` 去掉压缩包最外面带完整提交号的文件夹。若 `mkdir` 提示目标已存在，命令会停止，不会覆盖已有文件。可直接做第 3 步检查。校验失败时，先备份并移走旧目录，再重新解压。

```text
vllm-ascend-310p/                         ← 当前工作目录
├── scripts/prepare.sh
├── vllm_ascend/                          ← 本项目的适配文件，保留原样
└── build/
    └── vllm-ascend-7cb14fdba/           ← 脚本默认查找的上游源码根目录
        └── vllm_ascend/
            └── __init__.py              ← 上游自带，不能手工创建空文件
```

**方式 B · 复用其他位置已有的同版本源码。** 将下面的示例路径改为实际的上游源码根目录。路径应停在 `vllm_ascend/` 的上一级。每次打开新终端都要重新设置这个变量。

```bash
export VLLM_ASCEND_SRC="$HOME/src/vllm-ascend-7cb14fdba"
```

**3. 先离线检查源码。** 两种方式都可运行下方命令。无需 Docker、模型或 NPU。检查会核对入口文件和所有构建所需的 Python、YAML 文件。

```bash
python3 -B scripts/internal/source.py --offline 7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a &&
echo "Source check passed"
```

成功时会打印实际使用的源码根目录和 `Source check passed`。如果提示 `Missing or empty`，先检查解压时是否多套了一层目录，或 `VLLM_ASCEND_SRC` 是否误指向本项目。若提示 `SHA256 mismatch`，请检查下载版本与本地改动，不要跳过校验。

**4. 继续部署。** 还没有权重就先[下载模型](#下载模型)。已有镜像和权重就直接[编译与检查](#编译与离线检查)。构建成功后脚本会生成 `build/qwen4-release/ascend/__init__.py`，无需向这个目录解压或复制源码。想恢复默认镜像时，执行 `unset QWEN4_IMAGE VLLM_ASCEND_SRC` 后重新准备。

### 离线导入

**离线备选**　国内暂未确认相同摘要的公共镜像。可从有授权且保留实测镜像的机器导出，归档和校验表放在仓库外。不同存储后端导入时可能丢失摘要，导入后必须通过预检。

```bash
# 在同架构的源机器上选好 main 或 release。若按索引拉取，改用实际 RepoDigest。
IMAGE=$(./scripts/prepare.sh --image-ref) &&
(cd "$HOME" && docker image save -o ascend-310p.tar "$IMAGE" &&
 sha256sum ascend-310p.tar > ascend-310p.tar.sha256)
# 将两个文件传至目标机器的主目录后执行
(cd "$HOME" && sha256sum -c ascend-310p.tar.sha256 &&
 docker image load -i ascend-310p.tar)
```

**获取后必做**　回到仓库根目录，验证本地镜像和两份源码。

```bash
./scripts/prepare.sh --image-only
```

看到 `Image and upstream revisions OK` 再继续。脚本不会拉取镜像或上游代码。若只有浮动标签、摘要丢失或两个来源均不可用，当前部署路线在此中止。请取得保留对应摘要的镜像，不能跳过校验。

## 下载模型

已有实测权重可直接跳到准备步骤。首次使用时从下列来源任选一处获取完整快照，遵守模型许可。服务使用 `--trust-remote-code`，仅从可信来源下载，禁止混合不同版本。原始 ModelScope 下载记录仅保留 `master`，没有不可变修订号。以[模型元数据](../configs/model.sha256)和[分片清单](../configs/weights.tsv)核对实测内容。

```bash
mkdir -p "$MODEL_DIR" &&
python3 -m venv "$HOME/.venvs/qwen4-download" &&
source "$HOME/.venvs/qwen4-download/bin/activate"
```

国内 [ModelScope](https://www.modelscope.cn/models/neusemi/Qwen4-35B-A3B-w8a8)，原始实测来源。

```bash
python -m pip install modelscope &&
modelscope download --model neusemi/Qwen4-35B-A3B-w8a8 --local_dir "$MODEL_DIR"
```

国际 [Hugging Face](https://huggingface.co/neusemi/Qwen4-35B-A3B-w8a8)，使用前核验文件版本，未独立复测此来源。

```bash
python -m pip install huggingface_hub &&
hf download neusemi/Qwen4-35B-A3B-w8a8 --local-dir "$MODEL_DIR"
```

```bash
deactivate
du -sh "$MODEL_DIR"
```

## 编译与离线检查

先设置 `MODEL_DIR`、镜像和芯片数。使用 release 时先执行 `export QWEN4_IMAGE=release`。脚本会[自动准备上游源码](#release-源码如何准备)，也可[手动下载并校验](#release-source)。多芯示例见[通用路径](#multi-chip)。以下命令不会启动 NPU 服务。

```bash
./scripts/prepare.sh "$MODEL_DIR"
```

**通过标准**　权重校验显示 `Verified shard 21/21`，CPU 测试返回 `OK`，最后一行以 `Preparation passed` 开头。首次及重新准备时逐字节读取约 79 GiB，耗时取决于磁盘和 CPU。失败会中止，请勿直接启动。

### 只做无卡验收

没有安装 Ascend Docker Runtime 的构建机也可以检查部署流程。准备好本地镜像、权重和所需源码后执行

```bash
./scripts/prepare.sh --offline "$MODEL_DIR"
```

此模式只要求 Docker 有 `runc`，仍会完整校验权重、编译算子、执行 CPU 测试并检查真实容器挂载。最后应看到 `Offline preparation passed`。这一步不检查 Ascend 运行时、驱动、设备通信或推理。上卡前请在目标机按正常流程准备。

ARM64 的 CPU 测试会先用 FP64 参考值检查转置矩阵乘法。部分 QEMU 配置下，PyTorch 的 MKLDNN 后端给出了错误的分数。若检查失败，脚本会提示并仅在 CPU 测试进程中关闭该后端，重新检查后再执行原有测试。任何剩余误差仍按原阈值判断。推理服务不受这个设置影响。

### 验证 release 缺文件恢复

维护者更新 release 镜像、Python 扩展或挂载脚本后，可在完成准备的目标架构上运行以下回归。需要保留固定版本的上游源码和本地镜像。测试只使用 runc，在 `build/` 下的独立临时副本中操作，会执行一次完整重编译。日常部署无需运行这组测试。

```bash
python3 -B scripts/internal/test_release.py "$MODEL_DIR"
```

脚本先验证正常挂载，再从副本中移除 `ascend/__init__.py`。缺少源码时应停止并保留原链接。提供固定源码后应该自动重建并通过挂载检查，入口文件内容必须与上游一致。最后一次检查不提供源码，验证已恢复的构建可以直接复用。

### 部署原理

1. [预检](../scripts/internal/pins.sh)核对镜像摘要和两份源码的完整 Git 提交号。[路径探测](../scripts/internal/layout.py)保留镜像自带的 `PYTHONPATH`，定位实际导入的 vLLM、vLLM Ascend、算子编译树和 GDN 内核。构建与挂载共用探测结果。
2. 宿主机校验模型配置、分词器、模型代码、索引及 21 个分片的大小和 SHA-256。日常启动仅复查元数据和分片字节数，重新下载或移动模型后再执行完整准备。
3. [构建脚本](../scripts/build.sh)用断网、只读、无 NPU 的容器生成增量文件。随后 [CPU 测试](../scripts/check_cpu.sh)验证选组、分页和缓存逻辑，最后 `scripts/serve.sh "$MODEL_DIR" --check` 检查挂载输入。
4. 正式启动前，脚本也会先用普通 Docker 运行时挂载文件，复查 Python 包路径与容器内的产物摘要。release 还会核对挂载前后的包入口摘要，并使用容器里的 Python 检查原生扩展文件名和 ELF 架构。预检按镜像中的插件声明加载五个注册入口，确认它们可以调用，成功时显示 `Release plugin entry points OK (5/5)`。预检不执行注册函数，也不测试 NPU 推理。通过后才调用 Ascend 运行时。挂载为只读，停止并删除临时容器后基础镜像和宿主模型目录保持原样。

脚本在临时目录中校验 vLLM 原文件，应用 MTP 隐藏状态补丁，编译 6 个 HC 内核、2 个 GDN 内核和 7 个 Prefill 内核并核对二进制及元数据。校验通过后，默认镜像切换 `build/qwen4-current`，release 镜像单独切换 `build/qwen4-release`。不改镜像，不向宿主机安装算子。修改内核、切换分支或换机器后重新构建。执行期间请勿修改工作树。

启动脚本只接受模型目录和可选的第二个参数 `--check`。拼写错误或多余参数会以状态码 2 退出。默认只提供模型目录会启动双芯服务。

构建和启动前均按 [overlay.sha256](../configs/overlay.sha256) 校验挂载清单和 Python 适配文件，并按 [kernels.sha256](../configs/kernels.sha256) 校验算子源码。构建输出按[主机架构](#主机架构)选择校验方法，文件范围见[默认清单](../configs/artifacts.sha256)或 [release 清单](../configs/artifacts-release.sha256)，包括 15 个内核、2 份元数据、打补丁后的 `model.py` 和 4 个 HC Python 文件。校验失败时先检查源码版本和文件差异，再重新构建。

可用 `python3 -B -m unittest scripts.internal.test_platform scripts.internal.test_source` 离线验证架构选择、源码获取、包查找、插件入口和产物校验。构建后可执行 `python3 scripts/internal/test_serve.py "$MODEL_DIR"`。测试在临时副本中模拟文件缺失和内容损坏，使用模拟的 Docker 命令，不占用设备。

## 启动服务

确认准备成功，`npu-smi info` 中所选芯片全部空闲，主机可用内存充足，8000 端口空闲，没有同名容器。以下命令使用当前终端的环境变量，未设置时默认运行专用 TP2。修改芯片数或设备顺序后，请先执行 `scripts/serve.sh "$MODEL_DIR" --check`，再单独启动。

```bash
scripts/serve.sh "$MODEL_DIR"
```

### 选择运行模式

本节的 Prefill 选项仅适用于专用 TP2。通用路径请跳到[多芯配置](#multi-chip)。

升级后重新运行准备步骤。默认使用 `p96`，如曾导出环境变量，先执行 `unset QWEN4_PREFILL`。三种模式都使用同步调度、GDN 尾块修复、多行 MoE 路由修复和草稿 Top-32 复排。仅按贪心生成验证，建议 `temperature=0`。每芯需为草稿投影额外预留约 728 MiB 的 INT8 和 FP16 权重空间，以及量化参数和临时空间。旧的模式名会被拒绝。

| QWEN4_PREFILL | 用途 |
|---|---|
| `p96` | 默认。启用选组掩码复用、中间草稿块尾部查询、PLE、HC 与 WY 优化。 |
| `p96-base` | 同修复的对照组，保留基本的分片选组、稀疏 QK/PV 和 WY 求解。可用同一份构建切换。 |
| `p101` | 在 P96 上增加两个 W8A8 MoE 投影内核。需要下方的可选构建，原实验只覆盖到 64K。 |

切换模式前停止已有服务，检查两芯空闲。对照组启动命令为 `QWEN4_PREFILL=p96-base scripts/serve.sh "$MODEL_DIR"`。复测后重启默认服务即可恢复。本轮默认镜像只复测了 P96 的性能。对照结果见[验证记录](performance.md)。

<a id="ple-indices"></a>
### 核对 PLE 查表精度

PLE 根据相邻几个 token 选择嵌入表里的行。指定的 W8A8 权重把 35 个决定行号的整数存成了 BF16。和同型号原始权重对照，34 个数丢失了低位。例如 16 个不同的表长变成了同一个数。使用这些值时，每个头最多只能选到 153 个不同的行。这会改变模型输入特征，即使两次运行输出完全相同，也值得和原始索引对照。

| `QWEN4_PLE_INDICES` | 启动时如何处理 |
|---|---|
| `exact` | 默认。专用 TP2 和通用路径都按固定版本 vLLM 和模型配置重建这 35 个整数，核对表长及权重中的舍入值后，再交给原加载器。 |
| `checkpoint` | 仅用于复现历史结果。沿用权重里丢失精度的数值，启动脚本会提示警告。 |

升级后若曾显式设置过旧模式，请执行 `unset QWEN4_PLE_INDICES QWEN4_PLE_LOOKUP` 并重启服务。只修改运行中的终端变量不会更新已经加载的表。更换索引后请重新生成自己的回归基准。

**读取速度与行号精度可以分开设置。** 如果生成时读盘多，先用默认值。若要排查文件系统兼容性或比较性能，保持 `QWEN4_PLE_INDICES=exact`，只切换下表中的读取方式。

| `QWEN4_PLE_LOOKUP` | 查表方式 |
|---|---|
| `prefetch` | 默认。一次不超过 128 个行号时，先提示系统预读本进程需要的行，再从只读映射取值。 |
| `window` | 小批量同 `prefetch`。长文 Prefill 也分窗口预读，适合本地 SSD 上的首次请求。 |
| `mapped` | 复用分片的只读视图，把本进程负责的行复制到小缓冲区后一次转换类型。不开预读。 |
| `legacy` | 沿用之前逐个分片取行和转换的实现。可用于对照，仍然使用正确索引。 |

例如，保留精确行号并关闭预读，运行 `QWEN4_PLE_LOOKUP=mapped scripts/serve.sh "$MODEL_DIR"`。128 个行号在当前模型上相当于 8 个 token。`mapped` 和 `prefetch` 处理更大批次时沿用原来的批量读取。

若首个长请求读盘较多，可用 `QWEN4_PLE_LOOKUP=window ./scripts/serve.sh "$MODEL_DIR"`。预读只针对本进程本次负责的行，每个分片一次最多处理 1,024 个行号。只对预读提示去重，实际取行、重复项和输出顺序不变。两种预读模式都复用操作系统文件缓存，不另起工作线程，不增加常驻显存。系统不支持或拒绝预读时，小批量退回 `mapped`，大批量继续从原映射读取。慢盘或网络文件系统建议先对照实测。切回 `prefetch` 可单独关闭长文预读。

无需额外下载浮点模型，不改权重文件。每个进程加载完成后会读回实际参与查表的三个缓冲区，核对整数类型和全部 35 个值。每个 TP 进程都应出现 `QWEN4_PLE_INDICES exact (3 validated buffers)`。`--check` 只检查部署文件，执行推理服务才会加载这三组数据。若报缺项、重复或数值不符，请核对模型版本、配置和分片，勿绕过校验。

**可选的短题对照。** 在只设置了镜像和模型目录的新终端里，使用以下两条命令中的一条。每次测试后停服并确认芯片已释放，再换另一条。两组都使用通用 TP2、Eager、关闭 MTP、EP 和前缀缓存。

```bash
QWEN4_PATH=generic QWEN4_MODE=eager QWEN4_PLE_INDICES=checkpoint scripts/serve.sh "$MODEL_DIR"
QWEN4_PATH=generic QWEN4_MODE=eager QWEN4_PLE_INDICES=exact scripts/serve.sh "$MODEL_DIR"
```

服务就绪后，在另一终端分别运行 `python3 -B -m tests.accuracy run objective --profile generic --allow-inference`。记下两次输出的报告文件名，用[离线比较](../tests/accuracy/README.md#离线比较两份报告)查看 66 道不同题中哪些计分项提高或下降。切换索引后生成 ID 和候选概率可能改变，即使答题分数提高，严格比较仍可能返回非零。

**双芯短题对照**　2026-12-22 在默认 x86-64 主镜像、Atlas 300I Duo、Qwen4-35B-A3B W8A8 上实测。源码为基于 `98f07d3b8078858cebb2b88afc6cd00166603b79` 的本地工作树，覆盖清单摘要前缀分别为 `b3408357186a` 和 `e7c4940739c8`。后者增加了加载后的读回校验。两组各自复现了先前同索引的 72 次请求，生成 ID 和返回的 Top-5 对数概率均一致。要复现实测的分块和调度方式，在上面的启动命令前设置以下参数。主机内存限额 13 GiB 是本次短题测试配置，长文和其他机器请按实际余量调整。

```bash
export QWEN4_TP=2 QWEN4_MAX_MODEL_LEN=65536 QWEN4_MAX_NUM_BATCHED_TOKENS=1024
export QWEN4_MAX_NUM_SEQS=4 QWEN4_NUM_GPU_BLOCKS=192 QWEN4_HOST_MEMORY_GIB=13
export QWEN4_BATCH_MODE=stable QWEN4_GDN_ALIGN=tail QWEN4_QSA_METADATA=native
export QWEN4_EP=0 QWEN4_PREFIX_CACHING=0
```

下表使用温度 0、种子 310、串行请求，每题关闭思考、最多生成 40 个 token。原题中 6 次复问只检查稳定性。最终整数按[保守的算式校验规则](../tests/accuracy/README.md)统计，无法解析或被截断的回答不计分。评分规则在复核输出时完善，两组都用同一版规则重算。扩展题是同类合成题，不能据此估算通用模型能力。

| 题组 | PLE 索引 | 仅输出正确整数 | 全文只有一个整数且正确 | 最终整数正确 |
|---|---|---:|---:|---:|
| 原题 | checkpoint | 38/66 | 47/66 | 51/66 |
| 原题 | exact | 33/66 | 37/66 | 53/66 |
| 扩展题 | checkpoint | 122/192 | 129/192 | 148/192 |
| 扩展题 | exact | 132/192 | 134/192 | 156/192 |

原题有 15 道从“只有一个正确整数”变为不符合这一要求，其中 11 道写出了正确算式，另 4 道确实答错。动态 W8A8 配方排除了 PLE 层，现有材料无法证明量化时使用了哪套索引。重建值与原始模型逐项相同，不代表整模输出应与浮点模型完全一致。

**需要模型算数或判断代码输出时**，先试低强度思考，给生成留出足够空间。若沿用前文的连通性示例，请把整个 `chat_template_kwargs` 换掉，同时设置 `enable_thinking=false` 和 `reasoning_effort=low` 会冲突。可直接用下面的请求测试，预期最终答案为 45。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"执行下列 Python 代码会打印哪个整数？只输出整数。\nprint(sum(range(5, 15, 2)))"}],"temperature":0,"seed":310,"max_tokens":512,"chat_template_kwargs":{"reasoning_effort":"low"}}'
```

复测原题用 `python3 -B -m tests.accuracy run objective --reasoning-effort low --profile generic --allow-inference`。脚本只给思考结束后的回答判分。思考过程也会占用生成预算，耗时可能增加。不要直接与关闭思考时的报告做逐 token 比较。

在相同服务配置下，使用 `low` 和 512 个 token 的生成上限时，**两套索引都严格答对了 66/66 道原题**。各自 6 次复问的生成 ID 和 Top-5 对数概率与首次回答完全一致，所有请求自然结束。两组之间只有 30/72 次生成 ID 完全一致，直接比较整段输出仍会报告差异。那 4 道原先答错的题在聊天接口也都通过了。这组结果同时改变了思考模式和生成上限，无法单独归因于索引修复。

扩展题只做了定向复测。使用 `exact` 时，原先严格失分的 60 道题在 `low` 下全部严格答对。其中 32 道 Python 求和题使用聊天接口，上限 256 个 token，另 28 道使用测试脚本的生成接口，上限 512 个 token。没有在此配置下重测全部 192 道题。两组共同复查了 17 道至少一组最终整数未通过的非求和题，`checkpoint` 严格答对 16 道，`exact` 严格答对 17 道。

**双芯复核。** 同日，同一工作树的 `e7c4940739c8` 清单下，专用 TP2 和通用 TP2 均开启 ACLGraph（FULL_DECODE_ONLY）与 MTP K=1。使用 `exact` 和 `low` 时，两条路径都严格答对上述 66 道原题，旧索引在相同设置下也全部通过。两种索引在 65,280 个输入 token 的长文中均找对了三个编号。没有在真实 TP8 上验证。

该长文测试按编号内容计分，允许中英文逗号和分隔符旁的空格差异。恢复索引后，两条路径的 64K 回答均未逐字匹配旧格式。要求固定格式的应用应单独校验输出。

PLE 会从主机映射的权重中读取行。恢复精确索引后访问的内存页更多，首次请求可能变慢。建议先在空闲主机观察内存和读盘情况，再逐步增加上下文。完成对照后请换回干净终端，避免实验参数持续生效。

<a id="multi-chip"></a>
### 通用多芯路径（实验性）

`QWEN4_TP` 指定单机参与一次推理的芯片数。一张 Atlas 300I Duo 有两颗芯片。默认值为 2。只有两条执行路径，多芯共用同一份实现。详见[双芯一致性与已知限制](performance.md)。

| 模式 | QWEN4_TP | 执行方式 | 验证范围 |
|---|---|---|---|
| 双芯优化 | 2 | 图回放、MTP K=1、紧凑状态页 | 默认镜像已完成双芯性能对照 |
| 通用 | 4、8、16，或显式指定 2 | 默认目标模型 Decode 图回放、MTP K=1、普通状态页，长度、分块和并发[可配置](#scheduling) | 主镜像和 release 镜像均用[加速配置](#generic-fast)在双芯上分别测过 64K 和四条短请求并发。256K 来自早期版本。四芯及以上仅做离线检查 |

默认 `QWEN4_PATH=auto`。TP2 默认使用专用优化。TP 大于 2、MTP 的 K 大于 1、开启[专家并行](#generic-ep)、[前缀缓存](#generic-prefix)或[通用加速](#generic-fast)、将 `QWEN4_BATCH_MODE` 设为 `stable` 或 `replay`、显式设置下方任一调度参数时，自动走通用路径。强制使用通用路径时请先清除专用模式变量。两条路径可以复用对应镜像的同一份基础构建。通用路径默认使用原生草稿输出层和 eager 草稿，只有目标模型在解码时回放图。

<a id="hccl-bench"></a>
#### 单独检查多芯通信

准备好本地镜像和 Ascend Docker 运行时后，可以先运行 [HCCL 测试](../scripts/bench_hccl.sh)。无需权重、编译产物或 vLLM 服务。请先确认设备空闲，每次只执行一条命令，按实际设备编号调整。

```bash
./scripts/bench_hccl.sh 0,1
./scripts/bench_hccl.sh 0,1,2,3
./scripts/bench_hccl.sh 0,1,2,3,4,5,6,7
```

脚本沿用 `QWEN4_IMAGE` 的镜像选择，禁用拉取和容器网络。先通过 `npu-smi info` 检查健康、空闲、可用显存和温度（低于 80°C）。容器禁用交换，内存上限为每芯 3 GiB 加 3 GiB，启动前另留 4 GiB 主机内存和 4 GiB 磁盘。每颗芯片在同一台主机上运行一个进程。

各芯先独立做一次 32×32 的 FP16 矩阵乘。看到所有芯片的 `FP16 OK` 后再排查 HCCL。若某芯一直没有这行，先检查该芯的计算状态，即使 `npu-smi` 显示 OK 也可能还没有完成本地计算。容器内测试超过 300 秒就请求停止，15 秒后仍未退出会尝试强制结束。超时或报错后请先确认进程已退出、设备可用，再进行下一次测试。

每个测试形状输出一行 JSON。先校验通信结果，再预热 5 次，采样 32 组。每组连续执行 10 次操作，除以 10 得到每次平均微秒数。看 `slowest_us` 中每组最慢芯片的 P50、P95、最大值，结合 `rank_us` 检查单芯波动。`input_bytes` 是每芯发起操作的张量字节数，实际链路流量取决于通信算法。

比较前先检查 `timer`。`npu_event` 使用设备事件计时。某些小消息的设备计时可能为零，检测到无效读数时整组改用 `synchronized_wall`，包括主机提交和等待设备完成的时间。跨计时方式比较时统一看 `wall_us`。只有耗时统计和正确性检查读取结果，归约与收集都使用 HCCL。

- `hidden_*` 测 FP16 隐藏状态 AllReduce，数字代表行数。单请求普通解码是 1 行，MTP 验证为 K+1 行。脚本还覆盖四条请求都做完整验证时的行数，以及 256、1024、2048 行的 Prefill。
- `draft_logits` 与 `draft_pair` 对比一行草稿的词表分片与两个 FP32 值的 AllGather。`qsa_*` 测 Prefill 中的索引交换。
- 请用相同版本和设备组合重复测试。这里测的是独立集合通信，不能直接推算整模吞吐或确定物理链路类型。

**把两次结果放在一起看**　如果想比较同卡双芯和跨卡通信，选择同样数量的空闲芯片，分别保存一份日志。下面假设 0、1 在同一张卡上，0、2 分属两张卡。先根据本机拓扑替换编号。若本机只有两个芯片，只做第一组即可。

```bash
mkdir -p results/hccl
./scripts/bench_hccl.sh 0,1 > results/hccl/a.log
./scripts/bench_hccl.sh --summary results/hccl/a.log

# 第二台机器或另一组空闲设备也可以独立采集
./scripts/bench_hccl.sh 0,2 > results/hccl/b.log
./scripts/bench_hccl.sh --summary results/hccl/a.log results/hccl/b.log
```

`--summary` 只读取本地日志，无需 Docker 或芯片。请用同一版脚本，每个文件保存一次完整的测试。表格统一显示 `wall_us` 的 P50、P95，单位为微秒。`p50 delta` 等于第二次减第一次，正数表示第二次更慢。比较 `hidden_1` 到 `hidden_8` 可以看小批量解码的通信开销，比较 `draft_logits` 和 `draft_pair` 可以看缩小选词数据量能省多少时间。若同时改变了芯片数和拓扑，两者都可能影响结果。只有实际服务 A/B 能判断选词改动是否加速。

<a id="generic-ep"></a>
#### 专家并行（EP，实验性）

默认 `QWEN4_EP=0`。开启后，注意力层仍按 TP 切分，MoE 层把完整专家分给各芯片。两芯各放 128 个专家，八芯各放 32 个。比如在两芯机器上做对照，先在只设置了模型和镜像的终端里启动一次普通 TP，再停掉服务，只把 `QWEN4_EP` 改成 `1` 重启。

```bash
export QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=eager
export QWEN4_MAX_NUM_BATCHED_TOKENS=1024 QWEN4_MAX_NUM_SEQS=4
export QWEN4_BATCH_MODE=stable QWEN4_GDN_ALIGN=tail
QWEN4_EP=0 ./scripts/serve.sh "$MODEL_DIR"
# 第一轮测试结束并停服后再执行
QWEN4_EP=1 ./scripts/serve.sh "$MODEL_DIR"
```

在另一终端用[精度脚本](../tests/accuracy/README.md)分别运行 `basic`、`concurrent`、`mixed-digits` 和 `objective`。服务日志中的 EP rank 应随芯片编号变化。EP 使用同一组设备，无需额外指定 EP 数。

**EP 和 MTP 暂不可同时使用。** 若未设置 `QWEN4_MODE`，打开 EP 时默认用 `graph`，也可显式选择 `eager`。设置 `graph-mtp` 或 `eager-mtp` 会在启动容器前报错。主模型专家用 W8A8，草稿专家用浮点。旧实验版在两者一起运行时发生过 `MoeInitRoutingV2` 设备错误。现在两条路径统一用本地专家号，启动前会校验容器里的路由和分发文件。修复后通过了离线检查，真机仍待复测。如需 MTP，请关闭 EP 并重新启动服务。

**EP 可能改变部分问题的答案。** 修复 PLE 索引前的两芯 Eager 小样本对照里，关闭 EP 时有 43/72 次完整答对，开启后为 37/72。只核对数字时分别为 52/72 和 45/72。两次运行均使用同一份 W8A8 权重、`stable`、`tail`、1024 分块和无草稿模式。切换专家分片方式会改变激活的量化范围和求和顺序。这个对照包含 6 次复问，只用于发现回归。需要复现原方案时请保持 EP 关闭。更多芯片只做了离线检查。

<a id="generic-prefix"></a>
#### 复用相同的输入前缀（实验性）

当多个请求开头有相同的长文、系统提示词或历史对话，前缀缓存可以省去重复计算。默认 `QWEN4_PREFIX_CACHING=0`。设置成 `1` 会选择通用路径。仅复用完整页，短输入、开头有变化或旧页已被回收时，可能没有命中。已在双 310P3 的通用 TP2 路径检查 Eager、ACLGraph 和 ACLGraph + MTP K=1。打开缓存也会改变第一次请求的分块，首个请求可能更慢。建议在多次复用同一段长文时开启。详见[实测条件与结果](performance.md#prefix-validation)。

先按前文准备镜像和模型。建议用一个新终端，沿用同一份 `MODEL_DIR` 和 `QWEN4_IMAGE`。第一次先关闭 MTP 和 EP，分别检查无卡调度与最终挂载。

```bash
export QWEN4_PATH=generic QWEN4_TP=2 QWEN4_MODE=eager QWEN4_EP=0
export QWEN4_PREFIX_CACHING=1 QWEN4_NUM_GPU_BLOCKS=auto
export QWEN4_GDN_ALIGN=tail QWEN4_PLE_LOOKUP=window
export QWEN4_MAX_MODEL_LEN=9216 QWEN4_MAX_NUM_BATCHED_TOKENS=1024 QWEN4_MAX_NUM_SEQS=1
./scripts/check_cpu.sh --cache
./scripts/serve.sh "$MODEL_DIR" --check
```

两步通过后，确认芯片空闲、内存充足，再在同一终端执行 `./scripts/serve.sh "$MODEL_DIR"`。在另一终端按[缓存验收步骤](../tests/accuracy/README.md#prefix-cache)检查实际命中和回答。对照时停服，只改 `QWEN4_PREFIX_CACHING` 后重启，按相同长度和 K 重新测试。切换回默认双芯部署时清除这些环境变量。

对照时请在两边都保留 `QWEN4_GDN_ALIGN=tail`。例如，分块上限为 1,024 时，5,137 个 token 的输入在不对齐且关闭缓存时会剩 17 个 token 单独计算。开启缓存后，整页边界会改变这组分块。小批量计算可能改变输出。使用 `tail` 可以减少这类差异。

若报 `whole pages`、`Mamba align` 或 `copy-on-write`，表示缓存布局或写入方式不满足当前要求。先核对镜像版本和完整挂载，保留错误检查，暂时设 `QWEN4_PREFIX_CACHING=0`。不要把第一次请求的 KV 命中率或 `--check` 成功当作首包提速证据。

<a id="scheduling"></a>
#### 自定义上下文、Prefill 和并发

只设置要改的项即可。下表给出通用路径的默认值。TP2 专用优化仍保留 256K 总预算、4,096 分块、单序列和 240 块缓存。显式指定 `QWEN4_PATH=tp2` 与自定义参数冲突时，脚本会报错并退出。

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `QWEN4_MAX_MODEL_LEN` | 9216 | 每条请求的输入和输出总长度，对应 `--max-model-len` |
| `QWEN4_MAX_NUM_BATCHED_TOKENS` | 256，通用加速时 2,048 | 每轮调度的总 token 预算，影响 Prefill 分块。至少覆盖并发序列数 |
| `QWEN4_MAX_NUM_SEQS` | 1 | 每轮最多调度的序列数，实际并发还取决于剩余显存和各请求长度 |
| `QWEN4_NUM_GPU_BLOCKS` | 原配置 64，其他情况见右栏 | 设置上述任一项、使用 K>1 或启用前缀缓存时，默认由 vLLM 按显存估算（`auto`）。可以手动指定正整数块数 |

换 TP、K、上下文长度或并发数时，优先用 `QWEN4_NUM_GPU_BLOCKS=auto`。TP 会影响每块的页长，草稿数增加后，递归状态还要保留更多可回滚的位置。例如双芯通用路径、并发上限 4、每轮 1024 token 时，原先测试 64K 使用的 72 个块在 K=3 下只能容纳 62,208 个 token。若启动时报告可用 KV 缓存不足，先检查终端里是否还保留了旧的块数设置。

通用路径默认使用 `QWEN4_QSA=auto`，在长输入中按 TP 组分摊 [QSA 选组](architecture.md#通用分页-prefill)。需要对照精度或排查通信开销时，在启动前执行 `export QWEN4_QSA=local`，重启后各芯独立选组。执行 `unset QWEN4_QSA` 并重启可恢复默认行为。该开关不改变调度参数或 TP2 专用路径，双芯上做通用对照时还需指定 `QWEN4_PATH=generic`。

也可以试用 `QWEN4_QSA=pipe`。它在通用路径上保留跨芯选组，改用仓库已有的流水线内核计算符合条件的长文注意力。历史超过 65,536 或分块形状不匹配时自动使用通用计算，不裁短请求。它需要额外的临时显存，短输入或本地查询头较少时未必更快。先在相同配置下用 `auto` 和 `pipe` 分别重启并[对照结果](performance.md#generic-pipe)。

例如在四芯上设置 32K 上下文、每轮 1,024 tokens、最多四条序列。在同一终端执行，已有镜像和权重时先按上文完成准备。

```bash
unset QWEN4_GENERIC_FAST QWEN4_GDN_TAIL QWEN4_HC QWEN4_PATH QWEN4_PREFILL QWEN4_DEVICES QWEN4_NUM_GPU_BLOCKS QWEN4_MODE QWEN4_MTP_K QWEN4_MTP_ROUTER QWEN4_MTP_QSA QWEN4_MTP_PREPARE QWEN4_MTP_ARGMAX QWEN4_MTP_DRAFT QWEN4_GDN_ALIGN QWEN4_BATCH_MODE QWEN4_EP QWEN4_PREFIX_CACHING QWEN4_QSA_METADATA QWEN4_PLE_INDICES QWEN4_PLE_LOOKUP
export QWEN4_TP=4
export QWEN4_MAX_MODEL_LEN=32768
export QWEN4_MAX_NUM_BATCHED_TOKENS=1024
export QWEN4_MAX_NUM_SEQS=4
./scripts/serve.sh "$MODEL_DIR" --check
```

确认设备空闲、资源充足后，单独执行 `./scripts/serve.sh "$MODEL_DIR"`。想单独试 256K，可在新终端设置好镜像和模型目录后执行下方预检。这里用 TP8 举例。

```bash
QWEN4_TP=8 QWEN4_MAX_MODEL_LEN=262144 QWEN4_MAX_NUM_BATCHED_TOKENS=4096 \
  ./scripts/serve.sh "$MODEL_DIR" --check
```

`--check` 只检查本地配置和文件。实际可用长度由启动时的缓存容量决定。自动估算不足时可先降低长度或并发。手动指定块数会覆盖 vLLM 的显存估算，过大可能导致 OOM。

<a id="generic-fast"></a>
#### 一键试用通用路径加速

先完成镜像、模型和编译检查。请在新终端设置 `MODEL_DIR`，使用 release 镜像时还需设置 `QWEN4_IMAGE=release`。下面复测双芯、64K 总长度、单序列。检查通过后再启动。默认服务和这组命令共用端口，同一时间只运行一个。

```bash
export QWEN4_GENERIC_FAST=1
export QWEN4_TP=2 QWEN4_MAX_MODEL_LEN=65536 QWEN4_NUM_GPU_BLOCKS=192
./scripts/serve.sh "$MODEL_DIR" --check
```

确认预检通过、芯片空闲、显存和主机内存充足后，再在同一个终端运行

```bash
./scripts/serve.sh "$MODEL_DIR"
```

**平时只需设置 `QWEN4_GENERIC_FAST=1` 即可选择通用加速配置。** 不带长度参数时仍为 9,216。上面的 192 块是本次 64K 双芯对照所用的值。换 TP 或并发后先用 `QWEN4_NUM_GPU_BLOCKS=auto`。例如用八芯时设置 `QWEN4_TP=8`，通过 `QWEN4_DEVICES` 指定实际芯片。更多芯片上的部署和速度仍需实测。

| 加速配置会设置什么 | 如何单独对照 |
|---|---|
| 通用路径，Prefill 默认分块 2,048 | 用 `QWEN4_MAX_NUM_BATCHED_TOKENS` 改分块。显式选用 `QWEN4_PATH=tp2` 时需先关闭加速配置。 |
| `QWEN4_PLE_LOOKUP=window`、`QWEN4_GDN_ALIGN=tail` | 设回 `prefetch`、`0`。尾块调整会改变长文分块，缓存对照时建议两侧保留 `tail`。 |
| `QWEN4_QSA=pipe`、`QWEN4_QSA_METADATA=device` | 设回 `auto`、`native`。若遇到选组通信问题，可用 `QWEN4_QSA=local` 排查。 |
| `QWEN4_HC=fused` | 设回 `torch`。融合算子只在满足形状、设备和数据类型要求时接管。 |
| `graph-mtp` 且 K=1 时用 `QWEN4_MTP_QSA=batch`，总长度大于 2,048 时还用 `QWEN4_MTP_DRAFT=graph` | 设回 `serial`、`eager`。关闭 MTP 可用 `QWEN4_MODE=graph`。 |
| 上一行的长上下文配置且并发上限大于 1 时用 `QWEN4_BATCH_MODE=replay` | 设回 `native`。复用单请求验证的计算顺序，减少合批后短回答的候选概率差异。 |

显式设置的选项优先。快捷开关不会主动打开前缀缓存或 EP。启动时可看 `Generic fast preset` 行核对取值。默认 TP2 专用路径保持原样。

- **测单流**　按[实测记录](performance.md#generic-pipe)复核 8K 续写、自然文本、16K 和 64K 检索。计时前保持前缀缓存关闭。
- **测复问**　先停服，沿用上面的 64K 单流配置，执行 `export QWEN4_PREFIX_CACHING=1`，检查并重启。另开终端运行下方命令，观察第一次和复问的首包时间。该命令使用本机 TP2 实测的每页 1,152 个 token，换机器请先[确认页长](../tests/accuracy/README.md#stream-retrieval)。

```bash
python3 -B -m tests.accuracy.stream --allow-inference --k 1 --retrieval \
  --prompt 65280 --output 256 --repeat 2 --prefix-cache --prefix-page-size 1152 --save
```

- **测四并发**　先停服，在原服务终端执行以下命令。这里按实测切换到较短上下文，关闭缓存。预检通过且设备空闲后，用原命令启动服务。

```bash
export QWEN4_GENERIC_FAST=1 QWEN4_TP=2 QWEN4_PREFIX_CACHING=0
export QWEN4_MAX_MODEL_LEN=9216 QWEN4_NUM_GPU_BLOCKS=96
export QWEN4_MAX_NUM_SEQS=4 QWEN4_MAX_NUM_BATCHED_TOKENS=1024
./scripts/serve.sh "$MODEL_DIR" --check
```

服务就绪后，另开终端在仓库根目录依次执行。每个套件都需要独占服务，具体检查项见[精度测试说明](../tests/accuracy/README.md)。

```bash
python3 -B -m tests.accuracy run concurrent --profile generic --allow-inference
python3 -B -m tests.accuracy run mtp-overlap --profile generic --allow-inference
python3 -B -m tests.accuracy run mixed-digits --profile generic --allow-inference
```

- **恢复原配置**　最快的方式是新开终端，只保留模型和镜像变量。若只试过上面的命令，也可停服后执行下方清理再启动。TP2 在没有自定义调度参数时自动选择专用路径。

```bash
unset QWEN4_GENERIC_FAST QWEN4_GDN_TAIL QWEN4_TP QWEN4_NUM_GPU_BLOCKS QWEN4_MAX_MODEL_LEN
unset QWEN4_MAX_NUM_BATCHED_TOKENS QWEN4_MAX_NUM_SEQS QWEN4_PREFIX_CACHING
```

<a id="gdn-tail"></a>
#### 可选的 GDN 尾段融合

GDN 按 64 个 token 分块处理 Prefill。每条请求的最后一段可能只有 1～63 个 token。设置 `QWEN4_GDN_TAIL=1` 会把这段的逐步递推合成一次算子调用，保留每一步写回 FP16 的舍入顺序。此开关不影响完整分块和 Decode。输入长度是 64 的整数倍时，单个完整分块不会触发融合。

默认关闭，单独开启 `QWEN4_GENERIC_FAST=1` 也不会开启它。请在新终端设置好模型目录和镜像，先按下方命令做预检。确认设备空闲后，去掉 `--check` 启动。

```bash
# 专用 TP2，使用现有的 P96 配置
QWEN4_PATH=tp2 QWEN4_GDN_TAIL=1 ./scripts/serve.sh "$MODEL_DIR" --check

# 单并发
QWEN4_GENERIC_FAST=1 QWEN4_BATCH_MODE=stable QWEN4_GDN_TAIL=1 \
  ./scripts/serve.sh "$MODEL_DIR" --check

# 四并发
QWEN4_GENERIC_FAST=1 QWEN4_BATCH_MODE=replay QWEN4_MAX_NUM_SEQS=4 QWEN4_GDN_TAIL=1 \
  ./scripts/serve.sh "$MODEL_DIR" --check
```

通用路径要求 `QWEN4_HC=fused` 和 `stable` 或 `replay` 批处理模式。上面后两组命令均使用通用加速配置提供的融合 HC 和默认 K=1。每芯需有 4、8 或 16 个本地 V 头，Q/K 头数为其一半。图捕获期间或张量形状、类型、对齐不满足要求时保留原计算。多请求按各自的起止位置和状态处理。

复测时保留相同分块和批处理参数，单独将 `QWEN4_GDN_TAIL` 改为 `0` 并重启。建议先做[无模型算子测试](../tests/accuracy/README.md#gdn-tail-device)，再用前面的四并发套件对照。长文测试可以用 65,319 个输入 token 和 217 个输出 token 的预算，给 64K 上下文保留 39 个 token 的尾段。该用例需要先把服务的 `QWEN4_MAX_MODEL_LEN` 设为 `65536`，并为 KV 缓存预留足够空间。

<a id="generic-tp2-test"></a>
#### 双芯通用路径实测配置

上一次[PLE 修复前后对照](performance.md#release-ab)在通用路径上使用下方公共参数和 192 块缓存。另保留[两轮历史性能对照](performance.md#generic-results)的配置。先用默认镜像完成准备。在同一终端设置公共参数，然后按需要选择一组。缓存块数是本机实测值，换机器时建议先用 `QWEN4_NUM_GPU_BLOCKS=auto` 评估容量。

```bash
unset QWEN4_GENERIC_FAST QWEN4_GDN_TAIL QWEN4_HC QWEN4_PREFILL QWEN4_DEVICES QWEN4_EP QWEN4_PREFIX_CACHING QWEN4_QSA_METADATA QWEN4_PLE_INDICES QWEN4_PLE_LOOKUP
export QWEN4_IMAGE=main QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=graph-mtp
export QWEN4_MAX_NUM_BATCHED_TOKENS=1024 QWEN4_MAX_NUM_SEQS=4 QWEN4_HOST_MEMORY_GIB=16
```

**公开版基线 64K**　使用 192 块缓存、K=1、默认目标图和 eager 草稿。保持全新的终端环境，沿用脚本的默认选组与调度策略。为了保护测试主机，计时容器另外限制为 12.75 GiB 内存。此处沿用公共参数的 16 GiB，具体差异见[测试条件](performance.md#release-ab)。

```bash
export QWEN4_MAX_MODEL_LEN=65536 QWEN4_NUM_GPU_BLOCKS=192 QWEN4_QSA=auto
./scripts/serve.sh "$MODEL_DIR" --check
```

**历史第二轮 64K**　默认分摊选组。需要对照时改用 `QWEN4_QSA=local`，其他参数保持不变。

```bash
export QWEN4_MAX_MODEL_LEN=65536 QWEN4_NUM_GPU_BLOCKS=72 QWEN4_QSA=auto
./scripts/serve.sh "$MODEL_DIR" --check
```

**第一轮 256K**　[第一轮](performance.md#generic-256k)使用 240 个缓存块，最大长度含 1 个额外调度位置。当前版使用 `local` 可切换到第一轮的独立选组方式，尚未在当前版重测 256K。

```bash
export QWEN4_MAX_MODEL_LEN=262145 QWEN4_NUM_GPU_BLOCKS=240 QWEN4_QSA=local
./scripts/serve.sh "$MODEL_DIR" --check
```

所选配置检查通过且两芯空闲后，用 `./scripts/serve.sh "$MODEL_DIR"` 启动。另开终端按[精度测试说明](../tests/accuracy/README.md#分别验证并发与长上下文)执行 `concurrent`。仅在选择 256K 配置后运行 `long256`。这两项分别测试四条短请求和一条长请求。切换配置前先停止旧服务，确认设备已释放。

重置为双芯专用默认值时，先停止服务，在原终端执行以下命令。保留所选镜像。

```bash
unset QWEN4_GENERIC_FAST QWEN4_GDN_TAIL QWEN4_HC QWEN4_PATH QWEN4_TP QWEN4_MODE QWEN4_PREFILL QWEN4_DEVICES QWEN4_QSA QWEN4_MTP_K QWEN4_MTP_ROUTER QWEN4_MTP_QSA QWEN4_MTP_PREPARE QWEN4_MTP_ARGMAX QWEN4_MTP_DRAFT QWEN4_GDN_ALIGN QWEN4_BATCH_MODE QWEN4_EP QWEN4_PREFIX_CACHING QWEN4_QSA_METADATA QWEN4_PLE_INDICES QWEN4_PLE_LOOKUP
unset QWEN4_MAX_MODEL_LEN QWEN4_MAX_NUM_BATCHED_TOKENS QWEN4_MAX_NUM_SEQS QWEN4_NUM_GPU_BLOCKS QWEN4_HOST_MEMORY_GIB
```

#### 解码模式

图模式下，单条请求的解码可回放 ACLGraph。同一批次有多条请求时自动用 eager 按各请求的页表计算。是否启用 MTP 仍由下表决定。

| 通用路径 QWEN4_MODE | 目标模型 Decode | MTP | 图捕获行数 |
|---|---|---|---|
| `graph-mtp`（关闭 EP 时默认） | ACLGraph | 默认 K=1，实验选项 K=2 至 7 | K+1 |
| `graph` | ACLGraph | 关闭 | 1 |
| `eager-mtp` | eager | 默认 K=1，实验选项 K=2 至 7 | 无 |
| `eager` | eager | 关闭 | 无 |

只想关掉 MTP 时，选择 `QWEN4_PATH=generic QWEN4_MODE=graph`，并清除已导出的 `QWEN4_MTP_*` 选项。此时日志里的 `CompilationMode.NONE` 表示已跳过 `torch.compile`。单请求 Decode 仍用 ACLGraph。在上下文上限超过 2048 的服务中，第一条进入单行回放的请求会打印 `QWEN4_GENERIC_REPLAY 1` 及两种缓存页大小。

```bash
# 仅检查本地文件。选用 release 版本时保留 QWEN4_IMAGE=release
unset QWEN4_GENERIC_FAST QWEN4_GDN_TAIL QWEN4_HC QWEN4_PREFILL QWEN4_DEVICES QWEN4_MODE QWEN4_PATH QWEN4_MTP_K QWEN4_MTP_ROUTER QWEN4_MTP_QSA QWEN4_MTP_PREPARE QWEN4_MTP_ARGMAX QWEN4_MTP_DRAFT QWEN4_GDN_ALIGN QWEN4_BATCH_MODE QWEN4_EP QWEN4_PREFIX_CACHING QWEN4_QSA_METADATA QWEN4_PLE_INDICES QWEN4_PLE_LOOKUP
QWEN4_TP=2 QWEN4_PATH=generic scripts/serve.sh "$MODEL_DIR" --check
```

在空闲双芯上强制使用通用路径可单独执行以下命令。改为 `eager` 可同时关闭图和 MTP 做对照。

```bash
QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=graph-mtp scripts/serve.sh "$MODEL_DIR"
```

**选择每轮的草稿数**　通用路径的 `QWEN4_MTP_K` 默认是 1。以 K=2 为例，草稿模型连续预测两个 token，目标模型一次验证三行。启动前先停掉旧服务，确认芯片空闲。以下命令只对这次启动启用 K=2。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2 scripts/serve.sh "$MODEL_DIR"
```

把 `graph-mtp` 换成 `eager-mtp` 可关闭目标模型图回放。恢复 K=1 时去掉 `QWEN4_MTP_K=2`。显式指定 `QWEN4_PATH=tp2` 时只接受 K=1。关闭 MTP 时请先 `unset QWEN4_MTP_K`。上下文长度和每轮 token 预算都要至少为 K+1。310P 递归算子最多容纳 8 行验证数据，含目标行，故 K 上限为 7。

例如把上面的 `QWEN4_MTP_K=2` 改为 `QWEN4_MTP_K=3` 就能测试三枚草稿。每多一枚都要多做一次草稿计算，并占用更多状态缓存。调大 K 后如果启动提示可用缓存不足，先清除手动指定的 `QWEN4_NUM_GPU_BLOCKS` 并显式设置目标上下文长度，让 vLLM 估算容量。建议用[相同输入](../tests/accuracy/README.md)比较接受率、生成 ID 和实际速度。

**按词表分片选草稿**　默认 `QWEN4_MTP_ARGMAX=full`。通用路径使用 `graph-mtp` 或 `eager-mtp` 时，可试用 `local`。各芯在 NPU 上找出自己分片的最高分和全局 Token ID，交换候选后选出最终草稿。目标模型的验证和概率输出保持原样。TP2 专用路径不接受此选项。

```bash
QWEN4_PATH=generic QWEN4_TP=2 QWEN4_MODE=graph-mtp QWEN4_MTP_K=1 \
  QWEN4_MTP_ARGMAX=local scripts/serve.sh "$MODEL_DIR"
```

首次选词时检查工作进程日志中的 `QWEN4_MTP_LOCAL_ARGMAX` 和 `device=npu`。将 `local` 改回 `full` 可做同配置对照。通信量降低后，局部选词与同步仍有开销，建议同时比较实际 Decode、接受率和生成 ID。

**后续草稿的输入准备**　通用 K≥2 在 `graph-mtp` 和 `eager-mtp` 下默认使用 `QWEN4_MTP_PREPARE=npu`。草稿 ID、拒绝后的长度、位置与缓存槽号在 NPU 上计算，复用目标模型已经排好顺序的设备页表。原有 vLLM 调度、采样结果处理和部分注意力元数据仍需要主机。这个选项不会增加 CPU 工作线程，也不会为草稿模型开启图回放。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2 \
  QWEN4_MTP_PREPARE=npu scripts/serve.sh "$MODEL_DIR"
```

草稿用 eager 执行时，可以把 `npu` 换成 `host` 对照原版。恢复 K=1 或专用路径前，若曾导出该变量，请执行 `unset QWEN4_MTP_PREPARE`。

**单请求草稿图**　`QWEN4_MODE=graph-mtp` 默认只为目标模型回放图。通用路径还可以设置 `QWEN4_MTP_DRAFT=graph`，让草稿模型复用已捕获的计算和当前请求的页表。上下文上限需大于 2048。K 大于 1 时自动选择 `QWEN4_MTP_PREPARE=npu`，请先清除显式设置的 `host`。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2 \
  QWEN4_MTP_DRAFT=graph QWEN4_MTP_QSA=batch QWEN4_MTP_ROUTER=rowwise \
  QWEN4_GDN_ALIGN=tail scripts/serve.sh "$MODEL_DIR"
```

发送一条足够长的续写请求。每种行数预热两次后，日志中应看到 `QWEN4_DRAFT_GRAPH` 和行数。K=2 时一般先看到 3 行和 1 行，再看到 `QWEN4_DRAFT_REUSE`。多请求、预填充、验证长度不足和有填充行的批次继续执行 eager 草稿。只想关闭草稿图时，改用 `QWEN4_MTP_DRAFT=eager`。对比两者的速度时，给 K=2 的两组都显式指定 `QWEN4_MTP_PREPARE=npu`，避免同时改变输入准备方式。

**逐行专家路由**　通用路径的 K≥2 单请求验证图可以对 K+1 行分数分别调用单行 NPU 算子，省去路由分数补齐。仅在 `graph-mtp` 模式下使用以下命令。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2 QWEN4_MTP_ROUTER=rowwise scripts/serve.sh "$MODEL_DIR"
```

默认 `QWEN4_MTP_ROUTER=padded` 沿用原有计算。去掉命令中的 `QWEN4_MTP_ROUTER=rowwise` 即可回退。此选项不改变 Prefill、混合批次、Eager 或 TP2 专用优化。用[混合检索测试](../tests/accuracy/README.md)排查并发输出差异时，请固定镜像、输入和调度参数，同时记录实际分块。

**通用路径的独立实验选项**

|变量|默认值|启用后的行为|
|---|---|---|
|`QWEN4_GDN_ALIGN`|`0`|`1` 让调度器尽量在 64 个 token 的边界结束中间 Prefill 分块，减少尾部逐行递推。`tail` 在此基础上尽量给最后一块留出至少 129 个 token。每步或每请求的有效上限低于 192 时，`tail` 退回 `1`。两种模式都保留 Decode 和草稿验证逻辑。|
|`QWEN4_MTP_QSA`|`serial`|`batch` 适用于通用 `graph-mtp`。每组最多四行验证共用一次压缩键读取和索引打分，各行独立判断哪些位置可见。|
|`QWEN4_QSA_METADATA`|`native`|`device` 仅适用于通用路径。在设备上计算每个 token 属于哪条请求，让同一批中的目标模型层复用缓存写入位置。草稿单独计算。单请求解码图按页刷新行号，每轮重新读取物理页表。重排请求时，原始键的环形缓存只传必需的页号。已在[双芯实测](performance.md#generic-pipe)中核对。设回 `native` 或取消变量即可恢复。|
|`QWEN4_GDN_TAIL`|`0`|设为 `1` 试用[专用 TP2 或通用路径 GDN 尾段融合](#gdn-tail)。与控制调度分块的 `QWEN4_GDN_ALIGN` 分开设置。|
|`QWEN4_HC_PARTIAL`|`0`|专用 TP2 或融合 HC 路径可设为 `1`，分组计算均方以缩小临时张量。会改变浮点求和顺序，需单独评估精度。|
|`QWEN4_BATCH_MODE`|`native`|`replay` 让短请求的并发校验与图回放保留相同的尾组位置。`stable` 减少更换 K 或合批时的舍入差异。它在 NPU 上调整 W8A8 专家投影的行数、共享专家门控的累加方式、PLE 点积的分组和 QSA 的 Softmax 宽度。会增加计算和临时显存。建议先用 `mtp-tail` 对照关闭 MTP 时的输出，再用 `concurrent` 和 `mtp-overlap` 比较短题与长文续写。|

输入 5137 个 token、每步预算 1024 时，单独运行的 `1` 模式通常分成 5 × 1024 + 17。`tail` 改为 4 × 1024 + 896 + 145，避免最后 17 个 token 单独进入小批量专家投影。它只调整分块位置，不填充输入。原来只剩 1 个 token 的尾块保留原样，以便复用 Decode 路径。并发时可能把剩余预算不足的请求推迟到下一步，首个请求仍能推进。分块变化可能改变候选概率，不能保证所有请求逐位相同。

在双芯上单独测试 K=1 批量 QSA 时，请显式指定通用路径。保留 `QWEN4_MTP_K=1`，把 `batch` 换成 `serial` 即可做对照。此选项用于超过 2048 上下文的单请求验证，混合批次继续执行原来的逐请求逻辑。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=1 \
  QWEN4_MTP_QSA=batch scripts/serve.sh "$MODEL_DIR"
```

以下命令在 K=2 模式下同时启用批量 QSA、分块对齐和逐行专家路由。部署到更多芯片时按上文设置 TP 和设备编号。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2 \
  QWEN4_MTP_ROUTER=rowwise QWEN4_MTP_QSA=batch QWEN4_GDN_ALIGN=1 \
  scripts/serve.sh "$MODEL_DIR"
```

要试用尾块调整，把上面命令里的 `QWEN4_GDN_ALIGN=1` 换成 `QWEN4_GDN_ALIGN=tail`。K=1 也可以单独设置这个变量。对照时每次只改一个变量。分块对齐可能让某一步少处理一些 token，仍会受混合请求的实际组成影响。用 `mixed` 分别核对数字、格式和候选概率。要恢复上面的通用 K=2 默认行为，去掉后三个选项。已用 `export` 设置过变量时，先按本节的 `unset` 命令清理。

<a id="generic-k2"></a>
**复现双芯通用 K=2 对照**　下面是本机 310P3 双芯、默认镜像的回归参数。每条请求的 65,536 上限包含生成部分。单独跑过 65,280 个 token 的输入，四并发用的是短题。测试时服务和客户端在同一个断网容器内，日常部署按下方命令从主机访问。请使用干净的终端，只保留模型和镜像配置。

```bash
QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=graph-mtp \
  QWEN4_MTP_K=2 QWEN4_MTP_PREPARE=npu QWEN4_MTP_DRAFT=graph \
  QWEN4_MTP_QSA=batch QWEN4_MTP_ROUTER=rowwise QWEN4_MTP_ARGMAX=full \
  QWEN4_GDN_ALIGN=tail QWEN4_BATCH_MODE=stable \
  QWEN4_MAX_MODEL_LEN=65536 QWEN4_MAX_NUM_BATCHED_TOKENS=1024 \
  QWEN4_MAX_NUM_SEQS=4 QWEN4_NUM_GPU_BLOCKS=192 QWEN4_HOST_MEMORY_GIB=14 \
  scripts/serve.sh "$MODEL_DIR"
```

192 个缓存块和 14 GiB 主机内存上限用于固定本次对照条件。换机器时可去掉这两个变量，保留显式上下文参数，让 vLLM 自动估算缓存并恢复脚本的内存默认值。启动完成后在另一个终端运行以下命令。

```bash
python3 -B -m tests.accuracy run concurrent --profile generic --allow-inference
python3 -B -m tests.accuracy run mixed-digits --profile generic --allow-inference
python3 -B -m tests.accuracy.stream --allow-inference --k 2 --prompt 7936 --output 256 --repeat 3 --save
```

确认工作进程日志里出现 `QWEN4_GENERIC_REPLAY`、宽度 3 和 1 的 `QWEN4_DRAFT_GRAPH` 以及 `QWEN4_DRAFT_REUSE`。对照分片选词时，停止服务，等芯片释放后，只改成 `QWEN4_MTP_ARGMAX=local` 并重复同一组命令。比较[两份流式报告](../tests/accuracy/README.md#离线比较两份报告)时加 `--atol 0 --timings`。每步的生成 ID、候选 ID 和对数概率都相同，才会列出首包、Decode 和整条请求耗时的变化。

**怎么选 K**　用相同的输入、输出长度和采样设置，先看首包时间 `ttft_s` 和整条请求耗时 `elapsed_s`，再看 `decode_tps`。长文检索只需要回答几个数字时，额外的草稿计算可能让首包变慢，建议也对照一次关闭 MTP 的 `QWEN4_MODE=graph`。关闭时去掉服务命令中的所有 `QWEN4_MTP_*` 选项，测试客户端用 `--k 0`。长篇续写更容易从较高的 Decode 吞吐中受益。

`QWEN4_PREFILL` 用于专用 TP2 的 P96、P96-base 或 P101。通用模式请保持该变量未设置。兼容旧命令中的 `QWEN4_PREFILL=eager`，它要求通用模式同时关闭图和 MTP。恢复双芯专用配置见下方重置命令。

[启动前检查](../scripts/internal/weights.py)按已校验的模型配置判断能否分片。当前模型有 16 个注意力头，要求能被 TP 整除。2 个 KV 头可按组复制，GDN 的 16 个键头、32 个值头及专家层宽度也要能整分。所以 TP8 每芯分到 2 个查询头，TP16 每芯 1 个。TP3、TP6 和 TP32 等配置会被拒绝。其他并行方式如 PP 或 DP 不在此脚本的范围内。

以下以 TP8 为例。先按上方命令重置此前导出的调度变量。两芯主机也可运行 `--check`，它不测试设备可见性、PCIe 拓扑、HCCL 通信、内存容量或整模精度。

```bash
unset QWEN4_GENERIC_FAST QWEN4_GDN_TAIL QWEN4_HC QWEN4_PREFILL QWEN4_DEVICES QWEN4_MODE QWEN4_PATH QWEN4_MTP_K QWEN4_MTP_ROUTER QWEN4_MTP_QSA QWEN4_MTP_PREPARE QWEN4_MTP_ARGMAX QWEN4_MTP_DRAFT QWEN4_GDN_ALIGN QWEN4_BATCH_MODE QWEN4_EP QWEN4_PREFIX_CACHING QWEN4_QSA_METADATA QWEN4_PLE_INDICES QWEN4_PLE_LOOKUP
QWEN4_TP=8 scripts/serve.sh "$MODEL_DIR" --check
```

如果已有本地镜像，还可用 [CPU 多进程测试](../scripts/internal/check_tp.py)先检查通信顺序和分片逻辑。无需权重或 NPU，单次启动一个断网容器，最多使用 2 核和 2 GiB 内存。

```bash
scripts/check_cpu.sh --tp 8
# 已有 release 镜像时也可运行
QWEN4_IMAGE=release scripts/check_cpu.sh --tp 8
```

`--tp` 可选 2、4、8、16。两套本地 x86-64 镜像均通过这四组 CPU/Gloo 测试。测试使用合成张量，按固定模型对应的页长 1152、640、384、256 构造缓存，跨进程交换 QSA 组号、合并 PLE 嵌入和专家输出，并检查草稿选词。还会核对同分时的顺序、混合请求的注意力输出和缓存写入。在 TP16 的 64K 末尾，256 行由各进程独立计算，512 行才够每个进程分到一个 32 行的块。该检查无需 NPU，不能验证实卡的 HCCL 连通性、精度或速度。

确认同一台主机有足够的空闲芯片、主机内存和可用的跨芯 HCCL 通信后再启动。默认设备编号从 0 连续递增到 TP 减一。可用 `QWEN4_DEVICES` 指定顺序，数量必须等于 TP，不能重复。

```bash
# 示例任选一条，每次仅启动一个服务
QWEN4_TP=8 scripts/serve.sh "$MODEL_DIR"
QWEN4_TP=4 QWEN4_DEVICES=2,3,0,1 scripts/serve.sh "$MODEL_DIR"
```

首次上机建议先用默认短上下文确认服务能启动，再按上文测试长输入和并发。如果启动卡在通信初始化，先确认容器能看到全部芯片，并在目标机检查同一组设备的 HCCL AllReduce 和 AllGather。如果只有长输入卡住，保持其他参数不变，用 `QWEN4_QSA=local` 重启对照。它只关闭稀疏选组的额外 AllGather，模型本身仍需跨芯通信。排查图捕获或 MTP 时，可依次尝试 `QWEN4_MODE=eager`、`eager-mtp`、`graph-mtp`，每次先停旧服务并确认芯片已释放。

更多工作进程可能超出默认 18 GiB 容器内存上限。仅在通用路径下，可按主机预算用 `QWEN4_HOST_MEMORY_GIB` 指定正整数 GiB 上限，仍禁用容器交换。没有实测的多芯容量建议。失败时先停止容器，确认设备释放，清除上述变量后再用默认双芯命令恢复。脚本不会在启动失败时自动占用其他芯片。

### 可选的 P101 构建（仅默认镜像）

默认路线可跳过本节。先阅读 [CANN 许可](../csrc/moe/prefill/LICENSE)。在本地准备 [ops-transformer 固定版本](https://atomgit.com/cann/ops-transformer/tree/026e530aebf4d77a41bf2eeb8d0dfff32d9ee6ce)，将下方路径换成源码根目录。准备命令只读挂载其中的 `gmm/quant_grouped_matmul_dequant/op_kernel`，校验八个头文件，在容器临时目录修改副本，编译并核对[两个额外内核](../configs/moe.sha256)。不会下载源码或修改已安装的 CANN。

```bash
CANN_OPS_TRANSFORMER="$HOME/src/ops-transformer" QWEN4_PREFILL=p101 scripts/prepare.sh "$MODEL_DIR"
```

核验通过且两芯空闲后，单独运行 `QWEN4_PREFILL=p101 scripts/serve.sh "$MODEL_DIR"`。该构建也支持 P96。重新执行默认准备步骤会切回仅含基础内核的构建，缺少可选内核时启动 P101 会报错。

前台运行。第二个终端可用 `docker logs -f qwen4-310p` 查看加载和图捕获进度。宿主端口只发布到 127.0.0.1，接口默认无认证。脚本不提供生产级鉴权、资源监控或自动重启。默认限制容器内存 18 GiB，禁用容器交换，设置共享内存上限 16 GiB。加载时同时观察 `docker stats qwen4-310p`、`vmstat 1`、`npu-smi info`。出现持续换页、设备异常或宿主可用内存低于 2 GiB 时立即停止。

| 双芯默认参数 | 用途 |
|---|---|
| TP2、单序列、关闭前缀缓存 | 压缩状态池与连续逻辑页依赖这些条件 |
| 262145 最大长度、240 块、4096 分块 | 262144 的输入输出总预算，额外 1 个内部调度槽保留给采样 |
| 同步调度 | 避免 EOS 后多发起一轮草稿验证 |
| FULL_DECODE_ONLY、捕获大小 2、MTP 1 | 主模型验证一对 token，草稿权重常驻 |
| 语言模型模式、FP16、ascend 量化 | 本配置只面向文本和指定 W8A8 权重 |

服务用[挂载清单](../configs/mounts.txt)将当前分支文件只读挂到固定镜像中的对应模块，另挂载补丁结果和已核验内核。单独安装 Python 包无法复现这条路径。

## 验证接口与停止

在第二个终端进入同一仓库根目录执行以下命令。脚本只连接本机，最长等待 30 分钟就绪，再检查模型 ID 和短请求，生成超时为 180 秒。

```bash
python3 scripts/smoke.py
```

出现 `OK: qwen4 answered 42` 才算本机短请求验收通过。若容器已退出，无需等待超时，直接检查第一个终端。健康检查成功但回答异常时，保留脱敏日志并核实权重和推理参数。下列手动请求可选。

```bash
curl --noproxy 127.0.0.1 --max-time 180 -fsS http://127.0.0.1:8000/health
curl --noproxy 127.0.0.1 --max-time 180 -fsS http://127.0.0.1:8000/v1/models
curl --noproxy 127.0.0.1 --max-time 180 -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"只回答数字，17 加 25 等于多少？"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

若已配置本机回环地址绕过代理并安装 OpenAI Python SDK，也可从客户端调用。

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
reply = client.chat.completions.create(
    model="qwen4", temperature=0, max_tokens=32,
    messages=[{"role": "user", "content": "只回答数字，17 加 25 等于多少？"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(reply.choices[0].message.content)
```

测试结束后停止服务并确认所有芯片恢复空闲。主动停服时仍可能出现 `EngineDeadError` 和清理警告，详见[已知问题](performance.md)。

```bash
docker stop -t 60 qwen4-310p
npu-smi info
```

## 常见问题

- **镜像无法找到或缺少 ccec、算子生成脚本**。检查镜像 ID 和架构。需要包含编译树的指定镜像。不要跳过摘要校验。
- **插件报 `has no attribute 'register'`**。本仓库的 `vllm_ascend/` 只含适配文件，没有顶层入口。真正的入口来自固定源码的 `vllm_ascend/__init__.py`。检查是否指定了错误的 `VLLM_ASCEND_SRC`，还原修改过的镜像配置和校验脚本，按[源码准备步骤](#release-源码如何准备)重新准备。
- **release 缺少 `__init__.py` 或报 `NoneType ... origin`**。正确入口是 `build/qwen4-release/ascend/__init__.py`。若先前忽略了校验失败，恢复原脚本并执行完整的 `./scripts/prepare.sh "$MODEL_DIR"`。请勿手工补空文件。
- **已经完整准备过，后来入口丢了**。在仓库根目录设置 `export QWEN4_IMAGE=release`，确认 `VLLM_ASCEND_SRC` 指向固定源码根目录，默认使用 `build/vllm-ascend-7cb14fdba`。运行 `./scripts/serve.sh "$MODEL_DIR" --check`。若入口缺失、为空、误建成目录，或旧版构建缺少镜像记录，检查和正常启动都会尝试一次离线重建。新目录通过包、原生扩展和算子校验后才切换链接。重建失败会保留旧目录并停止。若 `build/qwen4-release` 是普通目录而非脚本生成的链接，先将它移到别处保留备份，再重新准备。
- **原生扩展不匹配**。如果看到 `Python ABI` 或 `ELF architecture` 报错，请核对镜像架构、镜像版本和容器中的 Python。不要复制其他机器的扩展文件。选用受支持的本机镜像重新准备。
- **多项校验失败**。先看第一项的文件名和阶段。`Overlay sources` 与 `Kernel sources` 对应仓库文件，检查分支、文件完整性和换行符。`Model metadata` 对应模型快照。`Compiled artifacts` 或 `Native artifact check` 对应本机构建结果，确认镜像与构建目录匹配后重新准备。不要跳过检查或用失败产物改写仓库清单。
- **模型 SHA 不同**。核对 revision、索引、分词器和模型文件来源。先取得相同版本，避免覆盖已验证目录。
- **找不到 /hc 或设备算子**。重新构建并从仓库根目录运行启动脚本，核对容器只读挂载。不要直接执行裸 `vllm serve`。
- **OOM、HCCL 或设备占用错误**。先确认服务退出、所选芯片空闲、容器 runtime 和 cgroup 限制生效。不要并行启动第二份实例。
- **输出异常或退出超时**。记录提交、模型校验、脱敏后的最小复现输入和日志。停止容器并核对所有芯片恢复空闲，再决定是否重启。不要将仅一次正确回答视为长上下文质量证明。
