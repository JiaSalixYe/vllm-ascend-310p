# 在昇腾 310P 上部署 Qwen4-35B-A3B W8A8

本指南适用于 `demo-qwen4-35b-a3b-w8a8` 分支。Docker 服务默认一次处理一个文本请求，使用指定的专家 W8A8 权重和 FP16 计算。一张 Atlas 300I Duo 有两颗 310P3，默认以 TP2 运行。不要混用原始 FP16 或其他量化权重。

[1 环境](#版本和容量) · [2 代码](#获取代码) · [3 镜像](#获取基础镜像) · [手动下载 vLLM-Ascend](#release-source) · [4 权重](#下载模型) · [5 准备](#编译与离线检查) · [6 启动](#启动服务) · [7 验收](#验证接口与停止)

**先确认镜像可用，再下载约 79 GiB 权重。** 已有镜像和权重的用户可以从[编译与离线检查](#编译与离线检查)开始。升级后请重新构建。

| 你的环境 | 准备前的选择 |
|---|---|
| x86-64，一张双芯卡 | 使用默认镜像和专用 TP2，无需设置额外变量。另有[通用路径实测配置](#generic-tp2-test) |
| 只能取得 [nightly-releases-v0.34.0-310p](#release) | 在同一终端导出 `QWEN4_IMAGE=release`，首次准备时自动获取源码，也可以[手动下载](#release-source)。支持 MTP K=1 |
| [ARM64](#主机架构) | 用相同命令在目标机选择原生镜像并编译。release 已在 ARM64 虚拟机中进行无卡验证，尚未验证 ARM 实机推理 |
| [单机 4、8 或 16 芯](#multi-chip) | 例如四芯执行 `export QWEN4_TP=4`，保持 `QWEN4_PREFILL` 未设置。通用路径仅在双芯上跑过推理 |

架构、镜像、芯片数分别选择。ARM64 和多芯通用路径均为实验性适配。启动前先通过离线检查，启动后再从宿主机[验证接口](#验证接口与停止)。实测范围和已知限制见[验证记录](performance.md)。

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
| aarch64 | linux/arm64 | 实验性。QEMU 全系统模拟下使用 ARM64 Docker 和 release 镜像验证构建和挂载。未接入 310P |

ARM64 主机需安装本机架构的驱动及 Ascend Docker Runtime。升级后请在目标机上重新运行 `./scripts/prepare.sh "$MODEL_DIR"`。脚本自动选择架构，release 的原生扩展与目标镜像中的原件核对。镜像仍须包含固定提交的源码和 310P 算子编译树。

- **x86-64** 沿用仓库中按镜像固定的编译产物 SHA-256。
- **ARM64** 使用相同的源码校验。脚本在两个干净的断网容器中依次编译，检查 AiCore 文件格式和 GDN 元数据，并逐文件比较两次的摘要。两次一致才切换构建目录，因此准备时间会更长。后续启动按构建目录内的 `arm64-*.sha256` 和 `.build` 记录核对文件、镜像与源码。换机后请重新构建，不要复制本地校验清单。

本地记录能检测文件变化和编译结果不稳定，不能证明算子精度或防止产物和记录被同时篡改。请使用可信的源码与构建目录。ARM 实机还需要验证驱动、设备通信和推理。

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

**验证范围**　x86-64 已完成离线构建。两套镜像各通过 35 项 CPU 测试、TP2/4/8 多进程 CPU 测试及 TP2/4/8/16 挂载预检。最近一次 GDN 尾块修复前，在 Atlas 300I Duo 上用此镜像分别跑过专用和通用 TP2，两组均启用目标模型 ACLGraph 和 MTP K=1。12 个请求均通过各自的回归检查（其中 7 个边界样例只检查一致性和重复），259 个输出 Token ID 和逐步 Top-5 对数概率一致。修复后尚未用 release 重跑双芯推理，详见[验证记录](performance.md)。

**ARM64 无卡环境**　QEMU 虚拟机运行 Linux 5.15.0-208-generic、Docker 29.1.3、overlayfs 和 runc。首选 ARM64 镜像内为 CANN 9.3.0.P031、Python 3.12.13、torch 2.13.0+cpu、torch-npu 2.13.0.post1+dev20261216、transformers 5.19.0、vLLM 0.34.0+empty 和 vLLM-Ascend 0.34.0rc2.dev199+g5ff8a733c。

使用上述 ARM64 镜像从空构建目录执行 `prepare.sh --offline`，21 个权重分片、两轮独立编译、35 项 CPU 测试和 TP2/4/8/16 容器挂载检查通过。测试进程检测到转置矩阵乘法异常，自动关闭了 MKLDNN。TP2 的 CPU/Gloo 测试也通过。另用只缺少 `ascend/__init__.py` 的副本运行 `serve.sh --check`，重建后入口文件与固定源码逐字节相同，再次检查不会重复编译。真实 ARM 主机上的 NPU 推理仍待验证。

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

**通过标准**　看到 `Verified shard 21/21`、35 个 CPU 测试通过和最后一行 `Preparation passed`。首次及重新准备时逐字节读取约 79 GiB，耗时取决于磁盘和 CPU。失败会中止，请勿直接启动。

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

脚本在临时目录中校验 vLLM 原文件，应用 MTP 隐藏状态补丁，编译 6 个 HC 内核、2 个 GDN 内核和 6 个 Prefill 内核并核对二进制及元数据。校验通过后，默认镜像切换 `build/qwen4-current`，release 镜像单独切换 `build/qwen4-release`。不改镜像，不向宿主机安装算子。修改内核、切换分支或换机器后重新构建。执行期间请勿修改工作树。

启动脚本只接受模型目录和可选的第二个参数 `--check`。拼写错误或多余参数会以状态码 2 退出。默认只提供模型目录会启动双芯服务。

构建和启动前均按 [overlay.sha256](../configs/overlay.sha256) 校验挂载清单和 Python 适配文件，并按 [kernels.sha256](../configs/kernels.sha256) 校验算子源码。构建输出按[主机架构](#主机架构)选择校验方法，文件范围见[默认清单](../configs/artifacts.sha256)或 [release 清单](../configs/artifacts-release.sha256)，包括 14 个内核、2 份元数据、打补丁后的 `model.py` 和 4 个 HC Python 文件。校验失败时先检查源码版本和文件差异，再重新构建。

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

<a id="multi-chip"></a>
### 通用多芯路径（实验性）

`QWEN4_TP` 指定单机参与一次推理的芯片数。一张 Atlas 300I Duo 有两颗芯片。默认值为 2。只有两条执行路径，多芯共用同一份实现。详见[双芯一致性与已知限制](performance.md)。

| 模式 | QWEN4_TP | 执行方式 | 验证范围 |
|---|---|---|---|
| 双芯优化 | 2 | 图回放、MTP K=1、紧凑状态页 | 默认镜像已完成双芯性能对照 |
| 通用 | 4、8、16，或显式指定 2 | 默认目标模型 Decode 图回放、MTP K=1、普通状态页，长度、分块和并发[可配置](#scheduling) | 默认镜像强制通用 TP2，当前版分别测过 64K 和四条短请求并发，第一轮测过 256K。四芯及以上仅做离线检查 |

默认 `QWEN4_PATH=auto`。TP2 不改调度参数时使用专用优化。TP 大于 2 或显式设置下方任一调度参数时，自动走通用路径。强制使用通用路径时请先清除专用模式变量。两条路径可以复用对应镜像的同一份基础构建。通用路径使用原生草稿输出层，草稿模型保持 eager，只有目标模型在解码时回放图。

<a id="scheduling"></a>
#### 自定义上下文、Prefill 和并发

只设置要改的项即可。下表给出通用路径的默认值。TP2 专用优化仍保留 256K 总预算、4,096 分块、单序列和 240 块缓存。显式指定 `QWEN4_PATH=tp2` 与自定义参数冲突时，脚本会报错并退出。

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `QWEN4_MAX_MODEL_LEN` | 9216 | 每条请求的输入和输出总长度，对应 `--max-model-len` |
| `QWEN4_MAX_NUM_BATCHED_TOKENS` | 256 | 每轮调度的总 token 预算，影响 Prefill 分块。至少覆盖并发序列数 |
| `QWEN4_MAX_NUM_SEQS` | 1 | 每轮最多调度的序列数，实际并发还取决于剩余显存和各请求长度 |
| `QWEN4_NUM_GPU_BLOCKS` | 原配置 64，自定义时 `auto` | 默认保留原有缓存布局。改动上述任一项后由 vLLM 按显存估算缓存，也可以指定正整数块数 |

通用路径默认使用 `QWEN4_QSA=auto`，在长输入中按 TP 组分摊 [QSA 选组](architecture.md#通用分页-prefill)。需要对照精度或排查通信开销时，在启动前执行 `export QWEN4_QSA=local`，重启后各芯独立选组。执行 `unset QWEN4_QSA` 并重启可恢复默认行为。该开关不改变调度参数或 TP2 专用路径，双芯上做通用对照时还需指定 `QWEN4_PATH=generic`。

例如在四芯上设置 32K 上下文、每轮 1,024 tokens、最多四条序列。在同一终端执行，已有镜像和权重时先按上文完成准备。

```bash
unset QWEN4_PATH QWEN4_PREFILL QWEN4_DEVICES QWEN4_NUM_GPU_BLOCKS QWEN4_MODE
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

<a id="generic-tp2-test"></a>
#### 双芯通用路径实测配置

以下为[两轮性能对照](performance.md#generic-results)所用的两组配置。先用默认镜像完成准备。在同一终端设置公共参数，然后按需要选择一组。缓存块数是本机实测值，换机器时建议先用 `QWEN4_NUM_GPU_BLOCKS=auto` 评估容量。

```bash
unset QWEN4_PREFILL QWEN4_DEVICES
export QWEN4_IMAGE=main QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=graph-mtp
export QWEN4_MAX_NUM_BATCHED_TOKENS=1024 QWEN4_MAX_NUM_SEQS=4 QWEN4_HOST_MEMORY_GIB=16
```

**当前版 64K**　默认分摊选组。需要对照时改用 `QWEN4_QSA=local`，其他参数保持不变。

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
unset QWEN4_PATH QWEN4_TP QWEN4_MODE QWEN4_PREFILL QWEN4_DEVICES QWEN4_QSA
unset QWEN4_MAX_MODEL_LEN QWEN4_MAX_NUM_BATCHED_TOKENS QWEN4_MAX_NUM_SEQS QWEN4_NUM_GPU_BLOCKS QWEN4_HOST_MEMORY_GIB
```

#### 解码模式

图模式下，单条请求的解码可回放 ACLGraph。同一批次有多条请求时自动用 eager 按各请求的页表计算。是否启用 MTP 仍由下表决定。

| 通用路径 QWEN4_MODE | 目标模型 Decode | MTP | 图捕获行数 |
|---|---|---|---|
| `graph-mtp`（默认） | ACLGraph | K=1 | 2 |
| `graph` | ACLGraph | 关闭 | 1 |
| `eager-mtp` | eager | K=1 | 无 |
| `eager` | eager | 关闭 | 无 |

```bash
# 仅检查本地文件。选用 release 版本时保留 QWEN4_IMAGE=release
unset QWEN4_PREFILL QWEN4_DEVICES QWEN4_MODE QWEN4_PATH
QWEN4_TP=2 QWEN4_PATH=generic scripts/serve.sh "$MODEL_DIR" --check
```

在空闲双芯上强制使用通用路径可单独执行以下命令。改为 `eager` 可同时关闭图和 MTP 做对照。

```bash
QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=graph-mtp scripts/serve.sh "$MODEL_DIR"
```

`QWEN4_PREFILL` 用于专用 TP2 的 P96、P96-base 或 P101。通用模式请保持该变量未设置。兼容旧命令中的 `QWEN4_PREFILL=eager`，它要求通用模式同时关闭图和 MTP。恢复双芯专用配置见下方重置命令。

[启动前检查](../scripts/internal/weights.py)按已校验的模型配置判断能否分片。当前模型有 16 个注意力头，要求能被 TP 整除。2 个 KV 头可按组复制，GDN 的 16 个键头、32 个值头及专家层宽度也要能整分。所以 TP8 每芯分到 2 个查询头，TP16 每芯 1 个。TP3、TP6 和 TP32 等配置会被拒绝。其他并行方式如 PP 或 DP 不在此脚本的范围内。

以下以 TP8 为例。先按上方命令重置此前导出的调度变量。两芯主机也可运行 `--check`，它不测试设备可见性、PCIe 拓扑、HCCL 通信、内存容量或整模精度。

```bash
unset QWEN4_PREFILL QWEN4_DEVICES QWEN4_MODE QWEN4_PATH
QWEN4_TP=8 scripts/serve.sh "$MODEL_DIR" --check
```

如果已有本地镜像，还可用 [CPU 多进程测试](../scripts/internal/check_tp.py)先检查通信顺序和分片逻辑。无需权重或 NPU，单次启动一个断网容器，最多使用 2 核和 2 GiB 内存。

```bash
scripts/check_cpu.sh --tp 8
# 已有 release 镜像时也可运行
QWEN4_IMAGE=release scripts/check_cpu.sh --tp 8
```

`--tp` 可选 2、4、8。两套 x86-64 镜像均通过这三组测试。测试用 Gloo 实际交换组号，对比同分和非同分输入、64K 末尾的 256 行、混合请求的注意力输出和缓存写入，再合并各进程查到的 PLE 嵌入。输入为合成张量，未加载整模。TP16 仅做分片和单进程模拟检查。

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
- **已经完整准备过，后来入口丢了**。在仓库根目录设置 `export QWEN4_IMAGE=release`，确认 `VLLM_ASCEND_SRC` 指向固定源码根目录，默认使用 `build/vllm-ascend-7cb14fdba`。运行 `./scripts/serve.sh "$MODEL_DIR" --check`。若入口缺失、为空、误建成目录，或旧版 ARM64 构建缺少镜像记录，检查和正常启动都会尝试一次离线重建。新目录通过包、原生扩展和算子校验后才切换链接。重建失败会保留旧目录并停止。若 `build/qwen4-release` 是普通目录而非脚本生成的链接，先将它移到别处保留备份，再重新准备。
- **原生扩展不匹配**。如果看到 `Python ABI` 或 `ELF architecture` 报错，请核对镜像架构、镜像版本和容器中的 Python。不要复制其他机器的扩展文件。选用受支持的本机镜像重新准备。
- **多项校验失败**。先看第一项的文件名和阶段。`Overlay sources` 与 `Kernel sources` 对应仓库文件，检查分支、文件完整性和换行符。`Model metadata` 对应模型快照。`Compiled artifacts` 或 `ARM64 artifact check` 对应本机构建结果，确认镜像与构建目录匹配后重新准备。不要跳过检查或用失败产物改写仓库清单。
- **模型 SHA 不同**。核对 revision、索引、分词器和模型文件来源。先取得相同版本，避免覆盖已验证目录。
- **找不到 /hc 或设备算子**。重新构建并从仓库根目录运行启动脚本，核对容器只读挂载。不要直接执行裸 `vllm serve`。
- **OOM、HCCL 或设备占用错误**。先确认服务退出、所选芯片空闲、容器 runtime 和 cgroup 限制生效。不要并行启动第二份实例。
- **输出异常或退出超时**。记录提交、模型校验、脱敏后的最小复现输入和日志。停止容器并核对所有芯片恢复空闲，再决定是否重启。不要将仅一次正确回答视为长上下文质量证明。
