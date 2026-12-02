# KV-Dance 中的 CacheSlide

## 来源和改动

CacheSlide 的 CoPE/LoRA 训练、CCPE 校准、分层 KV 缓存、vLLM 适配、数据准备脚本和上游测试来自 SJTU Storage Lab 的 CacheSlide。论文作者及引用格式见本目录 README 的 BibTeX。上游源码使用 Apache License 2.0，本目录保留许可证和原项目说明。[上游项目](https://github.com/SJTU-Storage-Lab/CacheSlide) · [上游基线提交](https://github.com/SJTU-Storage-Lab/CacheSlide/commit/757de2bddca28c8a1c28bc0b0891fa5e81cf1143) · [许可证](../LICENSE)

| 来源 | 本目录采用的实现 |
| --- | --- |
| 上游 `757de2bddca28c8a1c28bc0b0891fa5e81cf1143` | 面向 vLLM 的推理适配、独立训练器、评测及数据准备的完整上游基线 |
| 本组 `0d0af90d8a921f6cac0626ea40a3a5c6a489301b` | 同一模型上按实际 token 前缀复用 KV 的对照，记录复用 token 数、逐层重算行数和填充成本 |
| 本组 `bf4f483b139d0521e95e557b188296b44e8270b8` | 在 vLLM 完成预热后挂载 CacheSlide runner，包含前一行的对照实现 |
| 同一提交之上的设备修复 | 创建 CCPE 索引时选取对应 profile 张量的设备，支持运行时默认设备和 profile 存储设备不同的场景 |

KV-Dance 整合时将严格前缀对照的候选分组和底层 KV 页键都绑定到请求的 `namespace`。同一命名空间内的多个任务可以复用相同前缀。两个命名空间分别存储。严格前缀页键和候选分组采用 v2 格式，迁移后需要重新填充缓存。常规 CacheSlide 模式沿用上游缓存键规则。

## 在新服务器上使用

从仓库执行 `cd cacheslide`。用 Python 3.12 创建虚拟环境，安装本目录的训练依赖。GPU 服务器需安装与自身 CUDA 环境匹配的 PyTorch。上游固定的 vLLM 运行时为 0.29.0，训练与原生引擎可以分别配置环境。

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[paper,test]'
python -m pytest -q
```

训练的起点是官方 Mistral-7B-Instruct-v0.2 权重。下载程序按清单检查分片和数据。可通过环境变量 `ASSET_ROOT` 指定资产目录。下面的命令执行仓库默认的 20 步流水线校验，使用单张 GPU。

```bash
python scripts/run_paper_pretraining.py \
  --download --asset-root "${ASSET_ROOT:?set ASSET_ROOT to a model and data directory}" \
  --output ./runs/hotpot-pilot --device cuda:0
```

正式训练应另行确定训练 token 数、独立验证集、训练步数和评估频率，通过 `--config` 指定设置。训练器冻结主干，更新 CoPE 和 attention LoRA，支持 BF16、梯度检查点和优化器恢复。NLL、最终 adapter、独立生成评测结果及模型版本应与本次运行关联保存。比较缓存收益时，在同一模型与同一评测集上分别运行完整重算、严格前缀及 CacheSlide，记录命中、回退、离线延迟和逐题答案。流式 TTFT 需要单独测量。当前训练器在一个设备上运行；跨 GPU 或多节点训练仍需工程实现。[继续预训练](continued_pretraining.md) · [数据准备](hotpot_data_preparation.md) · [生成评测](reproduction_reporting.md)

## 本次迁移验证

在 macOS arm64 本地运行 Python 3.12、PyTorch 2.13.0 和 safetensors 0.8.0。从 GitHub 重新克隆后，将环境变量 `CACHESLIDE_VLLM_SOURCE` 指向 vLLM 提交 `98dff2a81d747d1dba01a47f939f48c3526d4206` 的源码，完整套件 594 项通过，一项 CUDA 测试跳过。测试覆盖训练和恢复、权重和分片校验、独立数据准备、前缀缓存作用域、设备索引、引擎接口和逐层解码匹配。Ruff 0.16.7 对源码、测试和 benchmark 的检查全部通过。

另外通过 `run_cacheslide_benchmark.sh --smoke` 在随机小模型上实跑训练、校准、缓存填充和解码。15 次请求中有 4 次命中缓存，位置变化的一组输入触发了完整重算。该记录仅用于验证组件连接。迁移目标服务器上的 7B adapter、独立任务质量、GPU 显存与吞吐、原生 vLLM 时延仍待实测。[上游复现记录](reproduction_status.md)
