# 公共文档缓存正确性评测

从已有的跨 Agent 公共文档实验迁入了六类双轮工具任务、原始判分器，以及原生运行证据。每道题先让模型调用工具读取指定文档，再让它从两条公开事实中选出回答问题的一条，填写对应工具的实体和值。六类任务覆盖发布计划、留存期、兼容版本、维护窗口、项目联系人及队列路由。文档和标识符由原实验程序生成。

## 运行和判分

在本目录下用 Python 3.10+ 执行。离线核验和外部输出判分只用标准库。

```sh
python evaluate.py verify
python evaluate.py score --split development predictions.jsonl
```

`predictions.jsonl` 每行包含 `case_id`、第一轮模型返回的 `read_call` 和第二轮返回的 `record_call`。工具调用对象由 `tool`、`arguments` 两个字段组成。生成截断、解析失败或缺失的一轮可以填 `null`。脚本按完整工作负载计算分母，另报实际提交的观察数，拒绝重复和未知 ID。每题的两轮都必须正确，字段名、值及类型须通过原始工具判分。工具均为本地函数。

在新服务器上运行完整重算参考基线时，安装与服务器 CUDA 匹配的 PyTorch、Transformers（本地模型入口以 5.5.0 做过 CPU 接口验证）、SentencePiece，并准备带 chat template 的本地 Mistral-Instruct 模型。挂载 PEFT 适配器时另需安装与 Transformers 兼容的 PEFT。输出路径必须尚不存在。

```sh
python evaluate.py run --split development --model /models/Mistral-7B-Instruct-v0.2 --device cuda --out development-predictions.jsonl
python evaluate.py score --split development development-predictions.jsonl
```

参考入口分别生成两次调用，第二次推理读取刚才正确调用所返回的文档。两个请求都完整计算提示，两轮之间不传递 KV。可用 `--adapter /path/to/adapter` 加载已有适配器。这个入口采用新的普通指令提示，供新服务器建立自己的正确性基线。原生 CacheSlide 的时序、跨请求命中和速度需要在目标后端另行测量。

## 原始结果

| 归档评测 | 样本与结果 | 判定范围 |
| --- | --- | --- |
| v9 开发，全重算 | 48/48，两轮均正确 | 通过原门槛，总数至少 44/48，六类各至少 7/8 |
| v9 留出，全重算 | 136/144，两轮均正确 | 未达到总数 138/144 及每类 23/24 的门槛。维护窗口、发布计划各 21/24 |
| v15 正常 A→B，共享文档 | 独立的 1 例。B 与全重算生成的 token 序列相同 | B 读取 A 同代写入的 32 个 KV 页，在 30 层各复用 34 个文档行。该例节省 1,020 个 token-layer |

另一次开发阶段的 5 例回执中，WCA 自由生成答对 4/5，严格前缀 5/5，全重算前、后对照均为 5/5。该次评测采用独立的实验条件，和上面的普通 v15 单例、v9 质量集均分开记录。正式规划的 400 例在这次归档时已观察 0 例。两机同一份审计文件的摘要与逐例正确性布尔值复算后记录在 `evidence/five_case_controls.json`。

v9 两组使用 Mistral-7B-Instruct-v0.2 和原研究已有适配器。开发及留出的普通题目现均已公开，新研究需要独立测试集才能声称盲测。跨 Agent 案例使用 v15，和 v9 的 192 题分开计算。一次原生命中仅支持这个案例的缓存路径及正确性结论。

## 来源与核验范围

- `workloads/` 保存原 v9 的 192 道任务，仅保留普通问题、公共文档及身份和校验字段。每份导出文件和单篇文档都有 SHA-256。
- `tool_rules.py` 为原项目离线工具和判分实现的逐字副本，SHA-256 为 `d8eede300bc39c78ab2a90c4a07fff49f071abea1935f96240d9a56cf752d2ae`。
- `evidence/development.json` 和 `evidence/holdout.json` 保存去标识化的分类计数，原模型、适配器及 CacheSlide 版本信息，以及原始题集、生成回执、摘要与独立审计的文件指纹。迁移时按原始输出文字重新解析两轮调用，重新判分并逐题对账，验证原生记录确为全重算。
- `evidence/benign_cross_agent.json` 来自原研究已完成的正常跨 Agent 审计。本次核对同一引擎和页池、A 写入与 B 读取的页清单摘要、逐层复用行数、三次工具返回及 B 与全重算的生成摘要。这里保留去标识化结果。
- `evaluate.py verify` 可复查公开工作负载摘要、分母、门槛和逐层算术。重跑原始模型、复核私有原始生成记录和磁盘 KV 页需要相应模型、适配器、原引擎和归档文件。
