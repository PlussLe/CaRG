# From Historical Queries to Actionable Rubrics: Category-Aware Rubric Generation for Local-Life Search

本项目为论文 **"From Historical Queries to Actionable Rubrics: Category-Aware Rubric Generation for Local-Life Search"** 的代码仓库。

该项目利用 query 的类目信息生成 rubric candidate pool，从而辅助 target query 的 rubric 生成。

> **注意**：由于隐私原因，本项目使用的数据与 output 并不公开，已去除 API Key 以及涉及隐私的内容等，框架以及 prompt 等保留供复现使用。此外，由于隐私问题，在 prompt 中使用 `--` 与 `<模型回答说明>` 来隐去对应的平台名称与平台内部模型回答说明。

---

## CaRG 两阶段流程

### 第一阶段：构建通用与类目专属评估维度候选池

> Construction of general and category-specific evaluation dimension candidate pools from historical query data

- 从 5w+ 数据中抽取 **3177** 条作为代表
- 利用 LLM 为该 3177 条 query 生成**通用 rubric** 与**特定类目的 rubric**
- 使用 `bge-m3` 进行 embedding，并进一步聚类得到初步的 pool
- 再进一步调用**两轮 LLM** 进行去重、合并等，得到最终的**通用 rubric pool** 与**特定类目的 rubric pool**

### 第二阶段：基于候选池为目标 Query 生成 Rubric

> Candidate-pool-augmented rubric generation for a target query

- 线上给定一个 query 后，首先检索**通用 rubric pool** 和该 query 对应的**类目 rubric pool**
- 让 LLM 在进行需求、场景等分析后，从候选池中**选择、改写与扩展** rubric，得到针对该 query 的最终 rubric

---

## Baseline 说明

**BSM、Qworld 与 TICK** 为论文中对应 baseline 的实现。

| 目录/文件 | 说明 |
|---|---|
| `rubric_generation` | 实验一的代码 |
| `*_diff.py`（后缀加 diff） | 实验二的代码 |
| `score_*.py` | 实验二中对两个模型回答打分的代码 |
| `compare.py`（各目录下） | 若目录下有则实验一使用该目录下的代码；若无，则实验一中 pairwise 的代码使用 **CaRG 下的 `compare_rubric.py`** |
| `con_compute.py` | 所有实验二的计算指标代码 |

---

## Direct-Rubric

| 文件 | 说明 |
|---|---|
| `generate_rubric.py` | Direct-Rubric 实验一 |
| `generate_rubric_diff.py` | Direct-Rubric 实验二 |

---

## CaRG 关键调用代码

| 文件 | 说明 |
|---|---|
| `build_data.py` | 针对 3177 条数据进行 LLM 调用 |
| `get_embedding.py` | 使用 `bge-m3` 进行 embedding |
| `cluster_dimensions.py` | 对 embedding 结果进行聚类 |
| `clear_main_dimension.py` | 使用两轮 LLM 构建最终的 candidate pool |
| `filter_600.py` | 随机构造实验一的 600 条数据 |
| `generate_rubric_idea_v2.py` | CaRG 实验一代码 |
| `generate_rubric_idea_diff.py` | CaRG 实验二代码 |
| `con_compute.py` | 实验二计算指标文件 |

---

具体各 py 文件的实现逻辑详见代码注释。carg实验二打分结果代码与各baseline一致，即score_*.py
