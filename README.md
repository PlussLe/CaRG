# From Historical Queries to Actionable Rubrics: Category-Aware Rubric Generation for Local-Life Search

This repository contains the code for the paper **"From Historical Queries to Actionable Rubrics: Category-Aware Rubric Generation for Local-Life Search"**.

The project leverages the category information of queries to generate a rubric candidate pool, which in turn assists with rubric generation for target queries.

> **Note**: Due to privacy concerns, the data and outputs used in this project are not publicly available. API keys and other privacy-sensitive content have been removed. The framework, prompts, and other components are retained for reproducibility purposes. Additionally, due to privacy constraints, `--` and `<model_response_description>` are used within prompts to mask the corresponding platform name and internal model response description.

---

## CaRG Two-Stage Pipeline

### Stage 1: Building General and Category-Specific Evaluation Dimension Candidate Pools

> Construction of general and category-specific evaluation dimension candidate pools from historical query data

- Sample **3,177** items as representatives from 50,000+ data entries
- Use LLM to generate **general rubrics** and **category-specific rubrics** for these 3,177 queries
- Use `bge-m3` for embedding, then perform clustering to obtain a preliminary pool
- Further invoke **two rounds of LLM** for deduplication and merging, yielding the final **general rubric pool** and **category-specific rubric pool**

### Stage 2: Rubric Generation for Target Queries Based on the Candidate Pool

> Candidate-pool-augmented rubric generation for a target query

- Given a query at inference time, first retrieve from the **general rubric pool** and the **category rubric pool** corresponding to the query's category
- Have the LLM analyze the intent and scenario, then **select, rewrite, and extend** rubrics from the candidate pool to produce the final rubric for the given query

---

## Baseline Description

**BSM, Qworld, and TICK** are implementations of the corresponding baselines described in the paper.

| Directory / File | Description |
|---|---|
| `rubric_generation` | Code for Experiment 1 |
| `*_diff.py` (suffix `diff`) | Code for Experiment 2 |
| `score_*.py` | Code for scoring two model responses in Experiment 2 |
| `compare.py` (in each directory) | If present in a directory, Experiment 1 uses that directory's code; otherwise, the pairwise comparison code for Experiment 1 uses **`compare_rubric.py` under CaRG** |
| `con_compute.py` | Metrics computation code for all Experiment 2 runs |

---

## Direct-Rubric

| File | Description |
|---|---|
| `generate_rubric.py` | Direct-Rubric Experiment 1 |
| `generate_rubric_diff.py` | Direct-Rubric Experiment 2 |

---

## CaRG Key Code Files

| File | Description |
|---|---|
| `build_data.py` | LLM invocation for the 3,177 data items |
| `get_embedding.py` | Embedding using `bge-m3` |
| `cluster_dimensions.py` | Clustering the embedding results |
| `clear_main_dimension.py` | Building the final candidate pool with two rounds of LLM |
| `filter_600.py` | Randomly constructing the 600 data items for Experiment 1 |
| `generate_rubric_idea_v2.py` | CaRG Experiment 1 code |
| `generate_rubric_idea_diff.py` | CaRG Experiment 2 code |
| `con_compute.py` | Metrics computation file for Experiment 2 |

---

For detailed implementation logic of each Python file, refer to the inline code comments.
