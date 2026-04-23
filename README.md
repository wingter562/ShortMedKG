# 中文医疗知识图谱构建与问答系统

基于中文医学文本的实体识别、关系抽取、知识图谱构建与检索增强问答系统。项目整合 CMeEE-V2、CMeIE-V2 和 CMID 等中文医学数据集，构建从医学文本到结构化三元组、Neo4j 知识图谱以及 Web 问答界面的完整流程。

![python](https://img.shields.io/badge/python-3.8%2B-blue)![pytorch](https://img.shields.io/badge/PyTorch-BERT-red)![neo4j](https://img.shields.io/badge/Neo4j-KG-green)

## Overview

本项目面向中文医疗知识图谱自动构建与问答应用，主要解决医学文本中的实体识别、实体关系抽取、图谱导入和图谱问答问题。系统首先使用 BERT 识别疾病、症状、药物、检查、部位、人群等医学实体，再使用关系抽取模型预测实体对之间的医学关系，最终将抽取出的三元组导入 Neo4j，并支持命令行和本地 Web 页面的知识图谱问答。

项目提供三个核心资产：

1. **基于CMeEE-V2增量标注pop标签的数据集**：通过label-studio手工标注人群标签

2. **中文医疗知识抽取流程**：覆盖 NER、RE、规则匹配、三元组抽取、CSV 导出和 Neo4j 导入。

3. **KG+LLM 问答框架**：通过实体识别和关系分类、规则匹配生成 Cypher 查询，并可调用大语言模型生成自然语言答案。

   

## Key Features

- **医学实体识别**：基于 BERT 的多头 NER 模型，同时识别基础医学实体和人群类实体。
- **医学关系抽取**：使用 `[E1] [/E1] [E2] [/E2]` 标记实体位置，基于 BERT 预测 44 类医学关系及 `no_relation`。
- **知识图谱构建**：将预测三元组导出为 Neo4j 可导入的 `nodes.csv` 和 `edges.csv`。
- **知识图谱问答**：支持命令行问答和本地 Web 问答，查询 Neo4j 后可选择调用 LLM 生成最终回答。
- **评估脚本**：提供 NER、RE 和 QA 的独立评估入口，便于复现实验结果。

## System Architecture

系统采用“数据处理 - 模型训练 - 知识抽取 - 图谱构建 - 问答服务”的流水线设计。

| Component | Responsibility |
| --- | --- |
| NER Model | 识别医学实体，实体类型包括疾病、症状、药物、部位、检查、人群等。 |
| RE Model | 对候选实体对进行关系分类，输出医学 SPO 三元组。 |
| Intent Model | 识别用户问句意图，仅作为规则匹配关系的补充。 |
| KG Builder | 将三元组去重、过滤后导出为 Neo4j 节点和边。 |
| QA Engine | 根据问题抽取实体和关系，生成 Cypher 查询并返回图谱结果。 |
| Web Chat | 基于 Python HTTPServer 提供本地问答界面。 |

### Entity Types

| Type | Description |
| --- | --- |
| `dis` | 疾病 |
| `sym` | 症状/临床表现 |
| `dru` | 药物 |
| `pro` | 医疗程序/治疗或检查操作 |
| `bod` | 身体部位 |
| `mic` | 微生物 |
| `ite` | 检查项目 |
| `equ` | 医疗设备 |
| `dep` | 科室 |
| `pop` | 人群 |

当前精修 NER 数据中的实体统计：`bod` 31,467，`dis` 25,699，`sym` 22,415，`pro` 13,007，`dru` 5,945，`ite` 5,749，`pop` 2,938，`mic` 2,964，`equ` 1,053，`dep` 431。

### Relation Types

关系抽取任务当前覆盖 44 类医学关系，例如：临床表现、病因、预防、药物治疗、手术治疗、辅助治疗、放射治疗、化疗、实验室检查、影像学检查、就诊科室、并发症、发病部位、传播途径、高危因素、鉴别诊断、预后状况等。

## Measurement Environment

| Item | Version / Configuration |
| --- | --- |
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| NVIDIA Driver | 581.83 |
| CUDA | 11.3 (PyTorch CUDA), driver supports CUDA 13.0 |
| Neo4j Python Driver | 5.28.3 |

## Installation

建议使用 Conda 或 venv 创建独立环境。

```bash
conda create -n medical-kg python=3.8
conda activate medical-kg
pip install torch transformers scikit-learn numpy pandas tqdm matplotlib datasets neo4j openai
```



## Quick Start

### 1. Train NER

```bash
python ner_train.py
```

评估 NER：

```bash
python ner_eval.py --dev_file data/CMeEE-V2/CMeEE-V2_dev_pop_refine.json --model_dir ner_model
```

### 2. Train Relation Extraction

```bash
python re_train.py
```

评估 RE：

```bash
python re_eval.py --model_path best_re_model.pt --eval_file data/CMeIE-V2/CMeIE-V2_dev.jsonl
```

### 3. Train Intent Classifier

```bash
python intent_train.py \
  --train data/CMID-master/CMID.json \
  --model_name_or_path bert-base-chinese \
  --mapping cmid_intent_mapping.json \
  --out cmid_intent_model
```

### 4. Extract Triples

```bash
python extract_triples.py \
  --input input_v4.jsonl \
  --output predict_to_kg_v3.jsonl \
  --ner_model ner_model \
  --re_model best_re_model.pt \
  --re_model_dir re_model \
  --bert_path bert-base-chinese
```

### 5. Export Neo4j CSV

```bash
python export_neo4j_csv.py \
  --input predict_to_kg_v3.jsonl \
  --nodes-output neo4j_import/nodes.csv \
  --edges-output neo4j_import/edges.csv \
  --score-threshold 0.8
```

将 `nodes.csv` 和 `edges.csv` 放入 Neo4j import 目录后，可使用 Neo4j Admin Import 或 Cypher `LOAD CSV` 导入。导入方式取决于你的 Neo4j 版本和部署方式。

### 6. Command-line QA

```bash
python qa_query.py --question "你的医学问题内容"
```

### 7. Web Chat

```bash
python web_chat.py --host 127.0.0.1 --port 8000
```

QA 评估入口：

```bash
python qa_eval.py \
  --input qa/project-23.json \
  --output qa_eval_results.jsonl \
  --summary_path qa_eval_summary.json \
```

## Benchmark Results

### Ner

<img src="./README.assets/image-20260423173301863.png" alt="image-20260423173301863" style="zoom:67%;" />



### Re

<img src="./README.assets/image-20260423171730987.png" alt="image-20260423171730987" style="zoom:67%;" />

## Data and Model Availability

本项目使用或参考了以下公开中文医疗 NLP 数据资源：

- CMeEE-V2: 中文医学命名实体识别数据集
- CMeIE-V2: 中文医学关系抽取数据集
- CMID: Chinese Medical Intent Dataset

本项目的 NER、关系抽取和意图识别模块均使用 `bert-base-chinese` 作为基础编码器。

请从 Hugging Face 下载预训练模型，并放置到项目根目录下的 `bert-base-chinese/` 文件夹中：

- https://huggingface.co/google-bert/bert-base-chinese

## Contribution

欢迎提交 Issue 或 Pull Request 改进数据处理、模型训练、图谱构建和问答效果。提交代码前请确保：

1. 不包含敏感密钥和个人隐私数据。
2. 可以通过对应的训练、评估或推理命令运行。
3. 新增数据遵守原始数据集许可证。

## References

本项目的关系抽取模块在数据处理流程和模型设计思路上参考了 CMeIE-V2-NER 项目：

- CMeIE-V2-NER: https://github.com/wubingheng111/CMeIE-V2-NER

## Acknowledgements

**List of contributors:**

- Wentai Wu, JNU

- HaoMin Ye, JNU

  
