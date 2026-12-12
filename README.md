# 问答清晰度与答案识别

记者问了两个问题，受访者只回应其中一个。怎样区分明确回答、含糊回答和明确未答？换成百科问答，一句话是否包含答案，又需要多少标注样本才能判断？

[QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion) 的测试集有 308 条问答。把所有回答都判成含糊，准确率有 0.6688，Macro-F1 只有 0.2672。冻结 BGE-small-en-v1.5 后拼接两个句向量，Macro-F1 达到 0.5266。代码和七种设置的逐条预测见 [清晰度实验](lab01-qa-evasion-detection/)。

在 [QNLI](https://huggingface.co/datasets/nyu-mll/glue/viewer/qnli) 上，冻结源分类器并合并类别概率，Macro-F1 为 0.3449。下表比较在目标域重训的两种逻辑回归模型。覆盖率是问题中也出现在候选句里的不同词项所占的比例。

| 训练占比 | 样本数 | 词袋 Macro-F1 | 词袋加覆盖率 Macro-F1 | 配对增益 |
|---|---:|---:|---:|---:|
| 10% | 10,474 | 0.5958 ± 0.0064 | 0.7531 ± 0.0029 | 0.1572 ± 0.0066 |
| 30% | 31,423 | 0.6084 ± 0.0042 | 0.7544 ± 0.0034 | 0.1460 ± 0.0076 |
| 100% | 104,743 | 0.6316 | 0.7539 | 0.1223 |

固定官方验证集 5,463 条。小样本两档按类别分层，种子为 42、43 和 44。每个种子下的 10% 样本都包含在对应的 30% 中。表中给出均值和样本标准差，先用未舍入的数值求差再汇总。全量训练一次。各次抽样的样本编号摘要、指标和混淆矩阵见 [metrics.json](lab02-qa-transfer/outputs/metrics.json)。

加入覆盖率后，10% 和全量的平均分相近，具体判断仍会变。以种子 42 为例，改用全量训练纠正了 277 题，同时把原先答对的 278 题判错。这个比较只涵盖当前划分和这两种模型。

## 不下载数据即可核对结果

从仓库根目录运行，使用 Python 3.12 标准库。脚本从 76,482 条预测重算准确率、Macro-F1 和配对差值，逐行对照全量实验。

```bash
python3 lab02-qa-transfer/src/verify.py
```

## 复跑 QNLI 数据效率实验

```bash
uv venv --python 3.12
uv pip install -r requirements-qnli.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python lab02-qa-transfer/src/efficiency.py --output rerun
.venv/bin/python lab02-qa-transfer/src/verify.py rerun
```

## 复跑源任务与迁移对照

以下命令从根目录执行，会重写对应的实验输出。首次运行需联网获取模型和官方数据，数据快照按 SHA-256 核验。训练脚本默认用 CPU，可按环境改为 CUDA。冻结编码的浮点结果可能随设备略有变化。

```bash
uv pip install -r requirements.txt
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
src=lab01-qa-evasion-detection/src
.venv/bin/python "$src/fetch_qevasion.py"
.venv/bin/python "$src/eda.py"
.venv/bin/python "$src/baseline.py" --device cpu
.venv/bin/python "$src/evaluate.py"
.venv/bin/python "$src/encoder_audit.py"
.venv/bin/python "$src/diagnostics.py"
.venv/bin/python "$src/transfer.py"
```

源任务的主预测是预先指定的 BGE 交互版。上文所述拼接版对应 `predictions_bge_concat.csv`。迁移只使用未加权的单词 TF-IDF 源模型。两项任务各自计分，三分类与二分类的分数不能直接相减来衡量迁移损失。

方法与资源见 [Thomas 等的论文](https://aclanthology.org/2024.findings-emnlp.300/)、[GLUE](https://aclanthology.org/W18-5446/) 和 [BGE 模型卡](https://huggingface.co/BAAI/bge-small-en-v1.5)。仓库只提供代码、配置和实验结果。原始文本和模型权重由各自发布方提供。
