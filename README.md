# MANGO

MANGO 是一个基于 Boltz2 结构表示的蛋白质–配体活性预测模型。它利用预计算的单体与成对表示进行微调，学习化合物与靶蛋白之间的亲和力和活性等级。

## 模型功能

- **结构表示建模**：融合 Boltz2 的 single 与 pair 表示；可按蛋白–蛋白（PP）、蛋白–配体（PL）和配体–蛋白（LP）关系分支处理 pair 特征，并通过注意力池化形成样本级表示。
- **可选辅助特征**：支持 ipTM、PP 质量特征、PL 接触信息、分子二维指纹和热力学 ΔG 特征；可按实验配置启用或关闭。
- **多任务预测**：支持有序活性分类和连续亲和力回归，并可组合分类、回归和排序损失；训练过程提供类别平衡、采样和阈值校准选项。
- **模型应用**：提供数据集整理、特征缓存、模型训练、单样本/批量预测、泛化评估及训练曲线可视化工具。

## 代码结构

- `code/affinity_dataset.py`：读取预计算表示、标签以及可选辅助特征。
- `code/affinity_finetuner.py`：Boltz2 微调模型、预测分支和训练目标。
- `code/modules/`：pair 分解、PL 接触特征、注意力池化、分类/回归头及损失函数。
- `code/train_affinity.py`：训练入口，配置数据划分、模型选项、损失与训练流程。
- `code/predict_affinity.py`、`code/batch_predict_test_results_root.py`：单样本预测和批量预测。
- `code/prepare_unified_dataset.py`：整理并校验训练样本与固定数据划分。
- `code/precompute_pp_quality_cache.py`：预计算 PP 质量特征。
- `code/posttrain_generalization_eval.py`、`code/evaluate_baseline.py`：模型泛化评估与预测指标计算。
- `code/visualization.py`：绘制训练过程和预测分析图。

## 运行训练

```bash
python code/train_affinity.py \
  --embeddings_dir /path/to/embeddings \
  --target_dir /path/to/structures \
  --labels_file /path/to/labels.csv \
  --checkpoint /path/to/boltz2_checkpoint.ckpt \
  --output_dir /path/to/run_output
```

具体参数可通过 `python code/train_affinity.py --help` 查看。数据、Boltz2 权重和训练产物需在本地准备；本仓库只保留模型相关源码与功能说明。
