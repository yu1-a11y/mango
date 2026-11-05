# MANGO

MANGO is a Boltz2-based molecular affinity modeling pipeline. It fine-tunes pretrained structural and interaction representations to predict protein–ligand activity from labeled examples.

## Model overview

The model combines Boltz2 single and pair representations. Pair features can be separated into protein–protein (PP), protein–ligand (PL), and ligand–protein (LP) branches, pooled with lightweight attention, and fused into an affinity representation. The pair branches and ipTM input are configurable; PP-quality features can also be enabled when available.

Prediction heads support ordered activity classification (six activity levels by default, with configurable class counts) and continuous affinity regression. Training can combine ordinal classification, regression, and ranking objectives, with configurable class weighting, sampling, and threshold calibration.

## Code layout

- `code/train_affinity.py`: training entry point and experiment configuration.
- `code/affinity_dataset.py`: loads precomputed embeddings, structures, and labels.
- `code/affinity_finetuner.py`: Boltz2 fine-tuning model and training objectives.
- `code/modules/`: pair decomposition, attention pooling, ordinal and regression heads, losses, and shared utilities.
- `code/predict_affinity.py`, `code/batch_predict_affinity.py`: single and batch inference.
- `code/batch_predict_test_results_root.py`: batch inference over a local results directory.
- `code/precompute_pp_quality_cache.py`: optional PP-quality feature preprocessing.
- `code/posttrain_generalization_eval.py`, `code/compare_boltz2_vs_current.py`: evaluation and model-comparison utilities.
- `code/visualization.py`: training-curve and prediction visualizations.

## Requirements and inputs

Use a Python environment compatible with the Boltz2 checkpoint and the libraries imported by the scripts, including PyTorch, PyTorch Lightning, NumPy, pandas, and scikit-learn. Provide local paths to the Boltz2 checkpoint, embeddings, structures, labels, and any evaluation inputs. Datasets and model weights are not included in this repository.

## Train

```bash
python code/train_affinity.py \
  --embeddings_dir /path/to/embeddings \
  --target_dir /path/to/structures \
  --labels_file /path/to/labels.csv \
  --checkpoint /path/to/boltz2_checkpoint.ckpt \
  --output_dir /path/to/run_output
```

See `python code/train_affinity.py --help` for the full set of model and training options.
