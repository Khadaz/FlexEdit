# FLEX-Edit

FLEX-Edit edits an input molecule to satisfy requested changes in logP, QED, TPSA, HBA or HBD. A request chooses one of three scaffold modes.

| Mode | Request semantics |
| --- | --- |
| Hard-Scaffold | Require the specified scaffold and its attachment pattern |
| Flexible-Scaffold | Prefer scaffold preservation while allowing structural change |
| No-Scaffold | Allow scaffold changes while keeping the edit related to the source |

The primary checkpoint is the 8B policy from the paper. The project provides generation, deterministic selection, benchmark scoring, and entry points for warmup, SFT and GRPO. The model is intended for research on descriptor-based molecular editing. Experimental activity, safety and synthesis outcomes require independent testing.

## Install

From the code directory:

```bash
conda env create -f environment.yml
conda activate flex-edit
```

The pinned RDKit 2023.09.6 environment supports CPU replay. For model generation, install PyTorch for your CPU or CUDA installation and the additional model dependencies.

```bash
python -m pip install -r requirements-model.txt
```

The original safetensors export and inference checks used PyTorch 2.2.2. Use PyTorch 2.6 or newer to resume warmup or SFT from a full training checkpoint. See [Training](docs/TRAINING.md#resume-training) for training and recovery instructions.

## Quick inference

Place the extracted code, dataset and model directories next to each other as `code/`, `data/` and `weights/FLEX-Edit-8B/`. From `code/`, run the following with a new output path.

```bash
python generate.py \
  --model_path ../weights/FLEX-Edit-8B \
  --tokenizer_dir ../weights/FLEX-Edit-8B \
  --eval_file ../data/benchmark/test/hard_scaffold.jsonl \
  --output_dir runs/demo-hard --limit 1 --batch_size 1
```

Use `flexible_scaffold.jsonl` or `no_scaffold.jsonl` and another output path for the other modes. The script wraps each JSONL `prompt` with the paper's Qwen chat template and loads the molecular tokenizer and its SMILES wrapper. The default is greedy top-1 with up to 160 new tokens. Automatic dtype uses BF16 on CUDA and FP32 on CPU. Allow sufficient memory for the checkpoint in the selected precision.

For sampled inference, append `--do_sample --num_return_sequences 4 --rerank --rerank_ks 4` and use a fresh output directory. The default sampling settings are temperature 0.8, top-p 0.95 and top-k 50. The selected predictions are written to `rerank_k4_predictions.jsonl`.

## Reproduce the main results

From `code/`, point to the dataset folder and choose an unused results directory:

```bash
bash scripts/reproduce_paper.sh ../data runs/paper-replay 8
```

The script checks the top-1 counts, the rerank@4 counts, and all 9,000 selected slot and molecule pairs using the saved pool. This workflow runs on CPU using RDKit and uses the frozen 8B outputs supplied with the benchmark. For fresh predictions, refer to [Evaluation](docs/EVALUATION.md).

## License

The FLEX-Edit source code, documentation, and configuration files are licensed under the [Apache License 2.0](LICENSE). See [Licensing](LICENSING.md) for model and dataset terms.

## Resources

- [Evaluation and metrics](docs/EVALUATION.md)
- [Training and data preparation](docs/TRAINING.md)
- [Citation](CITATION.cff)
