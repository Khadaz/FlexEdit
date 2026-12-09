# FLEX-Edit

FLEX-Edit edits an input molecule to satisfy requested changes in logP, QED, TPSA, HBA or HBD. A request chooses one of three scaffold modes.

| Mode | Request semantics |
| --- | --- |
| Hard-Scaffold | Require the specified scaffold and its attachment pattern |
| Flexible-Scaffold | Prefer scaffold preservation while allowing structural change |
| No-Scaffold | Allow scaffold changes while keeping the edit related to the source |

The release includes the code, benchmark evaluation requests, and the final 8B checkpoint from the paper. This repository provides generation, candidate selection, benchmark scoring, and training entry points for warmup, SFT and GRPO. The model is intended for research on descriptor-based molecular editing. Experimental activity, safety and synthesis outcomes require independent testing.

## Install

```bash
git clone https://github.com/Khadaz/FlexEdit.git
cd FlexEdit
conda env create -f environment.yml
conda activate flex-edit
```

The pinned RDKit 2023.09.6 environment supports CPU evaluation. For model generation, install PyTorch for your CPU or CUDA installation and the additional model dependencies.

```bash
python -m pip install -r requirements-model.txt
```

The original safetensors export and inference checks used PyTorch 2.2.2. Use PyTorch 2.6 or newer to resume warmup or SFT from a full training checkpoint. See [Training](docs/TRAINING.md#resume-training) for training and recovery instructions.

## Model and benchmark

- [FLEX-Edit-8B checkpoint on Hugging Face](https://huggingface.co/Khadaz0816/FLEX-Edit-8B)
- [FLEX-EditBench on Hugging Face](https://huggingface.co/datasets/Khadaz0816/FLEX-EditBench)

Run the download commands from the cloned `FlexEdit/` directory. They create `weights/FLEX-Edit-8B/` and `data/` alongside the code directory. For private repositories, sign in with `hf auth login` using an account with access.

```bash
python -m pip install "huggingface_hub>=0.34,<1"
hf download Khadaz0816/FLEX-Edit-8B --local-dir ../weights/FLEX-Edit-8B
hf download Khadaz0816/FLEX-EditBench --repo-type dataset --local-dir ../data
```

## Quick inference

From the code directory, run this command with a new output path.

```bash
python generate.py \
  --model_path ../weights/FLEX-Edit-8B \
  --tokenizer_dir ../weights/FLEX-Edit-8B \
  --eval_file ../data/benchmark/test/hard_scaffold.jsonl \
  --output_dir runs/demo-hard --limit 1 --batch_size 1
```

Use `flexible_scaffold.jsonl` or `no_scaffold.jsonl` and another output path for the other modes. The script wraps each JSONL `prompt` with the paper's Qwen chat template and loads the molecular tokenizer and its SMILES wrapper. The default is greedy top-1 with up to 160 new tokens. Automatic dtype uses BF16 on CUDA and FP32 on CPU. Allow sufficient memory for the checkpoint in the selected precision.

For sampled inference, append `--do_sample --num_return_sequences 4 --rerank --rerank_ks 4` and use a fresh output directory. The default sampling settings are temperature 0.8, top-p 0.95 and top-k 50. The selected predictions are written to `rerank_k4_predictions.jsonl`.

## Run the benchmark

Remove `--limit 1` from the inference command and choose a new output directory such as `runs/hard-top1` to generate predictions for all 3,000 Hard-Scaffold requests. Then score those predictions.

```bash
python evaluate.py runs/hard-top1/predictions.jsonl \
  --protocol top1 --output runs/hard-top1/top1.json
```

Repeat for Flexible-Scaffold and No-Scaffold to cover the 9,000-request main test. For rerank@4, generate four sampled candidates per request and score their `predictions.jsonl` with `--protocol rerank4`. The evaluation guide lists the scoring rules and the published reference scores. [Evaluation](docs/EVALUATION.md)

## License

The FLEX-Edit source code, documentation, and configuration files are licensed under the [Apache License 2.0](LICENSE). See [Licensing](LICENSING.md) for model and dataset terms.

## Resources

- [Evaluation and metrics](docs/EVALUATION.md)
- [Training and data preparation](docs/TRAINING.md)
- [Citation](CITATION.cff)
