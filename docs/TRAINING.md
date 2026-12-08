# Training

The paper's 8B model starts from Qwen3-8B-Base, continues with molecular warmup, and is adapted with edit SFT and online GRPO. The data card documents the separate training and evaluation datasets.

| Starting point | Purpose |
| --- | --- |
| `FLEX-Edit-8B-Warmup` | Molecular warmup output at 30,000 optimizer updates |
| `FLEX-Edit-8B-SFT` | Merged supervised editor and GRPO base |
| `FLEX-Edit-8B-GRPO-Adapter` | GRPO LoRA for the exact SFT base, trainer microstep 5,500 |
| `FLEX-Edit-8B` | Standalone model for inference or initialization of new fine-tuning |

Use the molecular tokenizer files corresponding to each checkpoint. Run the commands from `code/`. Install a CUDA build of PyTorch and `requirements-training.txt` for distributed training.

## Resume training

To resume warmup or SFT with the saved optimizer and training state, rerun the training command with `--resume_from_checkpoint runs/<run>/checkpoint-<step>`. Use PyTorch 2.6 or newer. Transformers requires that version for loading the optimizer state with `torch.load`. [PyTorch security advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)

## Edit SFT

Supply the authorized SFT train and validation JSONL files. Rows carry `input` and `output`. The loss is applied to response tokens. The main recipe used two ranks, per-rank batch 4, accumulation 8, one epoch, a cosine schedule, LR 5e-5, warmup fraction 0.03 and max length 1,024. The global batch was 64. Set the checkpoint paths below to the directory of your molecular warmup export.

```bash
torchrun --nproc_per_node=2 train_sft.py \
  --model_path ../weights/FLEX-Edit-8B-Warmup \
  --tokenizer_dir ../weights/FLEX-Edit-8B-Warmup \
  --train_file inputs/sft/train.jsonl --valid_file inputs/sft/valid.jsonl \
  --output_dir runs/sft --log_dir runs/sft-logs \
  --batch_size 4 --grad_accum 8 --epochs 1 --max_len 1024 \
  --lr 5e-5 --warmup_ratio 0.03 --logging_steps 20 \
  --prompt_template qwen_chat --deepspeed_path config/deepspeed.json

python merge_checkpoint.py \
  --base ../weights/FLEX-Edit-8B-Warmup --adapter runs/sft/final_adapter \
  --tokenizer runs/sft/final_tok --output runs/sft-merged
```

## GRPO

The GRPO file contains prompts with source structures, objectives and mode/scaffold metadata. The historical loader consumes the training file to generate online rollouts. The validation asset is recorded for provenance.

Use the supplied SFT model for the original starting point, or point to a new SFT export for a new run. The config pins the paper reward, sampling parameters, LoRA and training budget through the reported checkpoint. With two ranks, group size 8, per-rank prompt batch 2 and accumulation 4, 5,500 trainer microsteps correspond to 1,375 optimizer updates.

```bash
python train_grpo.py --config config/grpo_paper.json \
  --train_file inputs/grpo/train.jsonl --valid_file inputs/grpo/valid.jsonl --dry_run

torchrun --nproc_per_node=2 train_grpo.py \
  --config config/grpo_paper.json \
  --train_file inputs/grpo/train.jsonl --valid_file inputs/grpo/valid.jsonl \
  --model_path ../weights/FLEX-Edit-8B-SFT \
  --tokenizer_dir ../weights/FLEX-Edit-8B-SFT \
  --output_dir runs/grpo --log_dir runs/grpo-logs
```

After training, export an adapter as a standalone model by passing its matching SFT model and adapter directory to `merge_checkpoint.py`.

## Molecular warmup and data construction

The warmup record mix is in `config/warmup_mix.template.json`. Its companion manifests in `config/warmup/` record the historical LM and text shard layout. The mix also references randomized-to-canonical, scaffold-extraction and descriptor examples. Supply authorized corpus files in the indicated layout or update those paths. `scripts/warmup/build_warmup_data.py --help` lists the structural-example builder inputs. `train_warmup.py --help` describes the warmup entry point.

Export the split embeddings from a single-file or sharded warmup checkpoint before using it as the SFT base. The export contains safetensors, model and tokenizer files, and any license and attribution files supplied with the checkpoint. The script prints its report to the terminal.

```bash
python scripts/tokenizer/export_warmup_to_hf.py \
  --input_dir runs/warmup/final_model \
  --output_dir ../weights/FLEX-Edit-8B-Warmup
```

The assembly scripts take curated inputs. Supply a `train.jsonl` and `valid.jsonl` in each input directory. The supervised mix adds successful QED-increase edits. The GRPO mix adds prompt-only logP/TPSA decrease requests drawn from successful supervised examples. Each command writes the two splits and a summary.

```bash
python scripts/data/build_sft_mix.py \
  --base_dir inputs/sft_base --supplement_dir inputs/qed_edits --out_dir inputs/sft

python scripts/data/build_grpo_mix.py \
  --src_dir inputs/grpo_base --supp_dir inputs/logp_tpsa_edits --out_dir inputs/grpo
```

Rebuilding the curated inputs requires the corresponding upstream snapshots and generated edit assets. The benchmark package supplies evaluation requests and saved predictions.
