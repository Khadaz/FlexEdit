# Evaluation

Use RDKit **2023.09.6** to apply the paper's evaluation protocol. The main test contains 3,000 source–objective pairs rendered in all three modes. Use the tuple `(constraint_mode, case_row_id)` to join predictions to their requests. To generate new FLEX-Edit predictions, download the released checkpoint and benchmark and follow the inference instructions. [Quick inference](../README.md#quick-inference)

## Evaluate a method

`evaluate.py` accepts a JSONL of self-contained prediction rows or a JSONL joined with a benchmark directory. A prediction-only row needs `constraint_mode`, `case_row_id`, `sequence_index` and either the model response in `generated_text` or a parsed molecule in `candidate_smiles`. Use response text when measuring formatting failures. A blank response remains a failed slot. `--benchmark-dir` expects complete coverage of the requests in the mode files in that directory.

```bash
python evaluate.py my_top1_predictions.jsonl \
  --benchmark-dir ../data/benchmark/test --protocol top1 \
  --output runs/my_method/top1.json
```

For a four-candidate evaluation, use `--protocol rerank4` and provide slots 0–3 per request. Add `--selection-output runs/my_method/selected.jsonl` to save the selected slot and molecule. The selector uses the reward parameters in `config/paper_selector.json`. Duplicate molecules and invalid slots stay in the candidate pool. Four candidates means four sampled slots, and the baseline pool may contain fewer than four distinct molecules.

## Metrics

- **Hit** is all-objective attainment using standardized strict signed changes. These thresholds are 0.5 for logP, 0.1 for QED, 10 for TPSA and 1 for HBA/HBD, with the implemented strict greater-than comparison.
- **Comp.** uses the objective thresholds in the request, together with formatting, RDKit validity, one connected component, non-copying and the anti-hack checks. Hard adds attachment-aware scaffold matching.
- **Attachment** and **Murcko** are returned separately. For the main table, the scaffold column is attachment-aware for Hard and uses Bemis–Murcko retention for Flexible and No.
- **Hack** marks violations of the similarity, heavy-atom-change or formal-charge rules defined in the evaluator. These diagnostics describe the benchmark's edit-integrity rules.
- **Wrong** and **Copy** count wrong-direction edits and canonical source copies, respectively.

The paper used greedy generation for top-1 and selected from the first four slots of a sampled pool for rerank@4. With a fixed candidate pool and selector, reranking is deterministic.

## 8B paper reference on FLEX-EditBench

Each cell is Hit / Comp. (%) across 3,000 requests.

| Mode | Greedy top-1 | Rerank@4 |
| --- | ---: | ---: |
| Hard | 75.10 / 69.80 | 86.20 / 76.87 |
| Flexible | 78.07 / 79.50 | 90.80 / 89.97 |
| No-Scaffold | 78.93 / 78.67 | 90.93 / 89.03 |

Fresh inference with the merged checkpoint can yield different scores due to weight-merge rounding, hardware, numerical precision or sampling.

For researchers with the archived prediction and selection fixtures, `bash scripts/reproduce_paper.sh ../data runs/paper-replay 8` checks the original score counts and selected molecules. The benchmark download contains the input requests for fresh inference.
