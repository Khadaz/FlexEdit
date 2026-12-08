#!/usr/bin/env python3
"""Evaluate saved FLEX-Edit outputs and replay the paper's four-candidate selection."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import RDLogger, rdBase

from utils.chem_edit_external_metrics import enrich_prediction_record
from utils.chem_edit_parser import parse_generated_smiles
from utils.reward import RewardConfig


MODES = ('hard_scaffold', 'flexible_scaffold', 'no_scaffold')
METRICS = {
    'Hit': 'hit_strict', 'Comp': 'complete_edit_success', 'Valid': 'rdkit_valid',
    'Attachment': 'same_scaffold_attachment', 'Murcko': 'same_scaffold_murcko',
    'Copy': 'copy_source', 'Wrong': 'wrong_direction', 'Hack': 'property_hack',
}
SELECTOR = Path(__file__).with_name('config') / 'paper_selector.json'


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def key(row):
    return row['constraint_mode'], row['case_row_id']


def parse_row(row):
    if 'parse_info' in row:
        return row
    raw = row.get('raw_generated_text') or row.get('generated_text')
    if raw is None:
        smiles = row.get('candidate_smiles') or row.get('candidate_canonical')
        raw = f'<SMILES>{smiles}</SMILES>' if smiles else ''
    candidate, info = parse_generated_smiles(raw)
    return {**row, 'parse_info': info, 'candidate_smiles': candidate}


def prepare_group(rows, rerank):
    slots = {}
    for row in rows:
        slot = int(row.get('sequence_index', 0))
        if slot < 0 or slot in slots:
            raise ValueError(f'Duplicate or invalid slot {slot} for {key(row)}')
        slots[slot] = row
    required = {0, 1, 2, 3} if rerank else {0}
    if not required.issubset(slots) or (not rerank and set(slots) != required):
        raise ValueError(f'Expected slots {sorted(required)} for {key(rows[0])}, found {sorted(slots)}')
    return [slots[slot] for slot in sorted(required)]


def initialize(rerank, selector_path):
    RDLogger.DisableLog('rdApp.*')
    global rank_candidate, reward_candidate, reward_config, property_scales
    rank_candidate = None
    if rerank:
        from generate import add_candidate_reward, candidate_sort_key

        contract = json.loads(selector_path.read_text(encoding='utf-8'))
        rank_candidate = candidate_sort_key
        reward_candidate = add_candidate_reward
        reward_config = RewardConfig(**contract['reward'])
        property_scales = contract['property_scales']


def evaluate_group(rows):
    prepared = [parse_row(row) for row in rows]
    if rank_candidate is not None:
        prepared = [reward_candidate(row, property_scales, reward_config) for row in prepared]
    candidates = [enrich_prediction_record(row) for row in prepared]
    row = max(candidates, key=rank_candidate) if rank_candidate is not None else candidates[0]
    flags = row['external_metrics']
    return key(row), int(row.get('sequence_index', 0)), row.get('candidate_smiles'), flags


def load_requests(benchmark_dir):
    requests = {}
    for mode in MODES:
        path = benchmark_dir / f'{mode}.jsonl'
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            identity = key(row)
            if identity in requests or identity[0] != mode:
                raise ValueError(f'Unexpected benchmark identity {identity}')
            requests[identity] = row
    if not requests:
        raise ValueError(f'No benchmark requests in {benchmark_dir}')
    return requests


def load_groups(path, benchmark_dir, rerank):
    grouped = defaultdict(list)
    requests = load_requests(benchmark_dir) if benchmark_dir else None
    for row in read_jsonl(path):
        identity = key(row)
        if requests is not None:
            request = requests[identity]
            # Historical outputs contain an effective objective view. Preserve it
            # on replay and supply benchmark metadata for prediction-only inputs.
            if row.get('source') and row['source']['canonical_smiles'] != request['source']['canonical_smiles']:
                raise ValueError(f'Source mismatch for {identity}')
            row = {**request, **row}
        grouped[identity].append(row)
    if requests is not None and requests.keys() != grouped.keys():
        missing = requests.keys() - grouped.keys()
        raise ValueError(f'Missing {len(missing)} benchmark requests')
    if not grouped:
        raise ValueError(f'No predictions in {path}')
    return [prepare_group(rows, rerank) for rows in grouped.values()]


def expected_selection(path):
    result = {}
    for row in read_jsonl(path):
        identity = key(row)
        if identity in result:
            raise ValueError(f'Duplicate expected selection for {identity}')
        result[identity] = (row['sequence_index'], row['candidate_smiles'])
    return result


def accumulate(results, expected, n, selected):
    counts = defaultdict(Counter)
    for i, (identity, slot, candidate, flags) in enumerate(results, 1):
        if expected is not None and (slot, candidate) != expected.pop(identity):
            raise ValueError(f'Paper selection mismatch for {identity}: got slot {slot}')
        if selected is not None:
            selected.append({'constraint_mode': identity[0], 'case_row_id': identity[1],
                             'sequence_index': slot, 'candidate_smiles': candidate})
        counter = counts[identity[0]]
        counter['n'] += 1
        for name, field in METRICS.items():
            counter[name] += int(bool(flags[field]))
        if i % 1000 == 0 or i == n:
            print(f'Evaluated {i:,}/{n:,} requests', flush=True)
    if expected:
        raise ValueError(f'{len(expected)} expected selections were not evaluated')
    return {mode: dict(counter) for mode, counter in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--benchmark-dir', type=Path, help='Directory with one JSONL per mode')
    parser.add_argument('--protocol', choices=('top1', 'rerank4'), default='top1')
    parser.add_argument('--selector', type=Path, default=SELECTOR)
    parser.add_argument('--expect-counts', type=Path)
    parser.add_argument('--expect-selection', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--selection-output', type=Path, help='Write selected slot and SMILES for each request')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if (args.expect_counts or args.expect_selection) and rdBase.rdkitVersion != '2023.09.6':
        parser.error(f'Paper replay requires RDKit 2023.09.6, found {rdBase.rdkitVersion}')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if args.selection_output and (args.selection_output.exists() or args.selection_output.resolve() == args.output.resolve()):
        parser.error('--selection-output must be a new path distinct from --output')
    rerank = args.protocol == 'rerank4'
    groups = load_groups(args.predictions, args.benchmark_dir, rerank)
    expected = expected_selection(args.expect_selection) if args.expect_selection else None
    selected = [] if args.selection_output else None
    print(f'{args.protocol}: {len(groups):,} requests with RDKit {rdBase.rdkitVersion}', flush=True)
    if args.workers == 1:
        initialize(rerank, args.selector)
        counts = accumulate(map(evaluate_group, groups), expected, len(groups), selected)
    else:
        with mp.Pool(args.workers, initializer=initialize, initargs=(rerank, args.selector)) as pool:
            counts = accumulate(pool.imap(evaluate_group, groups, chunksize=16), expected, len(groups), selected)
    if args.expect_counts:
        reference = json.loads(args.expect_counts.read_text(encoding='utf-8'))[args.protocol]
        if counts != reference:
            raise ValueError(f'Paper counts differ: expected {reference}, evaluated {counts}')
    output = {
        'protocol': args.protocol, 'rdkit': rdBase.rdkitVersion, 'counts': counts,
        'verified_expected_counts': bool(args.expect_counts), 'verified_expected_selection': bool(args.expect_selection),
        'percent': {mode: {name: round(100 * value / row['n'], 2) for name, value in row.items() if name != 'n'}
                    for mode, row in counts.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(output, stream, indent=2)
        stream.write('\n')
    if args.selection_output:
        args.selection_output.parent.mkdir(parents=True, exist_ok=True)
        with args.selection_output.open('x', encoding='utf-8') as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(output['percent'], indent=2), flush=True)


if __name__ == '__main__':
    main()
