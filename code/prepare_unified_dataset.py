#!/usr/bin/env python3
"""Prepare one ID-deduplicated template dataset, retaining the CSV split."""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


def normalize_id(raw):
    value = str(raw).strip()
    try:
        number = float(value)
        if number == int(number):
            return str(int(number))
    except (ValueError, OverflowError):
        pass
    match = re.match(r'(\d+)', value)
    return match.group(1) if match else value


def array_shapes(path):
    shapes = {}
    with zipfile.ZipFile(path) as archive:
        for key in ('s_inputs', 'x_pred', 'z_affinity'):
            with archive.open(key + '.npy') as stream:
                version = np.lib.format.read_magic(stream)
                shape, _, _ = np.lib.format._read_array_header(stream, version)
                shapes[key] = list(shape)
    return shapes


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(embeddings_dir, target_dir, labels_file, output_dir, max_len=1500):
    embeddings_dir, target_dir, labels_file = [Path(p).resolve() for p in (embeddings_dir, target_dir, labels_file)]
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite a prepared split: {output_dir}')
    with labels_file.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if not {'id', 'dc50_level', 'split', 'PrimaryTarget'} <= set(fields or []):
        raise ValueError('Labels must contain id, dc50_level, PrimaryTarget and split')
    labels = {}
    for row in rows:
        rid = normalize_id(row['id'])
        if rid in labels:
            raise ValueError(f'Duplicate normalized label ID: {rid}')
        labels[rid] = row
    cache_path = target_dir / 'pp_quality_cache.csv'
    with cache_path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        cache_fields = reader.fieldnames
        cache_rows = list(reader)
    cache_ids = {normalize_id(r.get('normalized_id') or r.get('record_id', '')) for r in cache_rows}
    seen, accepted, excluded, selected_rows = set(), [], [], []
    candidates = sorted(set(embeddings_dir.glob('embeddings_*.npz')) | set(embeddings_dir.glob('*_embeddings_*.npz')))
    for path in candidates:
        full_id = path.stem.replace('embeddings_', '') if path.stem.startswith('embeddings_') else path.stem
        rid = normalize_id(full_id)
        if rid in seen:
            raise ValueError(f'Duplicate normalized embedding ID: {rid}')
        seen.add(rid)
        row = labels.get(rid)
        reason = ''
        try:
            shapes = array_shapes(path)
            shape = shapes['s_inputs']
            while len(shape) > 1 and shape[0] == 1:
                shape = shape[1:]
            length = shape[0]
        except Exception as exc:
            raise ValueError(f'Invalid embedding header: {path}: {exc}') from exc
        if row is None:
            reason = 'no_label'
        else:
            try:
                level = float(row['dc50_level'])
                if not level.is_integer() or int(level) not in range(6):
                    reason = 'invalid_label'
            except ValueError:
                reason = 'invalid_label'
        if length > max_len:
            reason = 'over_max_len'
        if reason:
            excluded.append({'id': rid, 'reason': reason, 'length': length, 'path': str(path)})
            continue
        split = row['split'].strip().lower()
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Missing/invalid fixed split for {rid}')
        if rid not in cache_ids:
            raise ValueError(f'Missing PP quality cache for {rid}')
        stat = path.stat()
        accepted.append({'id': rid, 'record_id': full_id, 'split': split,
                         'primary_target': row['PrimaryTarget'], 'class': int(level),
                         'length': length, 'source': str(path.resolve()),
                         'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
        selected_rows.append({**row, 'split': split})
    missing = sorted(set(labels) - seen, key=lambda x: (len(x), x))
    excluded.extend({'id': rid, 'reason': 'missing_template_embedding', 'length': '', 'path': ''} for rid in missing)
    counts = Counter(x['split'] for x in accepted)
    if not all(counts[s] for s in ('train', 'val', 'test')):
        raise ValueError(f'Every split must be nonempty: {counts}')
    ck1 = Counter(x['split'] for x in accepted if x['primary_target'] == 'CK1α')
    if not ck1['train']:
        raise ValueError('No CK1α training records found')
    output_dir.mkdir(parents=True)
    (output_dir/'embeddings').mkdir()
    (output_dir/'structures').mkdir()
    for item in accepted:
        source = Path(item['source'])
        (output_dir/'embeddings'/source.name).symlink_to(source)
    write_csv(output_dir/'labels.csv', selected_rows, fields)
    accepted_ids = {x['id'] for x in accepted}
    write_csv(output_dir/'structures/pp_quality_cache.csv', [r for r in cache_rows if normalize_id(r.get('normalized_id') or r.get('record_id', '')) in accepted_ids], cache_fields)
    write_csv(output_dir/'excluded_samples.csv', excluded, ['id','reason','length','path'])
    for split in ('train','val','test'):
        (output_dir/f'{split}_ids.txt').write_text(''.join(x['id']+'\n' for x in accepted if x['split']==split))
    summary = {'source_embeddings': str(embeddings_dir), 'source_labels': str(labels_file),
               'source_labels_sha256': hashlib.sha256(labels_file.read_bytes()).hexdigest(),
               'policy': 'template_only; one normalized ID; original CSV train/val/test; CK1alpha included',
               'max_len': max_len, 'embedding_files': len(candidates), 'eligible_samples': len(accepted),
               'split_counts': dict(counts), 'ck1_split_counts': dict(ck1),
               'excluded_reason_counts': dict(Counter(x['reason'] for x in excluded)),
               'validation': 'NPZ headers and PP cache coverage checked; finite arrays checked by training loader',
               'samples': accepted}
    (output_dir/'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='samples'}, ensure_ascii=False, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('embeddings_dir','target_dir','labels_file','output_dir'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--max_len', type=int, default=1500)
    prepare(**vars(parser.parse_args()))
