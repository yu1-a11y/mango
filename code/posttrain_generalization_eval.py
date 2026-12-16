#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_label_map(xlsx_path: Path, col_letter: str) -> dict:
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", NS):
                parts = [t.text or "" for t in si.findall(".//main:t", NS)]
                shared.append("".join(parts))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    out = {}
    for row in sheet.findall('.//main:row', NS):
        cells = {}
        for c in row.findall('main:c', NS):
            ref = c.attrib.get('r', '')
            col = ''.join(ch for ch in ref if ch.isalpha())
            v = c.find('main:v', NS)
            val = '' if v is None or v.text is None else v.text
            if c.attrib.get('t') == 's' and val != '':
                val = shared[int(val)]
            elif c.attrib.get('t') == 'inlineStr':
                val = ''.join(t.text or '' for t in c.findall('.//main:t', NS))
            cells[col] = val
        sid = str(cells.get('A', '')).strip()
        label = str(cells.get(col_letter, '')).strip()
        if sid and label and sid != 'sample_id':
            out[sid] = label
    return out


def allowed_classes(label_text: str):
    text = str(label_text).strip()
    if not text:
        return None
    if '中低' in text:
        return {0, 1}
    if '高' in text:
        return {2}
    if '低' in text:
        return {0}
    if '中' in text:
        return {1}
    return None


def eval_csv(csv_path: Path, label_map: dict) -> dict:
    total = 0
    correct = 0
    rows = []
    seen = set()
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row.get('sample_id', '')).strip()
            if sid in seen:
                raise ValueError(f'Duplicate prediction ID: {sid}')
            seen.add(sid)
            if sid not in label_map:
                continue
            pred = row.get('model_pred_class_3', '')
            if pred == '':
                continue
            pred = int(float(pred))
            allowed = allowed_classes(label_map[sid])
            if allowed is None:
                continue
            ok = pred in allowed
            total += 1
            correct += int(ok)
            rows.append({
                'sample_id': sid,
                'label_text': label_map[sid],
                'pred_class_3': pred,
                'correct': ok,
            })
    return {
        'n': total,
        'correct': correct,
        'accuracy': (correct / total) if total else None,
        'rows': rows,
    }


def prepare_job(root, output_dir, target, label_map):
    from precompute_pp_quality_cache import load_conf, analyze_pre_affinity
    files = sorted(root.glob('boltz_results_*/predictions/*/embeddings_*.npz'))
    if not files:
        raise FileNotFoundError(f'No embeddings under {root}')
    ids, rows = set(), []
    for path in files:
        sid = path.stem.removeprefix('embeddings_')
        if sid in ids:
            raise ValueError(f'Duplicate generalization ID {sid} in {root}')
        ids.add(sid)
        pre = path.parent / f'pre_affinity_{sid}.npz'
        conf = path.parent / f'confidence_{sid}_model_0.json'
        if not pre.is_file() or not conf.is_file():
            raise FileNotFoundError(f'PP quality inputs missing for {sid}: {pre}, {conf}')
        stats = {**load_conf(conf), **analyze_pre_affinity(pre)}
        rows.append({'record_id': sid, 'normalized_id': sid, **stats})
    cache_path = output_dir / f'{target}_pp_quality_cache.csv'
    with cache_path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    annotated = sorted(sid for sid in ids if allowed_classes(label_map.get(sid, '')) is not None)
    if not annotated:
        raise ValueError(f'No labelled generalization samples for {target}')
    return {'target': target, 'root': str(root), 'sample_ids': sorted(ids),
            'embedding_count': len(files), 'labelled_ids': annotated,
            'labelled_count': len(annotated), 'pp_cache': str(cache_path),
            'missing_labelled_ids': sorted(set(label_map)-ids)}


def main():
    ap = argparse.ArgumentParser(description='One final generalization evaluation, with matching template PP features.')
    ap.add_argument('--run_out', required=True)
    ap.add_argument('--best_ckpt')
    ap.add_argument('--boltz2_checkpoint', required=True)
    ap.add_argument('--python_bin', default=sys.executable)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--test_results_root', required=True)
    ap.add_argument('--test1_results_root', required=True)
    ap.add_argument('--excel', required=True)
    ap.add_argument('--training_manifest')
    ap.add_argument('--prepare_only', action='store_true', help='Check inputs and prepare PP features without loading a model')
    args = ap.parse_args()
    script_dir = Path(__file__).resolve().parent
    predictor = script_dir/'batch_predict_test_results_root.py'
    if not predictor.is_file():
        raise FileNotFoundError(f'Prediction helper missing: {predictor}')
    output_dir = Path(args.run_out).resolve()/'generalization'
    output_dir.mkdir(parents=True, exist_ok=True)
    train_ids = set()
    if args.training_manifest:
        train_ids = {x['id'] for x in json.loads(Path(args.training_manifest).read_text())['samples']}
    jobs = []
    for target, root, col in [('GSPT1', args.test_results_root, 'K'), ('IKZF1', args.test1_results_root, 'L')]:
        label_map = read_label_map(Path(args.excel), col)
        job = prepare_job(Path(root).resolve(), output_dir, target, label_map)
        overlap = train_ids & set(job['sample_ids'])
        if overlap:
            raise ValueError(f'Generalization IDs occur in training corpus: {sorted(overlap)}')
        job['label_col'] = col
        jobs.append((job, label_map))
    (output_dir/'input_manifest.json').write_text(json.dumps([j for j, _ in jobs], ensure_ascii=False, indent=2))
    if args.prepare_only:
        print('[GENERALIZATION] Inputs and PP feature caches ready: ' + str(output_dir))
        for job, _ in jobs:
            print(f"[GENERALIZATION] {job['target']}: inputs={job['embedding_count']}, labelled={job['labelled_count']}")
        return
    ckpt = Path(args.best_ckpt).resolve() if args.best_ckpt else None
    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError('A valid --best_ckpt is required for prediction')
    summary = {'best_ckpt': str(ckpt), 'protocol': 'template inputs; complete PP features; no test-based tuning', 'jobs': []}
    for job, label_map in jobs:
        out_csv = output_dir / f"{job['target']}_predictions.csv"
        subprocess.run([args.python_bin, str(predictor), '--test_results_root', job['root'],
                        '--model_checkpoint', str(ckpt), '--boltz2_checkpoint', args.boltz2_checkpoint,
                        '--device', args.device, '--output_csv', str(out_csv),
                        '--primary_target', job['target'], '--pp_quality_cache', job['pp_cache']],
                       cwd=script_dir, check=True)
        metrics = eval_csv(out_csv, label_map)
        if {r['sample_id'] for r in metrics['rows']} != set(job['labelled_ids']):
            raise RuntimeError(f"Prediction coverage mismatch for {job['target']}")
        summary['jobs'].append({**job, 'output_csv': str(out_csv), 'metrics': metrics})
        print(f"[POST-EVAL] {job['target']}: {metrics['correct']}/{metrics['n']} = {metrics['accuracy']:.2%}")
    report = Path(args.run_out).resolve()/'posttrain_generalization_eval.json'
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'[POST-EVAL] saved: {report}')


if __name__ == '__main__':
    main()
