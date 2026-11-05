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
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row.get('sample_id', '')).strip()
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


def run_predict(pybin: str, script_dir: Path, root: Path, ckpt: Path, boltz2_ckpt: Path, device: str, out_csv: Path, primary_target: str, formal: bool):
    cmd = [
        pybin,
        str(script_dir / 'batch_predict_test_results_root.py'),
        '--test_results_root', str(root),
        '--model_checkpoint', str(ckpt),
        '--boltz2_checkpoint', str(boltz2_ckpt),
        '--device', device,
        '--output_csv', str(out_csv),
        '--primary_target', primary_target,
    ]
    if formal:
        cmd.append('--use_formal_target_logic')
    subprocess.run(cmd, cwd=str(script_dir), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_out', required=True)
    ap.add_argument('--best_ckpt', required=True)
    ap.add_argument('--boltz2_checkpoint', required=True)
    ap.add_argument('--python_bin', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--test_results_root', required=True, help='GSPT1 test results_root directory')
    ap.add_argument('--test1_results_root', required=True, help='IKZF1 test results_root directory')
    ap.add_argument('--excel', required=True, help='Local evaluation labels workbook')
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    run_out = Path(args.run_out)
    ckpt = Path(args.best_ckpt)
    boltz2_ckpt = Path(args.boltz2_checkpoint)
    test_root = Path(args.test_results_root)
    test1_root = Path(args.test1_results_root)
    excel = Path(args.excel)

    jobs = [
        ('test_all_plain', test_root, test_root / 'posttrain_model_predictions_plain.csv', 'GSPT1', False, 'K'),
        ('test_all_formal_gspt1', test_root, test_root / 'posttrain_model_predictions_formal_gspt1.csv', 'GSPT1', True, 'K'),
        ('test1_plain', test1_root, test1_root / 'posttrain_model_predictions_plain.csv', 'IKZF1', False, 'L'),
        ('test1_formal_ikzf1', test1_root, test1_root / 'posttrain_model_predictions_formal_ikzf1.csv', 'IKZF1', True, 'L'),
    ]

    summary = {'best_ckpt': str(ckpt), 'jobs': []}
    label_maps = {'K': read_label_map(excel, 'K'), 'L': read_label_map(excel, 'L')}

    for name, root, out_csv, target, formal, col in jobs:
        run_predict(args.python_bin, script_dir, root, ckpt, boltz2_ckpt, args.device, out_csv, target, formal)
        metrics = eval_csv(out_csv, label_maps[col])
        summary['jobs'].append({
            'name': name,
            'output_csv': str(out_csv),
            'label_col': col,
            'metrics': metrics,
        })
        acc = metrics['accuracy']
        acc_str = 'NA' if acc is None else f"{acc*100:.2f}%"
        print(f"[POST-EVAL] {name}: {metrics['correct']}/{metrics['n']} = {acc_str}")

    out_json = run_out / 'posttrain_generalization_eval.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[POST-EVAL] saved: {out_json}")


if __name__ == '__main__':
    main()
