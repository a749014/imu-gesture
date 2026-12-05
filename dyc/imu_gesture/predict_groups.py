import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .grouped import parse_groups, VERSION, CHANNELS
from .model import load_checkpoint


def predict_csv_text(text, checkpoint, source='<upload>'):
    loaded = load_checkpoint(checkpoint)
    model, ckpt = loaded['model'], loaded['ckpt']
    pre = ckpt.get('extra', {}).get('preprocessing', {})
    if pre.get('version') != VERSION or pre.get('channels') != CHANNELS or ckpt.get('in_ch') != 9:
        raise ValueError('Expected nine-channel complete-gesture checkpoint')
    X, _, meta = parse_groups(text, source, pre['size'])
    results = []
    with torch.no_grad():
        for start in range(0, len(X), 64):
            x = (X[start:start+64] - ckpt['mean']) / ckpt['std']
            probs = model(torch.from_numpy(np.ascontiguousarray(x.transpose(0,2,1)))).softmax(1).numpy()
            for info, prob in zip(meta[start:start+64], probs):
                i = int(prob.argmax())
                results.append(dict(trial_id=info['trial_id'], movement_id=i+1,
                                    label=ckpt['config']['gestures'][i]['label'], confidence=float(prob[i])))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    result = predict_csv_text(Path(a.data).read_text(encoding='utf-8-sig'), a.checkpoint, a.data)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Predicted {len(result)} complete groups')


if __name__ == '__main__':
    main()
