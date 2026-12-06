"""Train nine-channel complete gestures without window leakage."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from .config import load_config
from .grouped import load_groups, split_groups, CHANNELS, VERSION
from .model import save_checkpoint, load_checkpoint
from .train import train_one, plot_confusion, _set_cjk_font


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--config', default='config/gestures_grouped.json')
    p.add_argument('--out', default='runs')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.epochs < 1:
        p.error('--epochs must be positive')
    torch.set_num_threads(args.threads)
    args.cv, args.verbose = 'stratified-independent-groups', True
    cfg = load_config(args.config)
    if cfg.n_classes != 9:
        raise ValueError('Nine-class config required')
    X, y, meta = load_groups(args.data, cfg.window_size)
    out = Path(args.out) / datetime.now().strftime('grouped-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    def write(name, value):
        (out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    write('data_report.json', dict(counts=np.bincount(y, minlength=9).tolist(), groups=meta))
    print(f'Groups={len(X)}, counts={np.bincount(y, minlength=9).tolist()}, shape={X.shape}', flush=True)
    tr, va, te = split_groups(y, args.seed)
    write('split.json', {k: [meta[i]['trial_id'] for i in ids] for k, ids in [('train',tr),('validation',va),('test',te)]})
    model, probs, metrics, pred, true, mean, std = train_one(cfg, X, y, tr, va, te, args)
    preprocessing = dict(version=VERSION, channels=CHANNELS, size=cfg.window_size,
                         resampling='sample-index-linear', gravity_compensation=False)
    save_checkpoint(out/'model.pt', model, cfg.to_dict(), mean, std, extra={'preprocessing': preprocessing})
    restored = load_checkpoint(out/'model.pt')['model']
    xb = torch.from_numpy(((X[te[:2]]-mean)/std).transpose(0,2,1).copy())
    with torch.no_grad():
        np.testing.assert_allclose(model.cpu().eval()(xb).numpy(), restored(xb).numpy(), atol=1e-6)
    cm = confusion_matrix(true, pred, labels=np.arange(9))
    np.save(out/'confusion_matrix.npy', cm)
    _set_cjk_font()
    plot_confusion(cm, cfg.labels(), out/'confusion_matrix.png')
    metrics['evaluation_unit'] = 'complete independent gesture group'
    write('metrics.json', metrics)
    write('test_predictions.json', [dict(trial_id=meta[i]['trial_id'], true_id=int(a)+1,
          predicted_id=int(b)+1, confidence=float(prob.max())) for i,a,b,prob in zip(te,true,pred,probs)])
    cfg.save(out/'config_used.json')
    print(f'SAVED {out}; test accuracy={metrics["test_accuracy"]:.4f}; macro-F1={metrics["test_macro_f1"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
