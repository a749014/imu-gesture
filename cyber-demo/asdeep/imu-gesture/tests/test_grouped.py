import unittest
import tempfile
from pathlib import Path
import numpy as np
from imu_gesture.grouped import HEADER, parse_groups, split_groups
from imu_gesture.model import build_model, save_checkpoint, load_checkpoint


def block(label=1):
    return f'0,{label},1,0,0,0,0,180,179,0,0\n0.1,{label},1,0,0,0,0,180,-179,0,0'


class GroupTests(unittest.TestCase):
    def test_boundaries_short_and_angles(self):
        for separator in ['\n\n', '\n  \n', '\n']:
            X,y,m = parse_groups(','.join(HEADER)+'\n'+block()+separator+block())
            self.assertEqual(X.shape, (2,256,9))
            self.assertEqual(len(set(i['trial_id'] for i in m)),2)
            self.assertAlmostEqual(float(X[0,-1,6]),np.deg2rad(2),places=6)
            self.assertAlmostEqual(float(X[0,0,0]),9.80665,places=5)
            self.assertAlmostEqual(float(X[0,0,5]),np.pi,places=6)

    def test_invalid(self):
        for b in [block(10), block().replace('0.1,1','0.1,2'), block().replace('179','nan'), block().replace('0.1,1','-1,1')]:
            with self.assertRaises(ValueError):
                parse_groups(','.join(HEADER)+'\n'+b)

    def test_prediction_allows_any_integer_label(self):
        # 预测不依赖标签：10（无动作）等 1..9 之外的整数也必须能解析
        text = ','.join(HEADER) + '\n' + block(10) + '\n\n' + block(0)
        X, y, m = parse_groups(text, 'test.csv', strict_labels=False)
        self.assertEqual(X.shape, (2, 256, 9))
        self.assertEqual([i['movement_id'] for i in m], [10, 0])
        # 组内标签仍必须恒定
        with self.assertRaises(ValueError):
            parse_groups(','.join(HEADER)+'\n'+block(10).replace('0.1,10','0.1,11'), strict_labels=False)

    def test_idle_gate(self):
        from imu_gesture.predict_groups import detect_idle, motion_stats
        still = np.zeros((8, 9), dtype=np.float32)
        still[:, 0] = 9.80665                                  # 静止：只有恒定重力
        moving = still.copy()
        moving[:, 0] = 9.80665 + np.linspace(-2, 2, 8)         # 有动作：加速度起伏
        moving[:, 4] = np.linspace(-1, 1, 8)                   # 有动作：陀螺仪起伏
        X = np.stack([still, moving])
        g, a = motion_stats(X)
        self.assertLess(g[0], 0.1); self.assertLess(a[0], 0.25)
        self.assertGreater(g[1], 0.1); self.assertGreater(a[1], 0.25)
        self.assertEqual(detect_idle(X).tolist(), [True, False])

    def test_split(self):
        y=np.repeat(np.arange(9),5)
        tr,va,te=split_groups(y)
        self.assertFalse(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        for s in (tr,va,te):
            self.assertEqual(len(set(y[s])),9)
        with self.assertRaises(ValueError): split_groups(np.array([0,0]))

    def test_checkpoint_legacy_and_new(self):
        import shutil
        import torch
        torch.set_num_threads(2)
        # 注意：不要用 tempfile.mkdtemp —— Windows 下它创建的目录带受限 ACL，
        # 会让 torch.save 报 "open file failed with error code: 5"。
        d = Path(__file__).parent / '_unit_tmp'
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        try:
            for channels in (6, 9):
                m = build_model(9, in_ch=channels).eval()
                p = d / 'model.pt'
                save_checkpoint(p, m, {'gestures': [{}] * 9}, np.zeros(channels), np.ones(channels))
                if channels == 6:
                    c = torch.load(p, weights_only=False)
                    c.pop('in_ch')
                    torch.save(c, p)
                restored = load_checkpoint(p)['model']
                x = torch.randn(2, channels, 256)
                with torch.no_grad():
                    torch.testing.assert_close(m(x), restored(x))
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__=='__main__': unittest.main()
