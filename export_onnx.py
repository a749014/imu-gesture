#!/usr/bin/env python3
"""Export every ``.pt`` / ``.pth`` weight in this project to ONNX.

Each checkpoint is written next to its source file with the same stem and an
``.onnx`` suffix (``model.pt`` -> ``model.onnx``).  The exported graph is the
torch model itself (eval mode, raw logits); all numpy preprocessing that lives
in the adapters is intentionally left outside the graph.

Usage:
    /path/to/python export_onnx.py            # convert all weights
    /path/to/python export_onnx.py a.pt b.pt  # convert selected files

Example:
    python export_onnx.py cyber-demo/dxz/moe_seqonly_best.pth
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
CYBER = ROOT / "cyber-demo"
KPY_DEMO = ROOT / "kpy-racing" / "demo_kpy"
OPSET = 17


def _load_module(name: str, path: Path):
    """Load a Python file under a private module name.

    Parameters:
        name: Key registered in ``sys.modules``.
        path: Python source file to load.

    Returns:
        The imported module.

    Example:
        m = _load_module("kpy_resnet1d_model", CYBER / "kpy/.../imu_model.py")
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Wrappers that give every model one clean tensor-in -> logits-out signature.
# --------------------------------------------------------------------------- #
class LqcWrapper(nn.Module):
    """GestureNet(seq, valid, glob) -> GestureNet(seq) with all-valid mask."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        valid = torch.ones(seq.shape[0], seq.shape[2], dtype=torch.bool, device=seq.device)
        glob = seq.new_zeros(seq.shape[0], 0)
        return self.net(seq, valid, glob)


class DxzSeqOnly(nn.Module):
    """MoEFeatureNet with only the sequence branch, returning logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.model(seq, None)["logits"]


class DxzFusion(nn.Module):
    """MoEFeatureNet with sequence + global branches, returning logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, seq: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        return self.model(seq, glob)["logits"]


# --------------------------------------------------------------------------- #
# Per-family loaders: return (export_module, input_names, dummy_inputs)
# --------------------------------------------------------------------------- #
def _prepare_kpy(path: Path):
    module = _load_module(
        "kpy_resnet1d_model", CYBER / "kpy/resnet1d_features_v2_project/imu_model.py"
    )
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = module.ResNet1D(
        in_channels=int(ck["in_channels"]),
        global_dim=int(ck["global_dim"]),
        num_classes=len(ck["classes"]),
        width=int(ck["width"]),
        dropout=float(ck["dropout"]),
    )
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    args = (torch.randn(1, int(ck["in_channels"]), 400), torch.randn(1, int(ck["global_dim"])))
    return model, ["sequence", "global_features"], args


def _prepare_lqc(path: Path):
    net = _load_module("lqc_net", CYBER / "lqc/model/net.py")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = net.GestureNet(
        int(cfg["n_seq_channels"]),
        int(cfg["n_global"]),
        hidden=int(cfg["hidden"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    wrapper = LqcWrapper(model)
    args = (torch.randn(1, int(cfg["n_seq_channels"]), 400),)
    return wrapper, ["sequence"], args


def _prepare_dxz(path: Path):
    infer = _load_module("dxz_infer", CYBER / "dxz/infer.py")
    bundle = infer.load_checkpoint(path)
    cfg = bundle["cfg"]
    model = infer.build_model(cfg)
    model.load_state_dict(bundle["model_state"])
    model.eval()
    seq = torch.randn(1, int(cfg.get("in_channels", 11)), int(cfg.get("seq_len", 400)))
    if bool(cfg.get("use_global", True)) and int(cfg.get("global_dim", 0)) > 0:
        glob = torch.randn(1, int(cfg["global_dim"]))
        return DxzFusion(model), ["sequence", "global_features"], (seq, glob)
    return DxzSeqOnly(model), ["sequence"], (seq,)


def _prepare_dyc(path: Path):
    module = _load_module("dyc_model", CYBER / "dyc/imu_gesture/model.py")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n_cls = len(ck["config"]["gestures"])
    in_ch = int(ck.get("in_ch", 6))
    model = module.build_model(n_cls, in_ch=in_ch)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    args = (torch.randn(1, in_ch, 400),)
    return model, ["sequence"], args


def _prepare_asdeep(path: Path):
    module = _load_module(
        "asdeep_model", CYBER / "asdeep/imu-gesture/imu_gesture/model.py"
    )
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n_cls = len(ck["config"]["gestures"])
    in_ch = int(ck.get("in_ch", 6))
    if ck.get("arch", "imunet") == "fusion":
        n_global = int(ck["n_global"])
        model = module.build_fusion_model(n_cls, in_ch=in_ch, n_global=n_global)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        args = (torch.randn(1, in_ch, 400), torch.randn(1, n_global))
        return model, ["sequence", "global_features"], args
    model = module.build_model(n_cls, in_ch=in_ch)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ["sequence"], (torch.randn(1, in_ch, 400),)


FAMILIES = [
    ("kpy-racing/demo_kpy/", _prepare_kpy),
    ("cyber-demo/kpy/", _prepare_kpy),
    ("cyber-demo/g2g5_", _prepare_kpy),
    ("cyber-demo/lqc/", _prepare_lqc),
    ("cyber-demo/lqc_g2_s42_aug/", _prepare_lqc),
    ("cyber-demo/dxz/", _prepare_dxz),
    ("cyber-demo/dyc/", _prepare_dyc),
    ("cyber-demo/asdeep/", _prepare_asdeep),
]


def _factory_for(path: Path):
    rel = path.relative_to(ROOT).as_posix()
    for prefix, factory in FAMILIES:
        if rel.startswith(prefix):
            return factory
    raise ValueError(f"no exporter registered for {rel}")


def export_one(path: Path) -> Path:
    """Export one checkpoint to ``<same dir>/<same stem>.onnx``."""
    factory = _factory_for(path)
    model, input_names, args = factory(path)
    model.eval()
    output_names = ["logits"]
    dynamic_axes = {name: {0: "batch"} for name in input_names + output_names}
    out_path = path.with_suffix(".onnx")

    with torch.no_grad():
        reference = model(*args).numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            args,
            str(out_path),
            dynamo=False,
            opset_version=OPSET,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    # Validate the ONNX graph against the torch reference with onnxruntime.
    import onnxruntime as ort

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feeds = {name: tensor.numpy() for name, tensor in zip(input_names, args)}
    actual = session.run(None, feeds)[0]
    max_diff = float(np.max(np.abs(actual - reference)))

    # Also confirm dynamic batch works with batch=2.
    feeds2 = {name: np.concatenate([t.numpy(), t.numpy()], axis=0) for name, t in zip(input_names, args)}
    actual2 = session.run(None, feeds2)[0]
    shape_ok = actual2.shape[0] == 2

    status = "OK" if max_diff < 1e-4 and shape_ok else "MISMATCH"
    print(f"[{status}] {path.relative_to(ROOT)} -> {out_path.name} "
          f"(max|diff|={max_diff:.2e}, out={tuple(reference.shape)})")
    if status != "OK":
        raise RuntimeError(f"ONNX validation failed for {path}: max_diff={max_diff}")
    return out_path


def main(argv: list[str]) -> int:
    if argv:
        targets = [Path(a).resolve() for a in argv]
    else:
        targets = sorted(
            p for p in ROOT.rglob("*") if p.suffix.lower() in (".pt", ".pth") and p.is_file()
        )
    print(f"exporting {len(targets)} checkpoint(s) to ONNX (opset {OPSET})")
    for path in targets:
        export_one(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
