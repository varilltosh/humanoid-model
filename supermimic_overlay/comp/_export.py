"""Deploy-bundle export without BONES-SEED (helper for comp/export.sh; run in the training env).

Upstream `python -m supermimic.deploy.export --cmd config|onnx` builds a tiny env from
data/npz/bones_seed/neutral_idle_loop_001__A081.npz only to read robot constants / to get "real" parity inputs.
This wrapper calls the same upstream functions (no upstream change) with a clip we do have:
  * config(): NPZ_DIR -> --const-npz-dir, clip -> --const-clip (default data/npz/custom_dance/stand_idle)
  * onnx():   TEST_CLIPS -> the exported goal tables of --clips (deploy_artifacts/clips/<clip>.npz) for the real-input parity
  * clips():  goal tables of --clips from --npz-dir
Then writes policy_ir9.onnx (same graph, IR version 9, for PC2's older onnxruntime; recipe from docs/DEPLOY_G1.md) and
checks ONNX(IR10), ONNX(IR9) and the torch policy against each other on random and real inputs.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import supermimic.deploy.export as ex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path, help="training checkpoint .pt")
    ap.add_argument("--name", required=True, help="bundle name -> deploy_artifacts/<name>/")
    ap.add_argument("--clips", nargs="*", default=[], help="clip names to export goal tables for")
    ap.add_argument("--npz-dir", type=Path, default=Path("data/npz/custom_dance"), help="npz dir of --clips")
    ap.add_argument("--const-npz-dir", type=Path, default=Path("data/npz/custom_dance"))
    ap.add_argument("--const-clip", default="stand_idle")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    art = ex.ART
    ck = art / "ckpts" / f"{a.name}.pt"  # export names the bundle after the checkpoint file stem
    ck.parent.mkdir(parents=True, exist_ok=True)
    if not ck.exists() or ck.resolve() != a.ckpt.resolve():
        shutil.copy2(a.ckpt, ck)
    ckpts = (str(ck),)
    rep: dict = {}

    if a.clips:
        print("== clips", a.clips)
        for c in a.clips:
            if (art / "clips" / f"{c}.npz").exists():
                print(f"  exists: {art / 'clips' / f'{c}.npz'} (kept)")
            else:
                ex.clips(tuple([c]), npz_dir=a.npz_dir)

    print(f"== config (robot constants from {a.const_npz_dir}/{a.const_clip}.npz instead of BONES-SEED)")
    ex.NPZ_DIR = a.const_npz_dir
    rep["config"] = ex.config(ckpts, a.device, clip=a.const_clip)

    parity_clips = tuple(c for c in a.clips if (art / "clips" / f"{c}.npz").exists())
    if not parity_clips:
        raise SystemExit("onnx parity needs at least one exported goal table: pass --clips <clip>")
    ex.TEST_CLIPS = parity_clips
    print("== onnx (parity clips:", parity_clips, ")")
    rep["onnx"] = ex.onnx(ckpts)

    # ---- IR9 copy + three-way parity
    import onnx
    ort = ex.import_ort()
    d = art / a.name
    m = onnx.load(str(d / "policy.onnx"))
    ir_orig = m.ir_version
    m.ir_version = 9
    onnx.save(m, str(d / "policy_ir9.onnx"))
    onnx.checker.check_model(onnx.load(str(d / "policy_ir9.onnx")))
    from supermimic.eval.benchmark import load_policy_from_checkpoint

    policy, _ = load_policy_from_checkpoint(ck, "cpu")
    g = torch.Generator().manual_seed(1)
    O = (torch.randn(128, 930, generator=g) * 0.5).numpy()
    G = (torch.randn(128, 680, generator=g) * 0.5).numpy()
    ro, rg = ex.real_inputs(d / "deploy_config.json", [art / "clips" / f"{c}.npz" for c in parity_clips])
    O = np.concatenate([O, ro]); G = np.concatenate([G, rg])  # noqa: E702
    with torch.no_grad():
        ref = policy(torch.as_tensor(O), torch.as_tensor(G)).numpy()
    outs = {}
    for f in ("policy.onnx", "policy_ir9.onnx"):
        s = ort.InferenceSession(str(d / f), providers=["CPUExecutionProvider"])
        outs[f] = np.concatenate([s.run(["action"], {"obs": O[i:i + 1], "goal": G[i:i + 1]})[0] for i in range(len(O))])
    par = {
        "n": int(len(O)),
        "ir_version_orig": int(ir_orig),
        "max_abs_diff_onnx_vs_torch": float(np.abs(outs["policy.onnx"] - ref).max()),
        "max_abs_diff_ir9_vs_torch": float(np.abs(outs["policy_ir9.onnx"] - ref).max()),
        "max_abs_diff_ir9_vs_onnx": float(np.abs(outs["policy_ir9.onnx"] - outs["policy.onnx"]).max()),
        "max_abs_action": float(np.abs(ref).max()),
    }
    rep["parity"] = par
    print("== parity", json.dumps(par))
    ok = par["max_abs_diff_onnx_vs_torch"] < 1e-4 and par["max_abs_diff_ir9_vs_torch"] < 1e-4
    (d / "export_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"PARITY {'PASS' if ok else 'FAIL'} (tolerance 1e-4) -> {d}/export_report.json")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
