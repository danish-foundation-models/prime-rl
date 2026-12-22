"""Validate completed fresh distillation and queue native 128K smoke then v7 SFT."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    bench = root.parents[2]
    runtime = bench / "tmp/apertus-sink4-20260909"
    if args.dry_run:
        print(f"After final export: validate full paired KL/NLL and reload, create {root}/model-hf-128k, native dry-run smoke and SFT, submit smoke then afterok SFT via {runtime}")
        return
    assert not (root / "sft-submission-started").exists(), "Submission already attempted; inspect job records before retry"
    assert (root / "continued/COMPLETE").is_file()
    assert (root / "model-hf-64k/EXPORT_COMPLETE").is_file()
    rows = []
    for f in sorted((root / "continued").glob("rank-*.jsonl")):
        rows.extend(json.loads(line) for line in f.read_text().splitlines())
    for r in rows:
        for key in ("loss", "grad_norm", "kl", "nll", "teacher_nll"):
            if key in r:
                assert math.isfinite(r[key]), (key, r)
    for phase, count in (("align",32),("kl",256)):
        assert {r["step"] for r in rows if r["event"] == "train" and r["phase"] == phase} == set(range(1,count+1))
    panels = {}
    for phase, step in (("initial",0),("kl",256)):
        selected = [r for r in rows if r["event"] == "validation" and r.get("panel") == "full" and r["phase"] == phase and r["step"] == step]
        panels[phase] = {(r["group"],r["length"],r["bucket"]):r for r in selected}
    assert panels["initial"].keys() == panels["kl"].keys()
    report = []
    for length in (8192,16384,32768,65536):
        for kind, bucket in (("natural","all"),("recall","answer")):
            before = [r for r in panels["initial"].values() if r["length"] == length and r["kind"] == kind and r["bucket"] == bucket]
            assert len(before) == 64
            after = [panels["kl"][(r["group"],length,bucket)] for r in before]
            for a,b in zip(before,after):
                assert abs(a["teacher_nll"]-b["teacher_nll"]) < 1e-5
            means = {phase:{m:sum(r[m] for r in group)/64 for m in ("kl","nll")} for phase,group in (("initial",before),("final",after))}
            if kind == "natural":
                assert means["final"]["nll"] <= means["initial"]["nll"] + 0.02, (length,means)
            if length > 8192:
                assert means["final"]["kl"] < means["initial"]["kl"], (length,kind,means)
            report.append(dict(length=length,kind=kind,**means))
    aligned = {(r["group"],r["length"],r["bucket"]):r for r in rows if r["event"] == "validation" and r["phase"] == "align"}
    reloaded = {(r["group"],r["length"],r["bucket"]):r for r in rows if r["event"] == "validation" and r["phase"] == "kl" and r["step"] == 0}
    assert aligned and aligned.keys() == reloaded.keys()
    assert all(aligned[k][m] == reloaded[k][m] for k in aligned for m in ("kl","nll"))
    source = root / "model-hf-64k"
    config = json.loads((source / "config.json").read_text())
    assert config["layer_types"].count("full_attention") == 12
    assert config["layer_types"].count("sliding_attention") == 20
    assert config["prefix_sink_tokens"] == 4 and config["sliding_window"] == 8192
    assert config["max_position_embeddings"] == 65536 and config["rope_parameters"]["factor"] == 8
    index = json.loads((source / "model.safetensors.index.json").read_text())
    assert all((source / s).is_file() and (source / s).stat().st_size > 0 for s in set(index["weight_map"].values()))
    config["dtype"] = "float32"
    config["max_position_embeddings"] = 131072
    config["rope_parameters"]["factor"] = 16.0
    target = root / "model-hf-128k"
    target.mkdir()  # Never overwrite an existing model alias.
    for f in source.iterdir():
        if f.name not in ("config.json","EXPORT_COMPLETE") and f.is_file():
            (target / f.name).symlink_to(f)
    (target / "config.json").write_text(json.dumps(config,indent=2)+"\n")
    (root / "sft-gate-results.json").write_text(json.dumps(report,indent=2)+"\n")
    env = os.environ.copy()
    env["SFT_QUICK_EVAL_WATCH"] = "0"
    scripts = {}
    for mode in ("smoke","full"):
        env["CONFIG"] = str(root / f"sft-{mode}.toml")
        result = subprocess.run([str(runtime / "scripts/lumi_submit_sft.sh"),"--dry-run"],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (root / f"sft-{mode}-render.log").write_text(result.stdout)
        result.check_returncode()
        clean = re.sub(r"\x1b\[[0-9;]*[mK]", "", result.stdout)
        matches = re.findall(r"^\s*sbatch (\S+)",clean,re.M)
        assert matches, result.stdout[-2000:]
        scripts[mode] = matches[-1]
        subprocess.run(["bash","-n",scripts[mode]],check=True)
        text = Path(scripts[mode]).read_text()
        assert str(runtime) in text or str(runtime).replace("/pfs/lustrep4", "") in text
    (root / "sft-submission-started").write_text("Inspect sft-job-*.txt before any retry.\n")
    submit_env = {k:v for k,v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))}
    smoke = subprocess.check_output(["sbatch","--parsable",scripts["smoke"]],text=True,env=submit_env).strip().split(";")[0]
    (root / "sft-job-smoke.txt").write_text(smoke+"\n")
    full = subprocess.check_output(["sbatch","--parsable",f"--dependency=afterok:{smoke}","--kill-on-invalid-dep=yes",scripts["full"]],text=True,env=submit_env).strip().split(";")[0]
    (root / "sft-job-full.txt").write_text(full+"\n")
    print(json.dumps(dict(smoke_job=smoke,sft_job=full)))


if __name__ == "__main__":
    main()
