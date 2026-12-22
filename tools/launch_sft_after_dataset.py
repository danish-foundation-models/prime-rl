"""Resolve one-epoch SFT schedule from a completed packed dataset and submit natively."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tomllib


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();r=a.root.resolve()
    source=(r/"config-template.toml").read_text();cfg=tomllib.loads(source)
    runtime=Path(cfg["slurm"]["project_dir"])
    if a.dry_run:
        print(json.dumps(dict(dataset=cfg["data"]["path"],model=cfg["model"]["name"],lr=cfg["optim"]["lr"],runtime=str(runtime),schedule="one epoch, 5% warmup",evals="50 then every250; broad every500")))
        return
    assert not (r/"submission-started").exists(), "Inspect prior job before retry"
    dataset=Path(cfg["data"]["path"]);payload=(dataset/"tokenized_shards.json").read_bytes()
    m=json.loads(payload);ready=json.loads((dataset/"_READY").read_text())
    assert m["format"]==ready["format"]=="prime-rl-packed-sft-v1"
    assert ready["manifest_sha256"]==hashlib.sha256(payload).hexdigest()
    assert m["seq_len"]==cfg["data"]["seq_len"]==131072
    rows=m["stats"]["packed_rows"];assert isinstance(rows,int) and rows>0
    steps=math.ceil(rows/cfg["data"]["batch_size"]);warmup=math.ceil(steps*0.05)
    for key,value in (("max_steps",steps),("warmup_steps",warmup),("decay_steps",steps-warmup)):
        source,n=re.subn(r"^"+key+r" = [0-9]+$",key+" = "+str(value),source,flags=re.M);assert n==1
    source=re.sub(r"^# One pass:.*$",f"# One pass: {rows} packed rows / batch {cfg['data']['batch_size']}.",source,flags=re.M)
    config=r/"resolved-input.toml";config.write_text(source)
    (r/"dataset-handoff.json").write_text(json.dumps(dict(rows=rows,steps=steps,warmup=warmup,manifest_sha256=ready["manifest_sha256"]),indent=2)+"\n")
    env={k:v for k,v in os.environ.items() if not k.startswith(("SLURM_","SBATCH_","SRUN_"))}
    env["CONFIG"]=str(config)
    env["SINGULARITY_BINDPATH"]="/pfs/lustrep4/scratch/project_465002751:/pfs/lustrep4/scratch/project_465002751,/pfs/lustrep4/scratch/project_465002751:/scratch/project_465002751"
    result=subprocess.run([str(runtime/"scripts/lumi_submit_sft.sh"),"--dry-run"],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (r/"native-render.log").write_text(result.stdout);result.check_returncode()
    clean=re.sub(r"\x1b\[[0-9;]*[mK]","",result.stdout);script=re.findall(r"^\s*sbatch (\S+)",clean,re.M)[-1]
    subprocess.run(["bash","-n",script],check=True)
    text=Path(script).read_text();assert "watch_sft_checkpoint_evals.py" in text and "/prl-tmp" in text
    (r/"submission-started").write_text("Inspect sft-job.txt and Slurm before retry.\n")
    job=subprocess.check_output(["sbatch","--parsable",script],env=env,text=True).strip().split(";")[0]
    (r/"sft-job.txt").write_text(job+"\n");print(json.dumps(dict(sft_job=job,steps=steps)))


if __name__=="__main__":main()
