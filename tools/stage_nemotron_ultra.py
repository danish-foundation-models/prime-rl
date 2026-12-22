#!/usr/bin/env python3
"""Resume a pinned public Ultra download into HF_HOME, verifying each full file."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, threading, time
from pathlib import Path
from huggingface_hub import hf_hub_download


def atomic(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def hashes(path):
    sha=hashlib.sha256();git=hashlib.sha1()
    git.update(('blob '+str(path.stat().st_size)+'\0').encode())
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):
            sha.update(data);git.update(data)
    return sha.hexdigest(),git.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    hf=Path(os.environ['HF_HOME']).resolve()
    expected=Path('/scratch/project_465002751/.cache/huggingface').resolve()
    if hf!=expected:raise RuntimeError('Use only the new-project standard HF_HOME')
    metadata=json.loads(a.metadata.read_text());repo=metadata['id'];revision=metadata['sha']
    if repo!='nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16' or revision!='77df655d5e9f8362164ed14dd8b48f8bce657498':
        raise RuntimeError('Unexpected unpinned model metadata')
    a.output.mkdir(parents=True,exist_ok=True)
    names={'config.json','tokenizer_config.json','tokenizer.json','chat_template.jinja','generation_config.json','special_tokens_map.json','model.safetensors.index.json','README.md','LICENSE','LICENSE.txt'}
    files=[s for s in metadata['siblings'] if s['rfilename'].endswith('.safetensors') or s['rfilename'] in names]
    spec={'repo_id':repo,'revision':revision,'metadata_path':str(a.metadata.resolve()),'metadata_sha256':hashlib.sha256(a.metadata.read_bytes()).hexdigest(),'workers':a.workers,'files':files,'HF_HOME':str(hf),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'training_admitted':False}
    sp=a.output/'spec.json'
    if sp.exists() and json.loads(sp.read_text())!=spec:raise RuntimeError('Immutable staging spec changed')
    atomic(sp,spec)
    verified={}
    ledger=a.output/'verified-files.jsonl'
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r=json.loads(line);verified[r['filename']]=r
    lock=threading.Lock();started=time.time();failures=[]
    events=(a.output/'events.jsonl').open('a')
    def event(kind,**fields):
        with lock:
            row={'unix':time.time(),'event':kind,**fields};events.write(json.dumps(row)+'\n');events.flush();print(json.dumps(row),flush=True)
    def progress():
        atomic(a.output/'progress.json',{'pid':os.getpid(),'verified_files':len(verified),'total_files':len(files),'verified_bytes':sum(r['bytes'] for r in verified.values()),'expected_bytes':sum(r['size'] for r in files),'updated_unix':time.time(),'elapsed_seconds_this_session':time.time()-started,'failures':failures,'training_admitted':False})
    def one(item):
        filename=item['rfilename'];old=verified.get(filename)
        if old and Path(old['path']).exists() and Path(old['path']).stat().st_size==old['bytes']:
            # A durable previous full SHA verification is reusable only with the
            # same immutable blob identity and unchanged filesystem metadata.
            st=Path(old['path']).stat()
            if st.st_mtime_ns==old.get('mtime_ns') and str(Path(old['path']).resolve())==old['resolved_blob']:
                event('verified_resume',filename=filename);return old
        event('download_started',filename=filename,bytes=item['size'])
        for attempt in range(4):
            try:
                path=Path(hf_hub_download(repo_id=repo,filename=filename,revision=revision,force_download=attempt>0))
                resolved=path.resolve()
                if not resolved.is_relative_to(hf):raise RuntimeError('Downloaded model escaped new HF cache')
                if path.stat().st_size!=item['size']:raise RuntimeError('File size mismatch')
                sha,git=hashes(path)
                expected_sha=item.get('lfs',{}).get('sha256')
                if expected_sha and sha!=expected_sha:raise RuntimeError('LFS SHA256 mismatch')
                if not expected_sha and git!=item['blobId']:raise RuntimeError('Git blob SHA1 mismatch')
                result={'filename':filename,'path':str(path),'resolved_blob':str(resolved),'bytes':path.stat().st_size,'sha256':sha,'git_blob_sha1':git,'expected_lfs_sha256':expected_sha,'mtime_ns':path.stat().st_mtime_ns,'verified_unix':time.time()}
                with lock:
                    with ledger.open('a') as handle:handle.write(json.dumps(result)+'\n');handle.flush();os.fsync(handle.fileno())
                    verified[filename]=result;progress()
                event('verified',filename=filename,bytes=result['bytes'],sha256=sha);return result
            except Exception as exc:
                event('retry',filename=filename,attempt=attempt,error=type(exc).__name__+':'+str(exc)[:500])
                if attempt==3:raise
                time.sleep(min(60,5*(2**attempt)))
    atomic(a.output/'process.json',{'pid':os.getpid(),'started_unix':started,'repo_id':repo,'revision':revision,'training_admitted':False})
    progress()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(one,item):item['rfilename'] for item in files}
        for future in concurrent.futures.as_completed(futures):
            try:future.result()
            except Exception as exc:
                with lock:failures.append({'filename':futures[future],'error':str(exc)});progress()
    if failures:raise RuntimeError('Some files failed; rerun the same staging command to resume')
    index=Path(verified['model.safetensors.index.json']['path'])
    needed=set(json.loads(index.read_text())['weight_map'].values())
    if len(needed)!=225 or needed!={n for n in verified if n.endswith('.safetensors')}:raise RuntimeError('Pinned index/shard set mismatch')
    result={'repo_id':repo,'revision':revision,'spec_sha256':hashlib.sha256(sp.read_bytes()).hexdigest(),'verified_ledger_sha256':hashlib.sha256(ledger.read_bytes()).hexdigest(),'weight_shards':len(needed),'weight_bytes':sum(verified[n]['bytes'] for n in needed),'all_index_shards_size_and_sha256_verified':True,'files':verified,'completed_unix':time.time(),'training_admitted':False}
    atomic(a.output/'COMPLETE.json',result);events.close();print('STAGING_COMPLETE',flush=True)


if __name__=='__main__':main()
