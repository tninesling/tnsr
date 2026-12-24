"""Build an additive local-only bank from checksummed registry_inbox archives."""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib

from ..apollo.bank import chunks, normalized, CHUNK
from ..apollo.deps import allowed
from ..apollo.deps_inventory import BINDING, PLATFORM
from ..apollo.freeze import matrix, metadata, policy, unpack
from ..contracts import SPECIAL, Tokenizer, digest, require
from ..corpus.sources import sha, crate_family
from ..day.codec import encoder, encoded
from .bank import seed, windows, exclude
from .scan import LICENSE, file_license, identify, select_license, source_filter
from .review import fixture, audit_span


def read_crate(root, key, pin, held, names, omit, notices):
    require(re.fullmatch(r'[A-Za-z0-9_-]+-\d+\.\d+\.\d+\.crate',key) and
            key==pin["name"]+"-"+pin["version"]+".crate", "invalid pin identity")
    archive=root/"archives"/key
    require(digest(archive)==pin["sha256"],"incorrect package checksum")
    if PLATFORM.match(pin["name"]) or BINDING.search(pin["name"]):
        omit["platform"]+=1
        return
    with tarfile.open(archive,'r:gz') as tf:
        prefix=key[:-6]+"/"
        manifest=tf.getmember(prefix+"Cargo.toml")
        require(manifest.isfile() and manifest.size<1_000_000,"invalid manifest")
        pkg=tomllib.loads(tf.extractfile(manifest).read().decode())["package"]
        require(pkg["name"]==pin["name"] and pkg["version"]==pin["version"],"bad archive identity")
        family=crate_family(pkg)
        problem=allowed(pkg,family,held,names,False)
        if problem:
            omit[problem]+=1
            return
        files, licenses, nested = {}, {}, {}
        for m in tf:
            if not m.isfile():
                continue
            path=PurePosixPath(m.name[len(prefix):])
            require(m.name.startswith(prefix) and not path.is_absolute() and ".." not in path.parts
                    and str(path)==m.name[len(prefix):],"unsafe member")
            if LICENSE.fullmatch(path.name):
                require(m.size<2_000_000,"large license")
                raw=tf.extractfile(m).read()
                if len(path.parts)==1:
                    licenses[path.name]=identify(raw)
                else:
                    nested.setdefault(path.parent,set()).add(identify(raw))
                target=notices/key/str(path)
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open("xb") as f:
                    f.write(raw)
            elif path.parts[0]=="src" and path.suffix==".rs" and m.size<=192*1024:
                require(path not in files,"duplicate entry")
                files[path]=m
        lic=select_license(pkg.get("license"),set(licenses.values()),True)
        if not lic or pkg.get("license-file"):
            omit["notice_review"]+=1
            return
        for path,m in sorted(files.items()):
            raw=tf.extractfile(m).read()
            reason=source_filter(str(path),raw)
            if not file_license(lic,raw) or any(p in nested and lic not in nested[p] for p in path.parents):
                reason="license_conflict"
            if fixture(str(path)):
                reason="fixture"
            if reason:
                omit[reason]+=1
                continue
            yield dict(version=1, family=family, declared_family=family, revision=pkg["version"],
                       archive_sha256=pin["sha256"], crate=pkg["name"], declared_license=pkg["license"],
                       license=lic, path=str(path), split="train", kind="crate", bucket="deps", origin="deps",
                       prior_file=False, permitted_use="local-training", verification="registry_lockfile",
                       bytes=len(raw), byte_start=0, byte_end=len(raw),sha256=sha(raw),
                       duplicate_group=sha(normalized(raw))),raw


def build(store, root, parent=None, prior_scans=()):
    require(sys.byteorder=="little" and array("H").itemsize==2, "need little-endian u16")
    day=store/"runs/rust-day"
    split=store/"rust-data/split-v2"
    held=set(policy(day,split)["held"])
    inputs={"tokenizer":digest(day/"tokenizer.json"),"policy":digest(split/"policy.json"),
            "pins":digest(root/"pins.json")}
    index,names=seed(store,held,inputs)
    print("prior",len(index.files),flush=True)
    seen=set()
    for folder in ('night-2026-12-18','scale-sources-1220'):
        bank=store/folder/'bank'
        cfg=json.loads((bank/'bank.json').read_bytes())
        require(digest(bank/'spans.jsonl')==cfg['spans'] and digest(bank/'rust.bin')==cfg['bank'],
                "stale prior bank")
        inputs[folder]=digest(bank/'bank.json')
        seen.update(row['span_key'] for row in metadata(bank/'spans.jsonl'))
    codec=Tokenizer.load(day/"tokenizer.json")
    if parent is not None:
        cfg=json.loads((parent/"bank.json").read_bytes())
        require(digest(parent/"spans.jsonl")==cfg["spans"] and digest(parent/"rust.bin")==cfg["bank"]
                and cfg["permitted_use"]=="local-training"
                and all(cfg["inputs"][k]==inputs[k] for k in ("policy","tokenizer")),
                "invalid registry parent")
        inputs["registry_parent"]=digest(parent/"bank.json")
        data=matrix(parent/"rust.bin")
        for row, record in zip(metadata(parent/"spans.jsonl"), data, strict=True):
            if row.get("verification")=="registry_lockfile":
                index.check(codec.decode(unpack(record)[0]),seed=True)
            seen.add(row["span_key"])
    for scan in [store/"night-collection-v1/scan",store/"scale-sources-1220/scan",*prior_scans]:
        folder=scan.parent.name
        inputs[folder+'_scan']=digest(scan/'report.json')
        for repo,rec in json.loads((scan/'report.json').read_bytes()).items():
            docs=scan/(repo.split('/')[1]+'.jsonl')
            require(digest(docs)==rec['candidates_sha256'],"stale scan")
            for row in metadata(docs):
                index.check(row['text'].encode(),seed=True)
    print("seeded",len(index.files),len(seen),flush=True)
    dev=store/"rust-data/eval/dev.jsonl"
    inputs['dev']=digest(dev)
    dev_hashes={d["sha256"] for d in metadata(dev)}
    answers={normalized(d["answer"].encode()) for d in metadata(dev)}
    require(answers and b"" not in answers, "bad development panel")
    val=set()
    for r in metadata(split/"validation.jsonl"):
        val.update(windows([t for t in r["tokens"] if t!=SPECIAL["pad"]]))
    model=encoder(codec)
    pins=json.loads((root/"pins.json").read_bytes())
    skipped, files, totals = Counter(), Counter(), Counter()
    require(not (root/"bank").exists(),"choose a new output")
    with TemporaryDirectory(dir=root) as tmp:
        tmp=Path(tmp)
        notices=tmp/'notices'
        def candidate():
            for key,pin in sorted(pins.items()):
                for doc,raw in read_crate(root,key,pin,held,names,skipped,notices):
                    bad=exclude(doc,raw,held,names,dev_hashes,answers) or index.check(raw)
                    if bad:
                        skipped[bad]+=1
                    else:
                        yield (doc,raw),raw
        with (tmp/"rust.bin").open('xb') as binary,(tmp/"spans.jsonl").open('x') as rows:
            for (doc,raw),ids in encoded(model,candidate(),batch_size=20):
                if not val.isdisjoint(windows(ids)):
                    skipped["validation_overlap"]+=1
                    continue
                require(codec.decode(ids)==raw,"failed roundtrip")
                doc.update(input_tokens=0,target_tokens=len(ids))
                added=0
                for offset,span,end in chunks(ids):
                    key=sha(normalized(codec.decode(span)))
                    if key in seen:
                        skipped["duplicate_span"]+=1
                        continue
                    seen.add(key)
                    row=dict(doc,offset=offset,length=len(span),span_key=key)
                    record=array("H",[len(span),int(end)]+span+[0]*(CHUNK-len(span))).tobytes()
                    require(audit_span(record,row,codec) in raw, "failed source check")
                    binary.write(record)
                    print(json.dumps(row,separators=(',',':')),file=rows)
                    added+=1
                    totals[doc["crate"]]+=len(span)
                if added:
                    files[doc["crate"]]+=1
        require(totals,"no novel tokens")
        report=dict(exclusions=skipped,files=files,tokens=totals,
                    notices={str(p.relative_to(tmp)):digest(p) for p in sorted(notices.rglob('*')) if p.is_file()})
        (tmp/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        cfg=dict(inputs=inputs,tokens_in_nonmatching_files={"deps":sum(totals.values())},
                 rows={"deps":(tmp/'rust.bin').stat().st_size//(2*(CHUNK+2))},
                 tokens={"deps":sum(totals.values())},files=sum(files.values()),crates=len(files),
                 permitted_use="local-training",bank=digest(tmp/"rust.bin"),spans=digest(tmp/"spans.jsonl"),
                 report=digest(tmp/"report.json"))
        (tmp/'bank.json').write_text(json.dumps(cfg,indent=2)+'\n')
        tmp.rename(root/'bank')
        print("reviewed",cfg["tokens"],cfg["files"],cfg["crates"],totals.most_common(8))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("store",type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("--parent", type=Path)
    cli.add_argument("--prior-scans", type=Path, nargs="+", default=[])
    build(**vars(cli.parse_args()))
