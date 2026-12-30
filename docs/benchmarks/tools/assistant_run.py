"""Run one local model on the fixed German suite. No network downloads or model cascades."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time

from assistant_cases import CASES, fingerprint
from assistant_eval import metrics

GGUF = "Qwen3.8-27B-Q4_K_M.gguf"
SHA = "53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb"
HOST = "127.0.0.1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def finish(child, started, server=False):
    if server:
        child.terminate()
    _, status, usage = os.wait4(child.pid,0)
    child.returncode = os.waitstatus_to_exitcode(status)
    if child.returncode and not (server and child.returncode==-15):
        raise subprocess.CalledProcessError(child.returncode,child.args)
    return dict(elapsed_s=round(time.monotonic()-started,6),
                cpu_s=round(usage.ru_utime+usage.ru_stime,6),peak_rss_kib=usage.ru_maxrss)


def decode(case,line):
    stop,prefix,completion,raw,ids=line.split("\t")
    ids = list(map(int,ids.split(","))) if ids else []
    if len(ids)!=int(completion) or int(prefix)<0 or (int(prefix)==0)!=(stop=="unsupported"):
        raise ValueError(f"unmatched token count for {case.key}")
    b = bytes.fromhex(raw)
    text = b.decode("utf-8",errors="replace" if stop=="invalid" else "strict")
    result = dict(key=case.key,prompt=case.prompt,text=text,stop=stop,
                  prompt_tokens=int(prefix),tokens=len(ids),ids=ids)
    if stop=="invalid":
        result["raw_hex"]=raw
    return result


def direct(args,cases=CASES,*,turns=1):
    if type(turns) is not int or turns<1 or (turns>1 and len(cases)%turns):
        raise ValueError("use complete conversations")
    mode = "raw" if args.plain else "batch"
    settings = [] if args.device is None else ["--device",str(args.device)]
    options=["--carry"] if turns>1 else []
    if getattr(args,"probe_write_scale",None) is not None:
        options.extend(["--probe-write-scale",str(args.probe_write_scale)])
    if getattr(args,"probe_input",None) is not None:
        kind,ports=args.probe_input
        options.extend(["--probe-input",kind,",".join(map(str,ports))])
    if getattr(args,"input_wait",0):
        options.extend(["--input-wait",str(args.input_wait)])
    if getattr(args,"prompt_wait",0):
        options.extend(["--prompt-wait",str(args.prompt_wait)])
    if getattr(args,"response_wait",0):
        options.extend(["--response-wait",str(args.response_wait)])
    if getattr(args,"output_wait",0):
        options.extend(["--output-wait",str(args.output_wait)])
    command = [args.binary,*settings,mode,args.checkpoint,*options]
    result = dict(model=args.label,engine_sha256=digest(args.binary),
                  sha256=digest(args.checkpoint),bytes=args.checkpoint.stat().st_size,
                  options=[*settings,mode,*options])
    with tempfile.TemporaryFile("w+t") as src,tempfile.TemporaryFile("w+t") as dst:
        if turns>1:
            result["turns"]=turns
        for i,c in enumerate(cases):
            if turns>1 and i and i%turns==0:
                print(file=src)
            print(c.limit,c.prompt.encode("utf-8").hex(),sep="\t",file=src)
        src.seek(0)
        started = time.monotonic()
        with subprocess.Popen(command,stdin=src,stdout=dst) as child:
            result.update(finish(child,started))
        dst.seek(0)
        result["records"]=[decode(c,line.rstrip("\n")) for c,line in zip(cases,dst,strict=True)]
    return result


def request(port,key,payload=None):
    conn = HTTPConnection(HOST,port,timeout=900)
    try:
        headers={"Authorization":"Bearer "+key, "Content-Type":"application/json"}
        if payload is None:
            conn.request("GET","/health",headers=headers)
        else:
            conn.request("POST","/v1/chat/completions",json.dumps(payload).encode(),headers)
        response=conn.getresponse()
        data=json.loads(response.read())
        if payload is None:
            return response.status==200 and data.get("status")=="ok"
        if response.status!=200:
            raise RuntimeError(f"local reference failed, HTTP {response.status}: {data.get('error')}")
        return data
    finally:
        conn.close()


def reference(args,cases=CASES):
    model = args.root/GGUF
    if digest(model)!=SHA:
        raise ValueError("unexpected GGUF hash")
    server = args.root/"llama.cpp/build-cpu/bin/llama-server"
    key = secrets.token_hex(24)
    options = ["--host",HOST,"--port",str(args.port),"--alias","local-reference",
               "-ngl","0","-t","10","-tb","10","-c",str(getattr(args,"context",8192)),"-np","2",
               "--no-webui","--no-slots","--jinja","--reasoning","off",
               "--chat-template-kwargs",'{"enable_thinking":false}',"--cache-ram","0"]
    result = dict(model=GGUF,sha256=SHA,bytes=model.stat().st_size,options=options,
                  engine_sha256=digest(server))
    def generate(c):
        payload = dict(model="local-reference",messages=[dict(role="user",content=c.prompt)],
                       temperature=0.0,seed=16451,max_tokens=c.limit,stream=False,cache_prompt=False,
                       chat_template_kwargs={"enable_thinking":False})
        started=time.monotonic()
        data=request(args.port,key,payload)
        choice, usage = data["choices"][0], data["usage"]
        message = choice["message"]
        if message.get("reasoning_content") or message.get("tool_calls"):
            raise ValueError("unexpected reasoning or tool call")
        answer = message["content"]
        if not isinstance(answer,str) or "<think>" in answer:
            raise ValueError("unexpected answer format")
        return dict(key=c.key,prompt=c.prompt,text=answer,stop=choice["finish_reason"],
                    prompt_tokens=usage["prompt_tokens"],tokens=usage["completion_tokens"],
                    elapsed_s=round(time.monotonic()-started,6))
    with tempfile.TemporaryDirectory() as temp:
        secret = Path(temp)/"local.key"
        secret.write_text(key+"\n")
        cmd=[server,"-m",model,"--api-key-file",secret,*options]
        started=time.monotonic()
        with subprocess.Popen(cmd,stdout=subprocess.DEVNULL) as child:
            try:
                while True:
                    if child.poll() is not None or time.monotonic()-started>300:
                        raise RuntimeError("local reference did not start")
                    try:
                        if request(args.port,key):
                            break
                    except ConnectionError:
                        pass
                    time.sleep(.5)
                result["ready_s"]=round(time.monotonic()-started,6)
                records=[]
                with ThreadPoolExecutor(2) as pool:
                    for record in pool.map(generate,cases):
                        records.append(record)
                        print(len(records),record["key"],record["tokens"],record["stop"],flush=True)
                result["records"]=records
            finally:
                if child.returncode is None:
                    result.update(finish(child,started,True))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    sub=parser.add_subparsers(dest="engine",required=True)
    native=sub.add_parser("direct")
    native.add_argument("label")
    native.add_argument("checkpoint",type=Path)
    native.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    native.add_argument("--plain",action="store_true")
    native.add_argument("--device",type=int)
    native.add_argument("--response-wait",type=int,default=0)
    native.add_argument("--output-wait",type=int,default=0)
    reference_cli=sub.add_parser("reference")
    reference_cli.add_argument("root",type=Path)
    reference_cli.add_argument("--port",type=int,default=18973)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    data=reference(args) if args.engine=="reference" else direct(args)
    data["suite"]=fingerprint()
    print(metrics(data["records"]))
    with args.out.open("x",encoding="utf-8") as f:
        print(json.dumps(data,ensure_ascii=False,indent=2),file=f)


if __name__=="__main__":
    main()
