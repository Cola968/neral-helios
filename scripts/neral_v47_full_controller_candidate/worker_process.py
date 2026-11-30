"""One disposable GPU training segment with a local authenticated IPC channel."""
from __future__ import annotations

import argparse
import os
import json
import socket
import sys
import traceback
from pathlib import Path


class ProgressChannel:
    def __init__(self,channel):
        self.channel=channel
        self.completed_step=0

    def send(self,value):
        self.channel.write(json.dumps(value,separators=(",",":"),allow_nan=False).encode("utf-8")+b"\n")
        self.channel.flush()

    def receive(self):
        raw=self.channel.readline()
        if not raw:
            raise RuntimeError("CPU controller closed the worker IPC channel")
        return json.loads(raw.decode("utf-8"))

    def __call__(self,step,loss,peak):
        self.send({"type":"step","step":step,"loss":loss,"peak_mib":peak})
        response=self.receive()
        if response.get("type")=="abort":
            raise RuntimeError("CPU controller aborted the segment")
        if response.get("type")!="ack":
            raise RuntimeError("CPU controller returned an invalid optimizer-step response")
        self.completed_step=int(step)
        return bool(response.get("pause"))

    def on_metrics(self,step,logs):
        self.send({"type":"metrics","step":int(step),"logs":logs})

    def on_evaluation(self,receipt,confirmed_regression):
        self.send({"type":"dev_eval","receipt":receipt,
                   "confirmed_regression":bool(confirmed_regression)})
        response=self.receive()
        if response.get("type")!="ack":
            raise RuntimeError("CPU controller did not acknowledge integrated Dev evaluation")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--request",type=Path,required=True)
    parser.add_argument("--host",required=True)
    parser.add_argument("--port",type=int,required=True)
    parser.add_argument("--token",required=True)
    args=parser.parse_args()
    if args.host!="127.0.0.1" or not args.request.is_file() or args.request.is_symlink():
        raise PermissionError("Invalid private local worker request")
    request=json.loads(args.request.read_bytes())
    with socket.create_connection((args.host,args.port),timeout=30) as conn:
        conn.settimeout(3600)
        with conn.makefile("rwb") as channel:
            progress=ProgressChannel(channel)
            progress.send({"type":"hello","token":args.token})
            if progress.receive().get("type")!="start":
                raise RuntimeError("CPU controller did not authorize worker start")
            try:
                if os.environ.get("NERAL_V47_PLATFORM") == "wsl":
                    from scripts.neral_v47_full_controller_candidate.wsl_platform import configure_backend
                    configure_backend()
                from scripts.neral_v47_full_controller_candidate.local_backend import LocalBackend
                backend=LocalBackend(Path(request["backend_output"]),Path(request["suites"]),
                    request["expected"],request["pause_identity"],request.get("baselines",{}),None)
                checkpoint=backend._train_in_process(int(request["start"]),int(request["target"]),
                    Path(request["previous"]) if request["previous"] else None,
                    Path(request["output"]),progress,on_metrics=progress.on_metrics,
                    integrated_evaluation=bool(request.get("integrated_evaluation")),
                    baselines=request.get("baselines",{}),on_evaluation=progress.on_evaluation,
                    pending_evaluation_state=(Path(request["pending_evaluation_state"])
                        if request.get("pending_evaluation_state") else None))
                progress.send({"type":"done","checkpoint":str(checkpoint),
                    "optimizer_steps_completed":(progress.completed_step if os.environ.get("NERAL_V47_PLATFORM") == "wsl" else backend.optimizer_steps_completed)})
            except BaseException as exc:
                progress.send({"type":"error","error_type":type(exc).__name__,"error":str(exc)})
                traceback.print_exc(file=sys.stderr)
                raise


if __name__=="__main__":
    main()
