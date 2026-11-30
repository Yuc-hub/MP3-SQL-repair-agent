"""Measure the exact exported CPU prediction and official scoring subprocesses."""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

d=Path(sys.argv[1])
out=d/"source/outputs"
started=time.monotonic()
before=resource.getrusage(resource.RUSAGE_CHILDREN)
subprocess.run([sys.executable,"-m","mp3_sql.predict","--split","test","--workers","1",
                "--method",str(d/"source/submission/grounded_agent.py"),
                "--checkpoint",str(d/"source/experiments/grounded.json"),
                "--output",str(out/"test.json")],check=True)
subprocess.run([sys.executable,"-m","mp3_sql.score","--split","test","--predictions",str(out/"test.json"),
                "--output",str(out/"test-score.json")],check=True)
after=resource.getrusage(resource.RUSAGE_CHILDREN)
metrics=dict(seconds=time.monotonic()-started,cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
             max_individual_process_rss_kib=after.ru_maxrss,device="cpu")
(out/"test-runtime.json").write_text(json.dumps(metrics,indent=2))
print(metrics,flush=True)
