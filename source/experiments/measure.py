"""Measure prediction plus scoring with one prediction worker."""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

split,output,config=sys.argv[1:]
started=time.monotonic()
before=resource.getrusage(resource.RUSAGE_CHILDREN)
subprocess.run([sys.executable,"-m","mp3_sql.predict","--split",split,"--workers","1",
                "--method","submission/grounded_agent.py","--checkpoint",config,
                "--output",output+".json"],check=True)
subprocess.run([sys.executable,"-m","mp3_sql.score","--split",split,"--predictions",output+".json",
                "--output",output+"-score.json"],check=True)
after=resource.getrusage(resource.RUSAGE_CHILDREN)
runtime=dict(seconds=time.monotonic()-started,cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
             max_individual_process_rss_kib=after.ru_maxrss)
Path(output+"-runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
print(runtime)
