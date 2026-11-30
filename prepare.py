"""Assemble the selected evaluated source and its training evidence."""
from pathlib import Path
from zipfile import ZipFile
import shutil
import json

d=Path(__file__).resolve().parent
root=d.parent
stage=d/"source"
stage.mkdir()
with ZipFile(root/"diagnosis-fit/grounded-190-source.zip") as z:
    for name in z.namelist():
        if name.startswith("submission/") or name.startswith("requirements") or name=="lora/train_full.py":
            target=stage/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(name))
for folder in ("experiments","training","outputs"):
    (stage/folder).mkdir(exist_ok=True)
for filename in ("solutions.json","verified-teaching.jsonl","teacher-train.log"):
    shutil.copyfile(root/"review-fit"/filename,stage/"training"/filename)
shutil.copyfile(root/"MP3_SQL_student_package/outputs/qwen-train-v2.log",stage/"training/base-train.log")
shutil.copyfile(root/"lora-tuning/base-provenance.json",stage/"training/base-provenance.json")
shutil.copyfile(root/"MP3_SQL_student_package/NOTICE",stage/"NOTICE")
shutil.copyfile(root/"review-fit/teacher-lora-ep2.zip",d/"MP3-adapter-190.zip")
with ZipFile(d/"MP3-adapter-190.zip") as z:
    assert set(z.namelist())=={"adapter_config.json","adapter_model.safetensors"}
    assert z.testzip() is None
    z.extractall(d/"adapter-check")
for source,target in [("joins-score.json","validation-score.json"),("repair-score.json","ablation-no-review-score.json")]:
    shutil.copyfile(root/"diagnosis-fit"/source,stage/"outputs"/target)
for name,config in {"grounded":{"review_joins":True},"no-review":{},"no-model-repair":{"review_joins":True,"repair_model":False}}.items():
    (stage/"experiments"/(name+".json")).write_text(json.dumps(config),encoding="utf8")
print(stage)
