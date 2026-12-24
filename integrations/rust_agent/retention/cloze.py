"""Complement subject agreement with paired English word choices on CPU."""
import argparse
import json
from pathlib import Path
import subprocess

from ..checkpoints import model_digest
from ..contracts import SPECIAL, Tokenizer, digest, require
from .run import DEFAULT, config
import time


# Each row has two candidate words and a prompt where each is appropriate.
ITEMS = [
    ("hot","cold","Boiling water is very","On a freezing winter night the air is very"),
    ("heavy","light","An elephant is very","A bird's feather is very"),
    ("wet","dry","After falling into the lake, her clothes were completely",
     "In a desert without rainfall, the soil becomes very"),
    ("east","west","The sun rises in the","The sun sets in the"),
    ("white","black","Freshly fallen snow is usually","A lump of coal is usually"),
    ("up","down","Hot air rises and tends to move","Gravity pulls a falling stone"),
    ("more","less","When you add to a pile, you have","When you take away from a pile, you have"),
    ("open","closed","He turned the handle and pulled the door",
     "To keep out the cold, she kept the door firmly"),
    ("first","last","January is the","December is the"),
    ("top","bottom","Climbers reached the summit at the very","A stone sank to the"),
    ("old","young","At the age of ninety he was very","At the age of two she was still very"),
    ("sea","land","Fish and whales live in the","Cows and horses live on"),
    ("fast","slow","A racing car can be very","A snail is usually very"),
    ("short","long","A few seconds is a very","A thousand years is a very"),
    ("red","green","Traffic must stop when the light turns",
     "Traffic can go when the light turns"),
    ("full","empty","The glass was filled to the brim and was completely",
     "After the last drop was poured out, the bottle was completely"),
]


def probes(codec):
    queries = []
    for i,(a,b,x,y) in enumerate(ITEMS):
        ids = [codec.encode((" "+s).encode()) for s in (a,b)]
        require(all(len(item)==1 for item in ids), "expected single-token choices")
        for j,prompt in enumerate((x,y)):
            queries.append(dict(version=1,id=f"pair-{i}-{j}",
                                prompt_ids=[SPECIAL["bos"],*codec.encode(prompt.encode())],
                                candidate_ids=[v[0] for v in ids]))
    return queries


def evaluate(day, root, cp, key):
    requests = probes(Tokenizer.load(day/"tokenizer.json"))
    cmd = [day/"language_cpu","score-next",cp,day/"tokenizer.json"]
    data = b"".join(json.dumps(q).encode()+b"\n" for q in requests)
    answers = list(map(json.loads,subprocess.check_output(cmd,input=data,timeout=120).splitlines()))
    require([r["id"] for r in answers]==[r["id"] for r in requests], "choice mismatch")
    correct = [r["log_probs"][i%2]>r["log_probs"][1-i%2] for i,r in enumerate(answers)]
    result = dict(correct=sum(correct), n=len(correct),weights=model_digest(cp),
                  both=sum(a and b for a,b in zip(correct[::2],correct[1::2],strict=True)),
                  items=ITEMS, answers=answers)
    print(key,result["correct"],result["both"],flush=True)
    with (root/(key+".json")).open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--config",type=Path,default=DEFAULT)
    args=p.parse_args()
    recipe=config(args.config)
    out=args.root/"cloze"
    out.mkdir(exist_ok=True)
    checkpoints = [(args.day/recipe["base"],"base"),
                   (args.day/"warm-diverse"/"step-500","prior-500")]
    checkpoints += [(args.root/a["name"]/f"step-{s}",f'{a["name"]}-{s}')
                    for a in recipe["arms"] for s in recipe["milestones"]]
    deadline=time.monotonic()+1000
    for path,label in checkpoints:
        while not (path/"state.json").exists():
            require(time.monotonic()<deadline, "missing checkpoint")
            time.sleep(4)
        if not (out/(label+".json")).exists():
            evaluate(args.day,out,path,label)
