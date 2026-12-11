"""2-fold cross-validation of RGB-rescue settings over MBU TEST sequences (val is saturated: E6 AP50 99.4 there).
Settings are chosen on one half of the sequences and reported on the other half; the two held-out halves are then
pooled, so no test image is scored with settings tuned on itself."""
import itertools, json, random, sys
import torch
import rgb_rescue as R
from eval_mbudet_attributes import ATTRS, SIZES, score
c = R.cache(str(R.ROOT.parent / "runs/craftu_e6/weights/best.pt"), "test",
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), "/tmp/claude-1000/rescue_craftu_e6_test.pkl")
seqs = sorted({d["seq"] for d in c}); random.Random(0).shuffle(seqs)
folds = [set(seqs[::2]), set(seqs[1::2])]
grid = list(itertools.product((0.3, 0.6, 1.0), (0.0, 0.5, 1.0), (1.0, 2.0)))
sa = json.load(open("/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json"))
held, chosen = [], []
for f in (0, 1):
    tune = [d for d in c if d["seq"] in folds[f]]
    best = max(grid, key=lambda p: (lambda o: o["AP50"] + o["AP50_95"])(score(R.images(tune, *p))))
    chosen.append(best); print("fold", f, "chosen", best, flush=True)
    held += R.images([d for d in c if d["seq"] in folds[1 - f]], *best)
base = R.images(c, 0, 0, 0)
def rep(im):
    r = {"Overall": score(im), "Small": score(im, SIZES["Small"])}
    for k in ATTRS: r[k] = score([x for x in im if k in sa.get(x["seq"], [])])
    return r
rb, rr = rep(base), rep(held)
for k in ["Overall", "Small", "TC-HARD", "TC-MID", "TC-EASY", "TC", "LI"]:
    print(f"{k:8s} E6 AP50 {rb[k]['AP50']*100:.1f} AP75 {rb[k]['AP75']*100:.1f} R {rb[k]['R']*100:.1f} | "
          f"+rescue AP50 {rr[k]['AP50']*100:.1f} AP75 {rr[k]['AP75']*100:.1f} R {rr[k]['R']*100:.1f}")
json.dump(dict(chosen=chosen, e6=rb, rescue=rr), open(R.ROOT.parent / "runs/eval/craftu_e6_rescue_cv.json", "w"), indent=1)
print("CV DONE")
