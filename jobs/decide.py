"""Print one word for auto_chain.sh, from the test attribute json files. Rules fixed BEFORE seeing the E3/E6 results."""
import json, sys
E = "/home/elsas/craft_mbu/runs/eval/"
def r(n):
    x = json.load(open(E + n + "_attributes.json"))["results"]
    return dict(ap50=x["Overall"]["AP50"] * 100, ap=x["Overall"]["AP50_95"] * 100, tc=x["TC-HARD"]["AP50"] * 100,
                small=x["Small"]["AP50"] * 100)
e1 = r("craft_e1_pixelgate")
what = sys.argv[1]
if what == "e6":       # promising = TC-HARD +1 over E1 and overall AP50 not below MBUDet (89.7)
    e6 = r("craft_e6_jitter")
    if e6["tc"] >= e1["tc"] + 1.0 and e6["ap50"] >= 89.7:
        print("promising")
    elif e6["tc"] >= e1["tc"] + 1.0:
        print("tc_up_overall_down")   # jitter helps TC but hurts the rest -> milder global jitter
    else:
        print("no_tc_gain")           # TC not helped -> stronger crossover on the drone box, less global
elif what == "e3":     # E3 joins the final model if it is at least as good as E1 overall
    e3 = r("craft_e3_deform")
    print("yes" if e3["ap"] >= e1["ap"] and e3["ap50"] >= e1["ap50"] - 0.2 else "no")
