# E3 runs separately (started first). This runs E6 next to it, waits for both, then decides the next run by the
# fixed rules in decide.py (written before any E3/E6 result was seen).
cd /home/elsas/craft_mbu
PY=/home/elsas/mbudet/env/bin/python
MIN_FREE_GB=1.9 bash jobs/train_e6.sh > logs/train_e6.log 2>&1
until grep -q "ALL DONE" logs/train_e3.log; do pgrep -f "bash jobs/train_e3" >/dev/null || break; sleep 300; done
D6=$($PY jobs/decide.py e6); D3=$($PY jobs/decide.py e3)
echo "$(date) E6 decision: $D6   E3 joins final: $D3"
X3=""; [ "$D3" = yes ] && X3="--align deform"
case $D6 in
  promising)          MIN_FREE_GB=1.9 NAME=craft_e6_final EXTRA="--offset-labels tile $X3" bash jobs/train_e6.sh > logs/train_e6_final.log 2>&1 ;;
  tc_up_overall_down) MIN_FREE_GB=1.9 NAME=craft_e6b_mild EXTRA="--jitter-p-global 0.2 --jitter-p-box 0.3" bash jobs/train_e6.sh > logs/train_e6b.log 2>&1 ;;
  no_tc_gain)         MIN_FREE_GB=1.9 NAME=craft_e6b_box EXTRA="--jitter-p-global 0.2 --jitter-p-box 0.6" bash jobs/train_e6.sh > logs/train_e6b.log 2>&1 ;;
esac
echo "$(date) CHAIN DONE"
