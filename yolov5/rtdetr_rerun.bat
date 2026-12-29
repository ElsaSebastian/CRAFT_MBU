@echo off
rem Repeat the RT-DETR runs that collapsed. Finished runs are skipped.
rem .\rtdetr_rerun.bat        IR only (no jitter) seed 1
rem .\rtdetr_rerun.bat all    the same, then Stage 1 RGB and CRAFT seeds 1-3 with the new RGB backbone
set E=..\runs\eval
set COMMON=--ir-weights rtdetr-l.pt --attrs ../../craft_data/attrs/test.json --batch-size 16 --exist-ok
if exist %E%\rtdetr_ir_rerun_s1_attributes.json (echo === IR only seed 1 already done, skipping) else python train_rtdetr_craft.py --fusion none %COMMON% --seed 1 --name rtdetr_ir_rerun_s1
if not "%1"=="all" goto end
if exist %E%\rtdetr_rgb_sa_rerun_s1_attributes.json (echo === Stage 1 already done, skipping) else python train_rtdetr_craft.py --fusion none --stage1-rgb %COMMON% --seed 1 --name rtdetr_rgb_sa_rerun_s1
if not exist %E%\rtdetr_rgb_sa_rerun_s1_attributes.json (echo *** Stage 1 did not finish, stopping & exit /b 1)
for %%S in (1 2 3) do (
  if exist %E%\rtdetr_craft_rerun_s%%S_attributes.json (echo === CRAFT seed %%S already done, skipping) else python train_rtdetr_craft.py --rgb-weights ../runs/rtdetr_rgb_sa_rerun_s1/weights/best.pt --ir-jitter %COMMON% --seed %%S --name rtdetr_craft_rerun_s%%S
)
:end
python rtdetr_summary.py
