@echo off
rem RT-DETR: remaining runs. Finished runs are skipped, so this can be started again after a stop.
rem Order: seeds 2 and 3 of IR only + jitter and CRAFT, then IR only without jitter (seeds 1-3).
rem Usage: .\rtdetr_seeds.bat        (batch 16)     or   .\rtdetr_seeds.bat 8
set BS=%1
if "%BS%"=="" set BS=16
set E=..\runs\eval
set RGB=../runs/rtdetr_rgb_sa_s1/weights/best.pt
set COMMON=--ir-weights rtdetr-l.pt --attrs ../../craft_data/attrs/test.json --batch-size %BS% --exist-ok
if not exist ..\runs\rtdetr_rgb_sa_s1\weights\best.pt (echo Stage 1 best.pt is missing, stopping & exit /b 1)
for %%S in (2 3) do (
  if exist %E%\rtdetr_ir_jitter_s%%S_attributes.json (echo === IR only + jitter seed %%S already done, skipping) else python train_rtdetr_craft.py --fusion none --ir-jitter %COMMON% --seed %%S --name rtdetr_ir_jitter_s%%S
  if exist %E%\rtdetr_craft_fp32_s%%S_attributes.json (echo === CRAFT seed %%S already done, skipping) else python train_rtdetr_craft.py --rgb-weights %RGB% --ir-jitter %COMMON% --seed %%S --name rtdetr_craft_fp32_s%%S
)
for %%S in (1 2 3) do (
  if exist %E%\rtdetr_ir_s%%S_attributes.json (echo === IR only seed %%S already done, skipping) else python train_rtdetr_craft.py --fusion none %COMMON% --seed %%S --name rtdetr_ir_s%%S
)
for %%N in (rtdetr_ir_jitter_s2 rtdetr_ir_jitter_s3 rtdetr_craft_fp32_s2 rtdetr_craft_fp32_s3 rtdetr_ir_s1 rtdetr_ir_s2 rtdetr_ir_s3) do if not exist %E%\%%N_attributes.json echo *** NOT FINISHED: %%N
echo RT-DETR SEED SCRIPT ENDED
