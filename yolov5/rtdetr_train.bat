@echo off
rem RT-DETR runs on Windows, one after another: Stage 1 RGB, IR only + IR jitter, CRAFT.
rem Usage (from the yolov5 folder, inside the conda env):  rtdetr_train.bat        (batch 16)
rem                                                        rtdetr_train.bat 8      (batch 8, if CUDA out of memory)
rem A run whose test result (..\runs\eval\<name>_attributes.json) already exists is skipped, so after a crash
rem just start this file again: finished runs are not repeated.
set BS=%1
if "%BS%"=="" set BS=16
set COMMON=--ir-weights rtdetr-l.pt --attrs ../../craft_data/attrs/test.json --seed 1 --batch-size %BS% --exist-ok
set E=..\runs\eval
if exist %E%\rtdetr_rgb_sa_s1_attributes.json (echo === Stage 1 already done, skipping) else python train_rtdetr_craft.py --fusion none --stage1-rgb %COMMON% --name rtdetr_rgb_sa_s1
if not exist ..\runs\rtdetr_rgb_sa_s1\weights\best.pt (echo === Stage 1 did not finish, stopping & exit /b 1)
if exist %E%\rtdetr_ir_jitter_s1_attributes.json (echo === IR only + jitter already done, skipping) else python train_rtdetr_craft.py --fusion none --ir-jitter %COMMON% --name rtdetr_ir_jitter_s1
if exist %E%\rtdetr_craft_fp32_s1_attributes.json (echo === CRAFT already done, skipping) else python train_rtdetr_craft.py --rgb-weights ../runs/rtdetr_rgb_sa_s1/weights/best.pt --ir-jitter %COMMON% --name rtdetr_craft_fp32_s1
echo ALL RT-DETR RUNS DONE
