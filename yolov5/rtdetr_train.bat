@echo off
rem RT-DETR runs on Windows, one after another: Stage 1 RGB, IR only + IR jitter, CRAFT.
rem Usage (from the yolov5 folder, inside the conda env):  rtdetr_train.bat        (batch 16)
rem                                                        rtdetr_train.bat 8      (batch 8, if CUDA out of memory)
set BS=%1
if "%BS%"=="" set BS=16
set COMMON=--ir-weights rtdetr-l.pt --attrs ../../craft_data/attrs/test.json --seed 1 --batch-size %BS%
python train_rtdetr_craft.py --fusion none --stage1-rgb %COMMON% --name rtdetr_rgb_sa_s1
python train_rtdetr_craft.py --fusion none --ir-jitter %COMMON% --name rtdetr_ir_jitter_s1
python train_rtdetr_craft.py --rgb-weights ../runs/rtdetr_rgb_sa_s1/weights/best.pt --ir-jitter %COMMON% --name rtdetr_craft_s1
echo ALL RT-DETR RUNS DONE
