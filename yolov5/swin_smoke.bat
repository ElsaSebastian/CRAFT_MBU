@echo off
rem Short test of train_craft_swin.py (Swin-T backbone + YOLOv5su head): 1 epoch each of Stage 1, IR + jitter, CRAFT.
rem Shows errors, GPU memory and time per epoch. The scores are not results. Run in the conda env, from the yolov5 folder.
python -c "import sys,torch; f=torch.cuda.mem_get_info()[0]/2**30; print('free GPU memory %%.1f GB' %% f); sys.exit(f<9)"
if errorlevel 1 (echo *** The GPU is busy, for example with the RT-DETR rerun. Nothing was started. & exit /b 1)
if not exist yolov5su.pt python -c "from ultralytics import YOLO; YOLO('yolov5su.pt')"
set COMMON=--ir-weights yolov5su.pt --batch-size 16 --epochs 1 --exist-ok
python train_craft_swin.py --stage1-rgb %COMMON% --name smoke_swin_stage1
if errorlevel 1 (echo *** Stage 1 test FAILED & exit /b 1)
python train_craft_swin.py --fusion none --ir-jitter %COMMON% --name smoke_swin_ir_jitter
if errorlevel 1 (echo *** IR + jitter test FAILED & exit /b 1)
python train_craft_swin.py --ir-jitter --rgb-weights ../runs/smoke_swin_stage1/weights/best.pt %COMMON% --name smoke_swin_craft
if errorlevel 1 (echo *** CRAFT test FAILED & exit /b 1)
echo === SWIN TEST OK
