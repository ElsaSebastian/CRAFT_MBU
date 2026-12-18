@echo off
rem Short test of train_rtdetr_craft.py on Windows (run inside the conda env, from the yolov5 folder).
python -c "import ultralytics; print('ultralytics', ultralytics.__version__)"
python train_rtdetr_craft.py --fusion none --stage1-rgb --ir-weights rtdetr-l.pt --attrs ../../craft_data/attrs/test.json --epochs 1 --max-batches 5 --name smoke_rtdetr --exist-ok
