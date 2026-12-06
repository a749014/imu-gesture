@echo off
python predict.py --model results\best_resnet1d_imu.pth --data "data\features(3).zip" --row 0
pause
