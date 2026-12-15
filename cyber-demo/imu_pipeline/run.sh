conda activate guanganzhiyi
python merge_csv.py "scaled_data_1(old).csv" data_1.csv --out merged_imu.csv
python diagnose_flip.py  
python clean_imu.py
python sliding_window_features.py
zip -o features.zip features/*
