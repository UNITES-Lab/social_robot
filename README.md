# Social Concept Transfer for Robots

1. Create a environment
```
conda create -n social_robot python==3.10
pip install -r requirements.txt
```

2. Preprocess video files
```
python preprocess.py xlsx_path sname video_path vtt_path
```

3. Encode concepts and generate recommendation
```
python coding.py file_prefix
```

4. (Optional) Train classifier
```
python train_classifier.py
```