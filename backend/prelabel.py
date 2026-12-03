from ultralytics import YOLO

model = YOLO("models/v2_n640_best.pt")
print("classes:", model.names)

model.predict(source="curated", conf=0.2, imgsz=640,
              save_txt=True, save=False,
              project="prelabel", name="run", exist_ok=True)