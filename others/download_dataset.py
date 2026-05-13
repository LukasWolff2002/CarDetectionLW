from roboflow import Roboflow
rf = Roboflow(api_key="X2smS8KwesCVy9ghnjtQ")  # cuenta gratuita en roboflow.com
project = rf.workspace("yolocardetection").project("car-detection-using-yolo")
dataset = project.version(1).download("yolov8")  # formato YOLO txt

#Para el dataset de Kaggle:

#kaggle datasets download -d nadinpethiyagoda/vehicle-dataset-for-yolo