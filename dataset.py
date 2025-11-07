
from roboflow import Roboflow
rf = Roboflow(api_key="YPn2PFW06xNY8hY7Kc56")
project = rf.workspace("mohamed-traore-2ekkp").project("face-detection-mik1i")
version = project.version(27)
dataset = version.download("yolov8")
                