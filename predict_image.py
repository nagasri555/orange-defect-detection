import numpy as np
import cv2
from tensorflow.keras.models import load_model

model = load_model("orange_model.h5")

classes = ["blackspot","canker","fresh","grenning"]

img = cv2.imread("dataset/test/blackspot/" + __import__("os").listdir("dataset/test/blackspot")[0])

img = cv2.resize(img,(224,224))

img = img/255.0

img = np.reshape(img,[1,224,224,3])

prediction = model.predict(img)

predicted_class = classes[np.argmax(prediction)]

print("Predicted Class:",predicted_class)