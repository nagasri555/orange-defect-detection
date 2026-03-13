import cv2
import matplotlib.pyplot as plt

image_path = "dataset/train/blackspot/"

import os
img_name = os.listdir(image_path)[0]

img = cv2.imread(image_path + img_name)

plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Blackspot Example")
plt.axis("off")

plt.show()