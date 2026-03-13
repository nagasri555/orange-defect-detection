import cv2
import os

# choose one defective image
img_path = "dataset/train/blackspot/" + os.listdir("dataset/train/blackspot")[0]

image = cv2.imread(img_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray,120,255,cv2.THRESH_BINARY_INV)

fruit_area = image.shape[0] * image.shape[1]

defect_area = cv2.countNonZero(thresh)

spoilage = (defect_area / fruit_area) * 100

print("Spoilage Percentage:", round(spoilage,2), "%")
