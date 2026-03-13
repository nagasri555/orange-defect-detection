import cv2

image = cv2.imread("dataset/train/blackspot/" + __import__("os").listdir("dataset/train/blackspot")[0])

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray,(5,5),0)

_, thresh = cv2.threshold(blur,120,255,cv2.THRESH_BINARY_INV)

cv2.imshow("Original Image", image)
cv2.imshow("Detected Defect", thresh)

cv2.waitKey(0)
cv2.destroyAllWindows()