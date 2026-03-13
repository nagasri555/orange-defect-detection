import os
import matplotlib.pyplot as plt

train_path = "dataset/train"

classes = []
counts = []

for cls in os.listdir(train_path):
    classes.append(cls)
    counts.append(len(os.listdir(os.path.join(train_path, cls))))

plt.bar(classes, counts)

plt.title("Dataset Class Distribution")
plt.xlabel("Orange Defect Type")
plt.ylabel("Number of Images")

plt.show()
