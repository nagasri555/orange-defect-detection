import os

train_path = "dataset/train"
test_path = "dataset/test"

print("TRAIN DATASET:\n")

for cls in os.listdir(train_path):
    count = len(os.listdir(os.path.join(train_path, cls)))
    print(cls, ":", count)

print("\nTEST DATASET:\n")

for cls in os.listdir(test_path):
    count = len(os.listdir(os.path.join(test_path, cls)))
    print(cls, ":", count)