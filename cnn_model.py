from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

import numpy as np
from sklearn.metrics import classification_report

train_dir = "dataset/train"
test_dir = "dataset/test"

train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

# ✅ IMPORTANT: shuffle=False
test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

model = Sequential([

Conv2D(32,(3,3),activation='relu',input_shape=(224,224,3)),
MaxPooling2D(2,2),

Conv2D(64,(3,3),activation='relu'),
MaxPooling2D(2,2),

Conv2D(128,(3,3),activation='relu'),
MaxPooling2D(2,2),

Flatten(),

Dense(128,activation='relu'),

Dense(4,activation='softmax')
])

model.compile(
optimizer='adam',
loss='categorical_crossentropy',
metrics=['accuracy']
)

model.summary()

# Train model
history = model.fit(
train_data,
epochs=10,
validation_data=test_data
)

print("Training Accuracy:", history.history['accuracy'][-1])
print("Validation Accuracy:", history.history['val_accuracy'][-1])

# Save model
model.save("orange_model.h5")
print("Model saved successfully!")

# -------------------------------
# Evaluation Metrics
# -------------------------------

# reset generator before prediction
test_data.reset()

true_labels = test_data.classes

predictions = model.predict(test_data)

predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification Report:\n")

print(classification_report(true_labels, predicted_labels))