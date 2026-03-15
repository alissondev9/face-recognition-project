import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from sklearn.preprocessing import LabelEncoder

DATASET_PATH = "dataset"

X = []
y = []

for person in os.listdir(DATASET_PATH):

    person_path = os.path.join(DATASET_PATH, person)

    for img_name in os.listdir(person_path):

        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        img = cv2.resize(img, (100,100))
        img = img / 255.0

        X.append(img)
        y.append(person)

X = np.array(X)
y = np.array(y)

encoder = LabelEncoder()
y = encoder.fit_transform(y)

y = to_categorical(y)

model = Sequential([

    Conv2D(32,(3,3),activation='relu',input_shape=(100,100,3)),
    MaxPooling2D(),

    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(),

    Flatten(),

    Dense(128,activation='relu'),
    Dense(y.shape[1],activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X,y,epochs=10,batch_size=16)

model.save("models/face_classifier.h5")

print("Modelo treinado e salvo!")