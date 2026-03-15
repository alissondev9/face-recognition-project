import cv2
import numpy as np
from tensorflow.keras.models import load_model

from utils.face_detector import detect_faces
from utils.preprocess import preprocess_face

model = load_model("models/face_classifier.h5")

labels = ["pessoa1", "pessoa2"]

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    faces = detect_faces(frame)

    for (x,y,w,h) in faces:

        face = frame[y:y+h, x:x+w]

        face = preprocess_face(face)
        face = np.expand_dims(face, axis=0)

        pred = model.predict(face)

        label = labels[np.argmax(pred)]

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.putText(
            frame,
            label,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,255,0),
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()