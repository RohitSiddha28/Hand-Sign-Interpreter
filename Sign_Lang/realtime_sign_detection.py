import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

model = load_model("best_model_reduced.h5")

# same folder structure you used for training
base_path = "Reduced_Dataset"
# class_names = sorted(os.listdir(base_path))
class_names = ['0','1','2','3','4','5','6','7','8','9',
               'A','B','C','D','E','F','G','H','I','J',
               'K','L','M','N','O','P','Q','R','S','T',
               'U','V','W','X','Y','Z','_']
print("Classes:", class_names)

print("Loaded classes:", class_names)

cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # choose region of interest
    roi = frame[100:400, 100:400]
    cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)

    # preprocess
    img = cv2.resize(roi, (64,64))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    img = np.expand_dims(img, axis=0)

    # predict
    preds = model.predict(img)
    label = class_names[np.argmax(preds)]
    conf = np.max(preds)

    # show label on screen
    text = f"{label} ({conf*100:.1f}%)"
    cv2.putText(frame, text, (100,90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Real-Time Sign Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
