import cv2
import numpy as np
import winsound
from tensorflow.keras.models import load_model

# ================= LOAD MODELS =================
eye_model = load_model("eye_model.h5")
yawn_model = load_model("yawn_model.h5")

# ================= LOAD HAARCASCADES =================
face_cascade = cv2.CascadeClassifier(
    "haarcascades/haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    "haarcascades/haarcascade_eye.xml"
)

# ================= VIDEO CAPTURE =================
cap = cv2.VideoCapture(0)

score = 0  # drowsiness score

# ================= REAL-TIME LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        face_roi = gray[y:y+h, x:x+w]
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        # ---------------- EYE DETECTION ----------------
        eyes = eye_cascade.detectMultiScale(face_roi, 1.3, 5)

        eye_closed = True

        for (ex, ey, ew, eh) in eyes:
            eye_img = face_roi[ey:ey+eh, ex:ex+ew]
            eye_img = cv2.resize(eye_img, (24,24))
            eye_img = eye_img / 255.0
            eye_img = eye_img.reshape(1,24,24,1)

            prediction = eye_model.predict(eye_img, verbose=0)

            if prediction > 0.5:
                eye_closed = False

            cv2.rectangle(
                frame,
                (x+ex, y+ey),
                (x+ex+ew, y+ey+eh),
                (0,255,0),
                1
            )

        if eye_closed:
            score += 1
            cv2.putText(frame, "Eyes Closed", (50,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        else:
            score = max(score-1, 0)

        # ---------------- YAWN DETECTION (NO XML) ----------------
        # Crop lower half of face
        mouth_region = face_roi[int(h*0.6):h, :]

        if mouth_region.size != 0:
            mouth_img = cv2.resize(mouth_region, (64,64))
            mouth_img = mouth_img / 255.0
            mouth_img = mouth_img.reshape(1,64,64,1)

            yawn_pred = yawn_model.predict(mouth_img, verbose=0)

            if yawn_pred > 0.5:
                score += 2
                cv2.putText(frame, "Yawning", (50,90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        # ---------------- ALERT SYSTEM ----------------
        if score > 15:
            cv2.putText(frame, "DROWSY ALERT!", (50,130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
            winsound.Beep(1000, 500)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

# ================= CLEANUP =================
cap.release()
cv2.destroyAllWindows()
