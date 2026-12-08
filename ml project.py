
!pip install -q mediapipe opencv-python numpy matplotlib

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import base64
import matplotlib.pyplot as plt
from google.colab import files
from IPython.display import HTML, display

EAR_THRESHOLD = 0.21
CLOSED_FRAMES = 15

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Download the pretrained face landmark model (one time)
!wget -q -O face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
print("Model downloaded")

def eye_aspect_ratio(pts):
    p1, p2, p3, p4, p5, p6 = pts
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    return vertical / (2.0 * horizontal)

print("Upload a 10-second video with your face visible (close your eyes for 1-2 seconds).")
uploaded = files.upload()
video_path = list(uploaded.keys())[0]
print("Uploaded:", video_path)

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter("output_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                      fps, (width, height))

counter, alerts, frame_no = 0, 0, 0
ear_values = []

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    frame_no += 1

    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if result.face_landmarks:
        lm = result.face_landmarks[0]
        get = lambda idx: np.array([[lm[i].x * width, lm[i].y * height] for i in idx])
        left, right = get(LEFT_EYE), get(RIGHT_EYE)

        avg_ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2
        ear_values.append(avg_ear)

        for p in np.vstack([left, right]):
            cv2.circle(frame, tuple(p.astype(int)), 2, (0, 255, 0), -1)

        counter = counter + 1 if avg_ear < EAR_THRESHOLD else 0

        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        if counter >= CLOSED_FRAMES:
            alerts += 1
            cv2.putText(frame, "DROWSINESS ALERT!", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
    else:
        ear_values.append(np.nan)
        cv2.putText(frame, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    out.write(frame)

cap.release()
out.release()
print(f"Processed {frame_no} frames | Alert frames: {alerts}")

!ffmpeg -y -i output_raw.mp4 -vcodec libx264 output.mp4 -loglevel quiet

data = base64.b64encode(open("output.mp4", "rb").read()).decode()
display(HTML(f'<video width=600 controls><source src="data:video/mp4;base64,{data}" type="video/mp4"></video>'))

plt.figure(figsize=(10, 4))
plt.plot(ear_values, label="EAR")
plt.axhline(EAR_THRESHOLD, color="red", linestyle="--", label="Threshold")
plt.xlabel("Frame number")
plt.ylabel("Eye Aspect Ratio")
plt.title("Eye Aspect Ratio over time")
plt.legend()
plt.show()

files.download("output.mp4")

