import logging
import os

import cv2
import face_recognition
import numpy as np

ENCODING_PATH = "faces"


def load_encoding():
    encodings_list = []
    user_names: list[str] = []

    for file in os.listdir(ENCODING_PATH):
        if file.endswith("_encoding.npy"):
            user_name = file.split("_")[0]
            ecoding = np.load(os.path.join(ENCODING_PATH, file))
            encodings_list.append(ecoding)
            user_names.append(user_name)

    return encodings_list, user_names


def read_webcam(cap: cv2.VideoCapture, name: str):
    logger: logging.Logger = logging.getLogger()
    while True:
        res, frame = cap.read()
        if not res:
            logger.warning("Failed to get frame")
            break
        cv2.namedWindow("Image Capture", cv2.WINDOW_AUTOSIZE)
        cv2.imshow("Image Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord("c"):
            img_path = f"img/{name}.jpg"
            cv2.imwrite(img_path, frame)

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_encoding = face_recognition.face_encodings(img_rgb)

            if face_encoding:
                np.save(f"{ENCODING_PATH}/{name}_encoding.npy", face_encoding[0])

        if cv2.waitKey(1) & 0xFF == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            break
