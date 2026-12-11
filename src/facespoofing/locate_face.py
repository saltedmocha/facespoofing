import logging
import os
import pickle

import cv2
import face_recognition

cwd = os.getcwd()
CACHE_FILE = os.path.join(cwd, "known_faces.pkl")
DB_DIR = os.path.join(cwd, "db")
ENCODING_PATH = "db"
TOLERANCE_LEVEL = 0.6


logger = logging.getLogger()


def load_known_faces():

    try:
        with open(CACHE_FILE, "rb") as file:
            cache = pickle.load(file)
    except FileNotFoundError, EOFError, pickle.UnpicklingError:
        cache = {}

    updated_cache = {}

    for dbfold in sorted(os.listdir(DB_DIR)):
        dbimgdir = os.path.join(DB_DIR, dbfold)

        if not os.path.isdir(dbimgdir):
            continue

        for dbimg in sorted(os.listdir(dbimgdir)):
            if not dbimg.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue

            image_path = os.path.join(dbimgdir, dbimg)
            relative_path = os.path.relpath(image_path, DB_DIR)

            stat = os.stat(image_path)

            cached = cache.get(relative_path)

            if (
                cached
                and cached["mtime"] == stat.st_mtime_ns
                and cached["size"] == stat.st_size
            ):
                updated_cache[relative_path] = cached

            else:
                logger.info(f"PRocessing image file: {image_path}")

                image = face_recognition.load_image_file(image_path)
                encodings = face_recognition.face_encodings(image)

                updated_cache[relative_path] = {
                    "mtime": stat.st_mtime_ns,
                    "size": stat.st_size,
                    "name": dbfold,
                    "encoding": encodings[0] if encodings else None,
                }

    temp_file = CACHE_FILE + ".tmp"

    with open(temp_file, "wb") as file:
        pickle.dump(updated_cache, file)

    os.replace(temp_file, CACHE_FILE)

    known_faces = []
    known_names = []

    for entry in updated_cache.values():
        if entry["encoding"] is not None:
            known_faces.append(entry["encoding"])
            known_names.append(entry["name"])

    return known_faces, known_names


def get_name() -> str:
    logger = logging.getLogger()

    name = None
    while name == None:
        name = input("User name: ")
        if len(name) == 0:
            logger.warning("Name is empty")
            name = None
            continue

    return name


def get_known_data():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "rb") as file:
            known_faces, known_names = pickle.load(file)
    else:
        known_faces = []
        known_names = []
        dbdir = os.listdir(os.path.join(cwd, "db/"))

        for dbfold in dbdir:
            dbimgdir = os.path.join(cwd, "db", dbfold)
            dbimgs = os.listdir(dbimgdir)

            for dbimg in dbimgs:
                image = face_recognition.load_image_file(os.path.join(dbimgdir, dbimg))
                face_encoding = face_recognition.face_encodings(image)
                if len(face_encoding) > 0:
                    known_faces.append(face_encoding[0])
                    known_names.append(dbfold)

        with open(CACHE_FILE, "wb") as file:
            pickle.dump((known_faces, known_names), file)

    return known_faces, known_names


def draw_detector(frame, face_locations, face_names):
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

        text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.rectangle(
            frame,
            (left, top - text_size[1]),
            (left + text_size[0], top),
            (0, 0, 255),
            -1,
        )
        cv2.putText(
            frame,
            name,
            (left, top - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
        )


def compare_faces(known_faces, known_names, face_encoding, face_names, tolerance):
    name = "Unknown"

    if known_faces:
        distances = face_recognition.face_distance(known_faces, face_encoding)

        best_match = distances.argmin()
        best_distance = float(distances[best_match])

        if best_distance <= tolerance:
            match_score = (1 - best_distance / tolerance) * 100

            name = f"{known_names[best_match]} Confidence: {match_score:.1f}% tolerance: {tolerance}"

    face_names.append(name)


def read_frames(frame, model):
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(
        rgb_frame, model=model, number_of_times_to_upsample=0
    )
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    face_locations = [
        (top * 2, right * 2, bottom * 2, left * 2)
        for top, right, bottom, left in face_locations
    ]

    return face_encodings, face_locations


def read_faces(tolerance=None, model="hog"):
    if not tolerance:
        tolerance = 0.6

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.fatal("Failed to open webcam")

    known_faces, known_names = load_known_faces()

    face_locations = []
    face_encodings = []
    face_names = []

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.critical("Failed to read frames")
            break

        face_encodings, face_locations = read_frames(frame, model)
        face_names = []
        for face_encoding in face_encodings:
            compare_faces(
                known_faces, known_names, face_encoding, face_names, tolerance
            )

        draw_detector(frame, face_locations, face_names)
        cv2.imshow("Facespoofing", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            logger.info("Cleaning up")
            break

    cap.release()
    cv2.destroyAllWindows()
