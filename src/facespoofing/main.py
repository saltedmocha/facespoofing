import argparse
import logging
import sys

import cv2

from facespoofing.locate_face import read_webcam

cv2.startWindowThread()


logger = logging.getLogger()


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


def main() -> None:
    name = get_name()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.critical("Failed to capture video, Webcam could not be opened")
        sys.exit(1)

    try:
        read_webcam(cap, name)
    except KeyboardInterrupt:
        logger.info("Cleaning up")
        cap.release()
        cv2.destroyAllWindows()
