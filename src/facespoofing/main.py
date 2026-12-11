import argparse
import logging
import sys

import cv2

from facespoofing.locate_face import read_webcam

cv2.startWindowThread()

parser: argparse.ArgumentParser = argparse.ArgumentParser(
    prog="Face Recognition FaceSpoofing Demo",
    description="Test facespoofing dengan atau tanpa liveness detection",
)

parser.add_argument("-l", "--liveness", action=argparse.BooleanOptionalAction)


def get_name() -> str:
    logger: logging.Logger = logging.getLogger()

    name: str | None = None
    while name == None:
        name = input("User name: ")
        if len(name) == 0:
            logger.warning("Name is empty")
            name = None
            continue

    return name


def liveness_main():
    print("Liveness")
    sys.exit(0)


def main() -> None:
    logger: logging.Logger = logging.getLogger()

    args: argparse.Namespace = parser.parse_args()
    if args.liveness:
        liveness_main()

    name: str = get_name()
    cap: cv2.VideoCapture = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.critical("Failed to capture video, Webcam could not be opened")
        sys.exit(1)

    try:
        read_webcam(cap, name)
    except KeyboardInterrupt:
        logger.info("Cleaning up")
        cap.release()
