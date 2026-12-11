import argparse
import logging

import cv2

from facespoofing.locate_face import read_faces

cv2.startWindowThread()


logger = logging.getLogger()
arg_parser = argparse.ArgumentParser(
    "Facespoofing", description="Experiment deteksi wajah tanpa liveness detection"
)

arg_parser.add_argument("-t", "--tolerance", type=float)


def main() -> None:
    args = arg_parser.parse_args()
    if args.tolerance:
        read_faces(args.tolerance)
    else:
        read_faces()
