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
arg_parser.add_argument("-m", "--model", choices=["cnn", "hog"], default="hog")


def main() -> None:
    args = arg_parser.parse_args()
    if args.tolerance:
        logger.info(f"Added custom tolerance level: {args.tolerance}")
        logger.info(f"Using {args.model} model")
        read_faces(args.tolerance)
    else:
        logger.info(f"Using {args.model} model")
        logger.info("Running default (0.6) tolerance level")
        read_faces()
