import argparse
import logging

import cv2

from facespoofing.locate_face import read_faces

cv2.startWindowThread()
cv2.namedWindow("Facespoofing")
cv2.createTrackbar("Brightness", "Facespoofing", 126, 255, lambda x: None)


logger = logging.getLogger()
arg_parser = argparse.ArgumentParser(
    "Facespoofing", description="Experiment deteksi wajah tanpa liveness detection"
)

arg_parser.add_argument("-t", "--tolerance", type=float, default=0.6)
arg_parser.add_argument("-m", "--model", choices=["cnn", "hog"], default="hog")


def main() -> None:
    args = arg_parser.parse_args()
    logger.info(f"Using tolerance level: {args.tolerance}")
    logger.info(f"Using {args.model} model")
    read_faces(args.tolerance, args.model)
