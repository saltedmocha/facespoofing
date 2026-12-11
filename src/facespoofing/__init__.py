import logging
import logging.handlers
import os

from facespoofing.main import main

FORMAT = "%(asctime)s - [%(module)s-%(funcName)s] - %(levelname)s | %(message)s"
formatter = logging.Formatter(FORMAT)
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)

level = logging.DEBUG
is_debug = os.getenv("DEBUG")
if is_debug != None and is_debug.casefold() == "false":
    level = logging.INFO

file_handler = logging.handlers.RotatingFileHandler(
    "facespoofing.log", maxBytes=1000 * 1000 * 5, backupCount=3
)
file_handler.setLevel(level=level)
file_handler.setFormatter(formatter)

stdout_handler = logging.StreamHandler()
stdout_handler.setLevel(level=level)
stdout_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(stdout_handler)

if __name__ == "__main__":
    main()
