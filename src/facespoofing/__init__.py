import logging
import logging.handlers
import os

from facespoofing.main import main

FORMAT: str = "%(asctime)s - [%(module)s-%(funcName)s] - %(levelname)s | %(message)s"
formatter: logging.Formatter = logging.Formatter(FORMAT)
logger: logging.Logger = logging.getLogger()
logger.setLevel(logging.DEBUG)

level: int = logging.DEBUG
is_debug: str | None = os.getenv("DEBUG")
if is_debug != None and is_debug.casefold() == "false":
    level = logging.INFO

file_handler: logging.handlers.RotatingFileHandler = (
    logging.handlers.RotatingFileHandler(
        "facespoofing.log", maxBytes=100, backupCount=3
    )
)
file_handler.setLevel(level=level)
file_handler.setFormatter(formatter)

stdout_handler: logging.StreamHandler = logging.StreamHandler()
stdout_handler.setLevel(level=level)
stdout_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(stdout_handler)

if __name__ == "__main__":
    main()
