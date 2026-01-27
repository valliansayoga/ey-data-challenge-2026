import logging


def setup_logger(name: str | None = None) -> logging.Logger:
    if name is None:
        name = __name__
    logging.basicConfig(
        format="[%(asctime)s][%(levelname)s][%(name)s]: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(name)
    return logger
