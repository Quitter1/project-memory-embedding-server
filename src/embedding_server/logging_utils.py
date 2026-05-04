import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """配置控制台日志，格式统一。"""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 抑制 sentence-transformers 的详细日志
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
