import torch

from translatetr.config import load_config
from translatetr.utils.device import get_device
from translatetr.utils.logger import setup_logger


def main() -> None:
    """Check the TranslateTR development environment."""

    config = load_config()

    logger = setup_logger(
        level=config["logging"]["level"],
        log_dir=config["logging"]["directory"],
    )

    logger.info("Starting TranslateTR environment check")

    logger.info("Project: %s", config["project"]["name"])
    logger.info("Version: %s", config["project"]["version"])
    logger.info("PyTorch version: %s", torch.__version__)

    device = get_device(config["model"]["device"])

    logger.info("Selected device: %s", device)

    tensor = torch.randn(3, 3, device=device)
    result = tensor @ tensor

    logger.info("Tensor device: %s", result.device)
    logger.info("Tensor shape: %s", result.shape)

    logger.info("Environment check completed successfully")


if __name__ == "__main__":
    main()
