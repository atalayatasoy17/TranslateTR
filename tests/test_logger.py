import logging

import pytest

from translatetr.utils.logger import setup_logger


@pytest.fixture
def make_logger(tmp_path, request):
    name = f"translatetr.tests.{request.node.name}"

    def create():
        return setup_logger(name=name, log_dir=tmp_path / "logs")

    yield create
    instance = logging.getLogger(name)
    for handler in instance.handlers.copy():
        instance.removeHandler(handler)
        handler.close()


def test_logs_to_console_and_utf8_file(make_logger, tmp_path, capsys):
    logger = make_logger()
    message = "Türkçe çeviri başladı"
    logger.info(message)

    console = capsys.readouterr().err
    assert f"INFO | {logger.name} | {message}" in console
    assert (tmp_path / "logs/translatetr.log").read_text(encoding="utf-8") == console


def test_info_filters_debug_messages(make_logger, capsys):
    logger = make_logger()
    logger.debug("hidden")
    logger.warning("visible")

    output = capsys.readouterr().err
    assert "hidden" not in output
    assert "WARNING" in output and "visible" in output


def test_repeated_setup_logs_once(make_logger, tmp_path, capsys):
    logger = make_logger()
    same_logger = make_logger()
    assert same_logger is logger
    same_logger.info("single message")

    assert capsys.readouterr().err.count("single message") == 1
    contents = (tmp_path / "logs/translatetr.log").read_text(encoding="utf-8")
    assert contents.count("single message") == 1
