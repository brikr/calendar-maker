from typer.testing import CliRunner

from calendar_maker import __version__
from calendar_maker.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_doctor() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "torch:" in result.output
    assert "device:" in result.output
