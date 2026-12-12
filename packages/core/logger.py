import json
import logging
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from rich.color import ColorSystem
from rich.style import Style
import sys

request_id_var: ContextVar[str] = ContextVar("request_id", default="")
MAX_LOG_LINES = 10000


def _parse_nested_json(value):
    """Recursively parse JSON strings into Python objects, so a message that
    is itself a JSON string (or contains JSON-encoded sub-strings) renders as
    real nested structure in the log file instead of an escaped string."""
    if isinstance(value, dict):
        return {key: _parse_nested_json(val) for key, val in value.items()}

    if isinstance(value, list):
        return [_parse_nested_json(item) for item in value]

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                return _parse_nested_json(parsed)
        except (json.JSONDecodeError, TypeError):
            pass

    return value


class JsonFormatter(logging.Formatter):
    """Format log records as structured JSON."""

    def format(self, record):
        """Serialize a log record into a structured JSON string."""
        log_record = {
            "level": record.levelname,
            "request_id": request_id_var.get(),
            "message": _parse_nested_json(record.getMessage()),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
        }
        if record.exc_info:
            log_record["exception"] = "".join(
                traceback.format_exception(*record.exc_info)
            )
        return json.dumps(log_record, ensure_ascii=False)


class ColorJsonFormatter(JsonFormatter):
    """JSON formatter that colorizes the level field for console output."""

    _STYLES = {
        logging.WARNING: Style(color="#FFD700"),   # yellow
        logging.ERROR: Style(color="#FF4C4C"),     # red
        logging.CRITICAL: Style(color="#FF4C4C"),  # red
    }
    _DEFAULT_STYLE = Style(color="#4CAF50")  # green

    def format(self, record):
        """Serialize a log record into JSON with the level field colored via rich."""
        line = super().format(record)
        style = self._STYLES.get(record.levelno, self._DEFAULT_STYLE)
        colored_level = style.render(f'"{record.levelname}"', color_system=ColorSystem.TRUECOLOR)
        return line.replace(f'"{record.levelname}"', colored_level, 1)


class _CappedFileHandler(logging.FileHandler):
    """File handler that retains only the most recent max_lines log entries."""

    def __init__(self, filename: str, max_lines: int = MAX_LOG_LINES, encoding: str = "utf-8") -> None:
        """Open the log file, counting its existing lines to track the cap."""
        self.max_lines = max_lines
        self._line_count = 0
        _path = Path(filename)
        if _path.exists():
            try:
                self._line_count = sum(1 for _ in _path.open(encoding=encoding))
            except Exception:
                self._line_count = 0
        super().__init__(filename, mode="a", encoding=encoding)

    def emit(self, record: logging.LogRecord) -> None:
        """Write the record, then trim the file if it now exceeds the cap."""
        super().emit(record)
        self._line_count += 1
        if self._line_count > self.max_lines:
            self._trim()

    def _trim(self) -> None:
        """Rewrite the log file keeping only its last max_lines lines."""
        try:
            self.stream.flush()
            self.stream.close()
            path = Path(self.baseFilename)
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            keep = lines[-int(self.max_lines * 0.8):]
            path.write_text("".join(keep), encoding="utf-8")
            self._line_count = len(keep)
            self.stream = self._open()
        except Exception:
            pass


logger = logging.getLogger("service_logger")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    # File handler 
    _log_dir = Path(__file__).resolve().parents[2] / ".logs" / "logs"
    _log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = _CappedFileHandler(str(_log_dir / "app.log"), max_lines=MAX_LOG_LINES)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler)
    # Console handler 
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.WARNING)
    stream_handler.setFormatter(ColorJsonFormatter())
    logger.addHandler(stream_handler)
