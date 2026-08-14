"""
utils/logger.py — Logger centralizado del pipeline
Escribe simultáneamente a consola (con color) y a archivo .log
"""

import logging
import sys
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# ANSI colors (funciona en VS Code terminal)
# ---------------------------------------------------------------------------

class _Color:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    RED    = "\033[91m"
    YELLOW = "\033[93m"
    GREEN  = "\033[92m"
    CYAN   = "\033[96m"
    GRAY   = "\033[90m"
    BLUE   = "\033[94m"
    PURPLE = "\033[95m"


class _ColorFormatter(logging.Formatter):
    """Formatter con colores para la consola."""

    LEVEL_COLORS = {
        logging.DEBUG:    _Color.GRAY,
        logging.INFO:     _Color.RESET,
        logging.WARNING:  _Color.YELLOW,
        logging.ERROR:    _Color.RED,
        logging.CRITICAL: _Color.RED + _Color.BOLD,
    }

    def format(self, record):
        color = self.LEVEL_COLORS.get(record.levelno, _Color.RESET)
        msg   = super().format(record)
        return f"{color}{msg}{_Color.RESET}"


# ---------------------------------------------------------------------------
# Prefijos visuales para mensajes de pipeline (sin nivel logging)
# ---------------------------------------------------------------------------

PREFIX = {
    "ok":      f"{_Color.GREEN}  ✅{_Color.RESET}",
    "error":   f"{_Color.RED}  ❌{_Color.RESET}",
    "warn":    f"{_Color.YELLOW}  ⚠️ {_Color.RESET}",
    "info":    f"{_Color.CYAN}  ℹ️ {_Color.RESET}",
    "skip":    f"{_Color.GRAY}  ⏭️ {_Color.RESET}",
    "discard": f"{_Color.YELLOW}  🗑️ {_Color.RESET}",
    "model":   f"{_Color.PURPLE}  🤖{_Color.RESET}",
    "sat":     f"{_Color.BLUE}  🛰️ {_Color.RESET}",
    "street":  f"{_Color.CYAN}  📸{_Color.RESET}",
    "export":  f"{_Color.GREEN}  📦{_Color.RESET}",
}


# ---------------------------------------------------------------------------
# Inicialización
# ---------------------------------------------------------------------------

_logger: logging.Logger | None = None
_log_file: Path | None = None


def setup_logger(logs_dir: Path) -> logging.Logger:
    """
    Crea (o reutiliza) el logger del pipeline.
    Llama a esta función UNA sola vez desde main.py al arrancar.
    """
    global _logger, _log_file

    if _logger is not None:
        return _logger

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_file = logs_dir / f"pipeline_{timestamp}.log"

    logger = logging.getLogger("torres")
    logger.setLevel(logging.DEBUG)

    # Handler consola — INFO y superior, con color
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(_ColorFormatter("%(message)s"))

    # Handler archivo — DEBUG y superior, sin color
    fh = logging.FileHandler(_log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))

    logger.addHandler(ch)
    logger.addHandler(fh)

    _logger = logger
    return logger


def get_logger() -> logging.Logger:
    """Obtén el logger desde cualquier módulo sin pasar referencias."""
    if _logger is None:
        raise RuntimeError("Llama a setup_logger() antes de get_logger()")
    return _logger


def get_log_file() -> Path | None:
    return _log_file


# ---------------------------------------------------------------------------
# Helpers de pipeline — mensajes con prefijo visual
# ---------------------------------------------------------------------------

def log(tipo: str, mensaje: str):
    """
    Imprime un mensaje con prefijo visual y lo guarda en el log.

    Tipos: ok, error, warn, info, skip, discard, model, sat, street, export
    """
    prefix = PREFIX.get(tipo, "  ")
    get_logger().info(f"{prefix} {mensaje}")


def section(titulo: str, lat: float = None, lon: float = None):
    """Separador visual para cada punto del pipeline."""
    linea = "=" * 62
    if lat is not None and lon is not None:
        get_logger().info(f"\n{_Color.BOLD}{linea}{_Color.RESET}")
        get_logger().info(
            f"{_Color.BOLD}  📍 {lat}, {lon}{_Color.RESET}"
        )
        get_logger().info(f"{_Color.BOLD}{linea}{_Color.RESET}")
    else:
        get_logger().info(f"\n{_Color.BOLD}{linea}{_Color.RESET}")
        get_logger().info(f"{_Color.BOLD}  {titulo}{_Color.RESET}")
        get_logger().info(f"{_Color.BOLD}{linea}{_Color.RESET}")
