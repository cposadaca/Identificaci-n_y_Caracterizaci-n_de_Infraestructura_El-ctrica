"""
utils/quota.py — Control de cuotas mensuales para APIs de pago (Google Static Maps,
Street View) y de uso propio (Mapillary). Persiste en outputs/quota_usage.json,
con reset automático al cambiar de mes.
"""

import json
from datetime import datetime
from pathlib import Path

from utils.logger import log


class Quota:
    def __init__(self, nombre: str, limite_mensual: int, archivo: Path):
        self.nombre  = nombre
        self.limite  = max(0, int(limite_mensual))
        self.archivo = archivo
        self._data   = self._cargar()

    # ── internos ──────────────────────────────────────────────────────────
    def _mes_actual(self) -> str:
        return datetime.now().strftime("%Y-%m")

    def _cargar(self) -> dict:
        data = {}
        if self.archivo.exists():
            try:
                data = json.loads(self.archivo.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        if data.get("mes") != self._mes_actual():
            data = {"mes": self._mes_actual(), "contadores": {}}
        data.setdefault("contadores", {})
        data["contadores"].setdefault(self.nombre, 0)
        return data

    def _guardar(self):
        self.archivo.parent.mkdir(parents=True, exist_ok=True)
        self.archivo.write_text(json.dumps(self._data, indent=2, ensure_ascii=False),
                                 encoding="utf-8")

    # ── API pública ──────────────────────────────────────────────────────
    @property
    def usado(self) -> int:
        return self._data["contadores"].get(self.nombre, 0)

    @property
    def restante(self) -> int:
        return max(0, self.limite - self.usado)

    def disponible(self, n: int = 1) -> bool:
        return self.usado + n <= self.limite

    def consumir(self, n: int = 1) -> bool:
        """Intenta consumir n unidades. Si excede el límite, no consume y retorna False."""
        # recarga por si otro proceso/módulo actualizó el archivo (o cambió el mes)
        self._data = self._cargar()
        if not self.disponible(n):
            log("warn", f"Cuota '{self.nombre}' agotada: {self.usado}/{self.limite} "
                        f"— se omite la llamada")
            return False
        self._data["contadores"][self.nombre] = self.usado + n
        self._guardar()
        return True

    def estado(self) -> str:
        return f"{self.nombre}: {self.usado}/{self.limite} ({self.restante} restantes)"


def resumen(path: Path, nombres: list) -> str:
    """Texto corto con el uso de varios contadores, para mostrar en el menú."""
    if not path.exists():
        return "sin uso registrado este mes"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "sin uso registrado este mes"
    contadores = data.get("contadores", {})
    return " | ".join(f"{n}: {contadores.get(n, 0)}" for n in nombres)
