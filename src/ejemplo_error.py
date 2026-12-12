import json
import os
from unittest.mock import patch

from src.motor import Entrada, EstadoGarantia, motor


def ejecutar_error() -> None:
    entrada_prueba = Entrada(
        id_ticket="INC-999",
        reporte_inspeccion="Notebook con falla de encendido tras golpe leve en esquina superior.",
        modelo_notebook="Lenovo ThinkPad T14",
        estado_garantia=EstadoGarantia.vigente,
        stock_disponible=2,
        stock_reservado=1,
    )

    # Simulamos una clave inválida solo en el entorno de este proceso (no modifica .env)
    with patch.dict(os.environ, {"GEMINI_API_KEY": "clave_invalida_para_prueba"}):
        resultado = motor(entrada_prueba)

    print("=== EJECUCIÓN CON ERROR (SALIDA DE MOTOR) ===")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ejecutar_error()