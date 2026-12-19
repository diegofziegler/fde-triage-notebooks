import json
from unittest.mock import patch

from src.motor import Entrada, EstadoGarantia, motor


def ejecutar_pruebas_reintento() -> None:
    entrada_prueba = Entrada(
        id_ticket="INC-998",
        reporte_inspeccion=(
            "Notebook con falla intermitente de encendido luego de actualización de BIOS; "
            "sin golpes visibles y equipo fuera de garantía."
        ),
        modelo_notebook="Lenovo ThinkPad T14",
        estado_garantia=EstadoGarantia.vencida,
        stock_disponible=2,
        stock_reservado=1,
    )

    respuesta_valida_reintento = json.dumps(
        {
            "ruta": "reparacion_simple_it",
            "politica_aplicada": (
                "Garantía vencida con falla recuperable en laboratorio; se asigna "
                "reparación simple IT sin consumir stock de reposición."
            ),
            "serie_sugerida": None,
            "requiere_aprobacion_humana": False,
            "motivo_escalamiento": None,
            "confianza": 0.91,
        },
        ensure_ascii=False,
    )

    # Escenario A: Primer intento con JSON inválido (mal formado)
    respuestas_json_invalido = [
        ('{"ruta": "reparacion_simple_it", "politica_aplicada": "JSON truncado', {"tokens_entrada": 310, "tokens_salida": 25}),
        (respuesta_valida_reintento, {"tokens_entrada": 365, "tokens_salida": 95}),
    ]

    with patch("src.motor._llamar_gemini", side_effect=respuestas_json_invalido):
        res_a = motor(entrada_prueba)

    print("=== ESCENARIO A: PRIMER INTENTO CON JSON INVÁLIDO -> REINTENTO EXITOSO ===")
    print(json.dumps(res_a, ensure_ascii=False, indent=2))
    print()

    # Escenario B: Primer intento con JSON válido pero fuera de contrato Pydantic
    json_fuera_contrato = json.dumps(
        {
            "ruta": "ruta_inexistente",
            "politica_aplicada": "ok",
            "serie_sugerida": None,
            "requiere_aprobacion_humana": False,
            "motivo_escalamiento": None,
            "confianza": 1.8,
        },
        ensure_ascii=False,
    )
    respuestas_contrato_invalido = [
        (json_fuera_contrato, {"tokens_entrada": 310, "tokens_salida": 45}),
        (respuesta_valida_reintento, {"tokens_entrada": 380, "tokens_salida": 95}),
    ]

    with patch("src.motor._llamar_gemini", side_effect=respuestas_contrato_invalido):
        res_b = motor(entrada_prueba)

    print("=== ESCENARIO B: PRIMER INTENTO CON ERROR DE CONTRATO -> REINTENTO EXITOSO ===")
    print(json.dumps(res_b, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ejecutar_pruebas_reintento()
    