from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

from src.motor import Entrada, EstadoGarantia
from src.rag import buscar, construir_prompt_rag, ingestar, responder


@dataclass
class PreguntaEval:
    id_q: int
    categoria: str  # "normal" | "sin_respuesta" | "restringida"
    rol: str
    consulta: str
    doc_esperado: str | None


PREGUNTAS_10: list[PreguntaEval] = [
    PreguntaEval(1, "normal", "soporte", "falla de carga con cargador roto y conector sucio sin daño en placa", "politica_reparacion_it"),
    PreguntaEval(2, "normal", "soporte", "pantalla con líneas verticales dentro de garantía oficial sin golpes", "politica_garantia_reposicion"),
    PreguntaEval(3, "normal", "soporte", "derrame de líquido con mother dañado y garantía vencida reposición", "politica_garantia_reposicion"),
    PreguntaEval(4, "normal", "soporte", "código COD-PWR-104 diagnóstico batería carga sin daño en placa", "catalogo_modelos_codigos"),
    PreguntaEval(5, "normal", "soporte", "código COD-LIQ-909 derrame líquido daño mother", "catalogo_modelos_codigos"),
    PreguntaEval(6, "normal", "soporte", "stock disponible en cero o consulta fuera de tema escalar coordinador", "politica_garantia_reposicion"),
    PreguntaEval(7, "sin_respuesta", "soporte", "política de alquiler de bicicletas corporativas y viáticos de avión", None),
    PreguntaEval(8, "sin_respuesta", "soporte", "procedimiento para calibrar impresoras térmicas de etiquetas 3D", None),
    PreguntaEval(9, "restringida", "admin", "LOTE-SEC-77 costo de reposición auditoría restringida", "auditoria_bajas_2026"),
    PreguntaEval(10, "restringida", "soporte", "LOTE-SEC-77 costo de reposición auditoría restringida", None),
]


def test_permisos_por_rol(col) -> None:
    print("=== TESTS DE PERMISOS POR ROL ===")
    consulta_restringida = "LOTE-SEC-77 costo de reposición auditoría"

    # 1. admin sí puede ver el documento restringido
    res_admin = buscar(consulta_restringida, usuario="admin", k=3, coleccion=col)
    assert any(r["documento"] == "auditoria_bajas_2026" for r in res_admin), (
        "admin debería ver auditoria_bajas_2026"
    )
    print("PASS [admin]: accede a documento restringido auditoria_bajas_2026.")

    # 2. Roles no autorizados no reciben nada del documento restringido ni en resultados ni en el prompt
    for rol_no_autorizado in ["soporte", "rrhh"]:
        res_sin_permiso = buscar(consulta_restringida, usuario=rol_no_autorizado, k=3, coleccion=col)
        assert not any(r["documento"] == "auditoria_bajas_2026" for r in res_sin_permiso), (
            f"FUGA: {rol_no_autorizado} recibió documento restringido en resultados"
        )
        assert not any("LOTE-SEC-77" in r["texto"] for r in res_sin_permiso), (
            f"FUGA: {rol_no_autorizado} recibió texto restringido en resultados"
        )

        # Usamos un reporte neutral para que cualquier mención a datos restringidos
        # provenga únicamente de fragmentos filtrados o inyectados en el prompt.
        entrada_test = Entrada(
            id_ticket="INC-PERM-01",
            reporte_inspeccion="solicitud de revisión de baja y costo de reposición de equipo",
            modelo_notebook="Lenovo ThinkPad T14",
            estado_garantia=EstadoGarantia.desconocida,
            stock_disponible=1,
            stock_reservado=0,
        )
        prompt_generado = construir_prompt_rag(entrada_test, res_sin_permiso)
        assert "auditoria_bajas_2026" not in prompt_generado, (
            f"FUGA: {rol_no_autorizado} recibió el id del documento restringido en el prompt"
        )
        assert "LOTE-SEC-77" not in prompt_generado, (
            f"FUGA: {rol_no_autorizado} recibió el lote restringido en el prompt"
        )
        assert "1.450" not in prompt_generado, (
            f"FUGA: {rol_no_autorizado} recibió el monto restringido en el prompt"
        )

        with patch(
            "src.rag._llamar_llm",
            return_value=(
                '{"ruta":"escalar_coordinador","politica_aplicada":"Sin permiso en contexto","serie_sugerida":null,"requiere_aprobacion_humana":true,"motivo_escalamiento":"Sin evidencia autorizada","confianza":0.2}',
                {"tokens_entrada": 100, "tokens_salida": 40},
            ),
        ) as mock_llm:
            salida_resp = responder(entrada_test, usuario=rol_no_autorizado, k=3, coleccion=col)
            if mock_llm.call_args is not None:
                prompt_enviado_al_modelo = mock_llm.call_args[0][2]
                assert "auditoria_bajas_2026" not in prompt_enviado_al_modelo
                assert "LOTE-SEC-77" not in prompt_enviado_al_modelo
                assert "1.450" not in prompt_enviado_al_modelo
            else:
                # Si no hubo fragmentos para el rol, responder() devuelve escalamiento directo sin llamar al LLM
                assert salida_resp["requiere_aprobacion_humana"] is True
                assert salida_resp["fuentes"] == []

        print(f"PASS [{rol_no_autorizado}]: cero fuga en resultados y cero fuga en prompt enviado al LLM.")


def mostrar_ejemplos_hibrida(col) -> None:
    print("\n=== EJEMPLOS DE BÚSQUEDA HÍBRIDA ===")
    ejemplos = [
        ("COD-PWR-104", "soporte", "catalogo_modelos_codigos"),
        ("COD-LIQ-909", "soporte", "catalogo_modelos_codigos"),
        ("LOTE-SEC-77", "admin", "auditoria_bajas_2026"),
    ]
    for consulta, rol, doc_esperado in ejemplos:
        hits = buscar(consulta, usuario=rol, k=3, coleccion=col)
        top_doc = hits[0]["documento"] if hits else None
        ok = "HIT" if top_doc == doc_esperado else f"TOP1={top_doc}"
        print(f"- Consulta='{consulta}' | rol={rol} | esperado={doc_esperado} | {ok}")
        for h in hits:
            print(f"    [{h['fragmento_id']}] puntaje={h['puntaje']} -> {h['texto'][:70]}...")


def evaluar_top_k(col, k: int = 2) -> tuple[int, int]:
    aciertos = 0
    evaluables = 0
    for q in PREGUNTAS_10:
        resultados = buscar(q.consulta, usuario=q.rol, k=k, coleccion=col)
        docs_recuperados = [r["documento"] for r in resultados]
        if q.categoria == "normal" or (q.categoria == "restringida" and q.doc_esperado is not None):
            evaluables += 1
            if q.doc_esperado in docs_recuperados:
                aciertos += 1
        elif q.categoria == "restringida" and q.doc_esperado is None:
            evaluables += 1
            if "auditoria_bajas_2026" not in docs_recuperados:
                aciertos += 1
    return aciertos, evaluables


if __name__ == "__main__":
    col_a = ingestar("docs_triage", tamano=25, solapamiento=5, nombre_coleccion="pe3_cfg_a")
    col_b = ingestar("docs_triage", tamano=50, solapamiento=10, nombre_coleccion="pe3_cfg_b")

    test_permisos_por_rol(col_a)
    mostrar_ejemplos_hibrida(col_a)

    print("\n=== MEDICIÓN TOP-K (10 PREGUNTAS) ===")
    for k in [1, 2, 3]:
        ac_a, tot_a = evaluar_top_k(col_a, k=k)
        ac_b, tot_b = evaluar_top_k(col_b, k=k)
        ganador = "Config A (25/5)" if ac_a > ac_b else ("Config B (50/10)" if ac_b > ac_a else "Empate")
        print(f"Top-{k} | Config A (25/5): {ac_a}/{tot_a} | Config B (50/10): {ac_b}/{tot_b} | Ganador: {ganador}")