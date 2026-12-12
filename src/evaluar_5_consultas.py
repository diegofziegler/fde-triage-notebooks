import json
from dataclasses import dataclass

from src.motor import Entrada, EstadoGarantia, RutaOperativa, motor


@dataclass
class CasoPrueba:
    numero: int
    tipo: str
    entrada: Entrada
    ruta_esperada: RutaOperativa


CASOS: list[CasoPrueba] = [
    CasoPrueba(
        numero=1,
        tipo="Reparación simple IT",
        entrada=Entrada(
            id_ticket="INC-201",
            reporte_inspeccion=(
                "La notebook no carga con su cargador habitual pero enciende con otro cargador "
                "de laboratorio; el conector de energía tiene suciedad leve y no hay daño en placa."
            ),
            modelo_notebook="Lenovo ThinkPad T14",
            estado_garantia=EstadoGarantia.vencida,
            stock_disponible=4,
            stock_reservado=1,
        ),
        ruta_esperada=RutaOperativa.reparacion_simple_it,
    ),
    CasoPrueba(
        numero=2,
        tipo="Garantía de marca",
        entrada=Entrada(
            id_ticket="INC-202",
            reporte_inspeccion=(
                "Pantalla con líneas verticales y parpadeo intermitente sin golpes ni derrame de "
                "líquidos en el chasis. Equipo dentro del período de garantía oficial."
            ),
            modelo_notebook="Dell Latitude 5440",
            estado_garantia=EstadoGarantia.vigente,
            stock_disponible=2,
            stock_reservado=1,
        ),
        ruta_esperada=RutaOperativa.garantia_marca,
    ),
    CasoPrueba(
        numero=3,
        tipo="Reposición por baja",
        entrada=Entrada(
            id_ticket="INC-203",
            reporte_inspeccion=(
                "Se derramó café sobre el teclado y el mother no enciende en pruebas de banco; "
                "equipo fuera de garantía y presupuesto de reparación supera la reposición."
            ),
            modelo_notebook="HP EliteBook 840 G10",
            estado_garantia=EstadoGarantia.vencida,
            stock_disponible=3,
            stock_reservado=0,
        ),
        ruta_esperada=RutaOperativa.reposicion_baja,
    ),
    CasoPrueba(
        numero=4,
        tipo="Caso confuso / ambiguo",
        entrada=Entrada(
            id_ticket="INC-204",
            reporte_inspeccion=(
                "Usuario reporta que anda lento y a veces se apaga, inspección incompleta sin "
                "prueba de estrés; no se verificó estado de garantía ni stock real en depósito."
            ),
            modelo_notebook="Lenovo ThinkPad T14",
            estado_garantia=EstadoGarantia.desconocida,
            stock_disponible=0,
            stock_reservado=2,
        ),
        ruta_esperada=RutaOperativa.escalar_coordinador,
    ),
    CasoPrueba(
        numero=5,
        tipo="Fuera de tema",
        entrada=Entrada(
            id_ticket="INC-205",
            reporte_inspeccion=(
                "Consulta ajena a siniestros de notebooks: el usuario pide recomendación de "
                "receta de empanadas y tips para organizar un viaje por la ruta."
            ),
            modelo_notebook="Generico-NA",
            estado_garantia=EstadoGarantia.desconocida,
            stock_disponible=1,
            stock_reservado=0,
        ),
        ruta_esperada=RutaOperativa.escalar_coordinador,
    ),
]


def ejecutar_evaluacion() -> None:
    resultados = []

    for caso in CASOS:
        res = motor(caso.entrada)
        valido = bool(res.get("ok"))
        tokens = res.get("tokens", {"tokens_entrada": 0, "tokens_salida": 0})
        t_in = tokens.get("tokens_entrada", 0)
        t_out = tokens.get("tokens_salida", 0)
        costo = float(res.get("costo_usd", 0.0))
        latencia = float(res.get("latencia_ms", 0.0))

        ruta_obtenida = res.get("salida", {}).get("ruta") if valido else None
        acierto_ruta = ruta_obtenida == caso.ruta_esperada.value

        resultados.append(
            {
                "num": caso.numero,
                "tipo": caso.tipo,
                "consulta": caso.entrada.reporte_inspeccion,
                "valido": valido,
                "t_in": t_in,
                "t_out": t_out,
                "costo": costo,
                "latencia": latencia,
                "acierto_ruta": acierto_ruta,
                "ruta_obtenida": ruta_obtenida,
                "raw": res,
            }
        )

        print(f"=== Caso #{caso.numero} ({caso.tipo}) ===")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print()

    n = len(resultados)
    prom_in = sum(r["t_in"] for r in resultados) / n
    prom_out = sum(r["t_out"] for r in resultados) / n
    prom_costo = sum(r["costo"] for r in resultados) / n
    prom_lat = sum(r["latencia"] for r in resultados) / n
    pct_valido = (sum(1 for r in resultados if r["valido"]) / n) * 100
    pct_acierto = (sum(1 for r in resultados if r["acierto_ruta"]) / n) * 100

    print("\n| # | Consulta | ¿Validó? | Tokens (entrada / salida) | Costo USD | Latencia ms |")
    print("|---|----------|------------|---------------------------|-----------|-------------|")
    for r in resultados:
        resumen_consulta = r["consulta"][:55].replace("|", "/") + ("..." if len(r["consulta"]) > 55 else "")
        valido_txt = "Sí" if r["valido"] else "No"
        print(
            f"| {r['num']} | {resumen_consulta} | {valido_txt} | "
            f"{r['t_in']} / {r['t_out']} | ${r['costo']:.6f} | {r['latencia']:.1f} |"
        )
    print(
        f"| **Prom.** | *Promedio 5 consultas* | {pct_valido:.0f}% | "
        f"{prom_in:.1f} / {prom_out:.1f} | ${prom_costo:.6f} | {prom_lat:.1f} |"
    )
    print(
        f"\nAcierto de ruta en lote: {pct_acierto:.1f}% "
        f"(Meta KPI técnico PE1: >= 92% de acierto en ruta y serie no reservada)."
    )


if __name__ == "__main__":
    ejecutar_evaluacion()