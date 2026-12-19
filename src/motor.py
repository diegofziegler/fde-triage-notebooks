import os
import re
import time
from enum import Enum
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError as GeminiAPIError
from groq import Groq, GroqError
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

# Valores por defecto de referencia en USD por 1M de tokens
PRECIO_ENTRADA_USD_1M_DEFAULT = 0.30
PRECIO_SALIDA_USD_1M_DEFAULT = 2.50


class RutaOperativa(str, Enum):
    reparacion_simple_it = "reparacion_simple_it"
    garantia_marca = "garantia_marca"
    reposicion_baja = "reposicion_baja"
    escalar_coordinador = "escalar_coordinador"


class EstadoGarantia(str, Enum):
    vigente = "vigente"
    vencida = "vencida"
    desconocida = "desconocida"


class Entrada(BaseModel):
    id_ticket: str = Field(min_length=3)
    reporte_inspeccion: str = Field(min_length=10)
    modelo_notebook: str = Field(min_length=3)
    estado_garantia: EstadoGarantia = EstadoGarantia.desconocida
    stock_disponible: int = Field(ge=0)
    stock_reservado: int = Field(ge=0)


class Salida(BaseModel):
    ruta: RutaOperativa
    politica_aplicada: str = Field(min_length=5)
    serie_sugerida: Optional[str] = None
    requiere_aprobacion_humana: bool = True
    motivo_escalamiento: Optional[str] = None
    confianza: float = Field(ge=0.0, le=1.0)


PROMPT = """Sos el asistente de triage de siniestros de notebooks de la Mesa de Ayuda IT (Empresa XYZ).
Analizá el caso y devolvé ÚNICAMENTE un JSON válido con las claves:
- "ruta": uno de ["reparacion_simple_it", "garantia_marca", "reposicion_baja", "escalar_coordinador"]
- "politica_aplicada": string explicando la regla/política aplicada (ej. garantía vigente, reparación simple IT, reposición con serie no reservada, o contingencia por stock cero / caso ambiguo / fuera de tema)
- "serie_sugerida": string con N/A o código de serie candidato solo si aplica reposición; si no aplica, null
- "requiere_aprobacion_humana": booleano (true para derivación a garantía, reposición o escalamiento)
- "motivo_escalamiento": string si requiere escalamiento/revisión o es confuso/fuera de tema; si no, null
- "confianza": número decimal entre 0.0 y 1.0

Datos del caso:
- ID Ticket: {id_ticket}
- Modelo notebook: {modelo_notebook}
- Estado de garantía: {estado_garantia}
- Stock disponible (no reservado): {stock_disponible}
- Stock reservado: {stock_reservado}
- Reporte de siniestro e inspección: {reporte_inspeccion}
"""


def _resolver_config_llm(model_override: Optional[str] = None) -> tuple[str, Any, str]:
    proveedor = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()

    if proveedor == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Falta configurar GEMINI_API_KEY en el entorno o archivo .env.")
        modelo = (
            model_override
            or os.getenv("GEMINI_MODEL_NAME")
            or "gemini-2.5-flash"
        ).strip()
        cliente = genai.Client(api_key=api_key)
        return proveedor, cliente, modelo

    if proveedor == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Falta configurar GROQ_API_KEY en el entorno o archivo .env.")
        modelo = (
            model_override
            or os.getenv("GROQ_MODEL_NAME")
            or os.getenv("GROQ_MODEL")
            or "llama-3.3-70b-versatile"
        ).strip()
        cliente = Groq(api_key=api_key)
        return proveedor, cliente, modelo

    raise ValueError(
        f"Proveedor LLM no soportado: '{proveedor}'. Valores esperados: 'gemini', 'groq'."
    )


def _llamar_gemini(client: genai.Client, prompt: str, model: str) -> tuple[str, dict]:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    texto = response.text or ""
    usage_meta = response.usage_metadata
    uso = {
        "tokens_entrada": int(getattr(usage_meta, "prompt_token_count", 0) or 0),
        "tokens_salida": int(getattr(usage_meta, "candidates_token_count", 0) or 0),
    }
    return texto, uso


def _llamar_groq(client: Groq, prompt: str, model: str) -> tuple[str, dict]:
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    texto = (response.choices[0].message.content or "") if response.choices else ""
    usage = response.usage
    uso = {
        "tokens_entrada": int(getattr(usage, "prompt_tokens", 0) or 0),
        "tokens_salida": int(getattr(usage, "completion_tokens", 0) or 0),
    }
    return texto, uso


def _llamar_llm(proveedor: str, client: Any, prompt: str, model: str) -> tuple[str, dict]:
    if proveedor == "gemini":
        return _llamar_gemini(client, prompt, model)
    if proveedor == "groq":
        return _llamar_groq(client, prompt, model)
    raise ValueError(f"Proveedor LLM no soportado: '{proveedor}'.")


def _normalizar_slug_modelo(modelo: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", modelo.strip()).strip("_").upper()
    return slug or "MODELO_DEFAULT"


def _leer_precio_con_fallback(
    claves_ordenadas: list[str],
    valor_defecto: float,
) -> float:
    for clave in claves_ordenadas:
        raw = os.getenv(clave)
        if raw is not None and raw.strip():
            try:
                precio = float(raw.strip().replace(",", "."))
                if precio >= 0:
                    return precio
            except ValueError:
                continue
    return valor_defecto


def _claves_precio_modelo(proveedor: str, modelo: str, sentido: str) -> list[str]:
    """sentido: 'ENTRADA' o 'SALIDA'."""
    slug_modelo = _normalizar_slug_modelo(modelo)
    prov_upper = proveedor.strip().upper()
    claves = [
        f"{slug_modelo}_PRECIO_{sentido}_USD_1M",
        f"{prov_upper}_{slug_modelo}_PRECIO_{sentido}_USD_1M",
    ]
    if prov_upper == "GROQ" and "LLAMA_3_3" in slug_modelo:
        claves.append(f"GROQ_LLAMA_3_3_PRECIO_{sentido}_USD_1M")
    claves.append(f"PRECIO_{sentido}_USD_1M")
    return claves


def _calcular_costo(uso: dict, modelo: str, proveedor: str = "gemini") -> float:
    precio_entrada = _leer_precio_con_fallback(
        _claves_precio_modelo(proveedor, modelo, "ENTRADA"),
        PRECIO_ENTRADA_USD_1M_DEFAULT,
    )
    precio_salida = _leer_precio_con_fallback(
        _claves_precio_modelo(proveedor, modelo, "SALIDA"),
        PRECIO_SALIDA_USD_1M_DEFAULT,
    )

    costo = (
        (uso["tokens_entrada"] / 1_000_000) * precio_entrada
        + (uso["tokens_salida"] / 1_000_000) * precio_salida
    )
    return round(costo, 8)


def motor(entrada: Entrada, model: Optional[str] = None) -> dict:
    inicio = time.perf_counter()
    prompt_base = PROMPT.format(
        id_ticket=entrada.id_ticket,
        modelo_notebook=entrada.modelo_notebook,
        estado_garantia=entrada.estado_garantia.value,
        stock_disponible=entrada.stock_disponible,
        stock_reservado=entrada.stock_reservado,
        reporte_inspeccion=entrada.reporte_inspeccion,
    )

    try:
        proveedor, client, modelo_resuelto = _resolver_config_llm(model_override=model)
        texto, uso = _llamar_llm(proveedor, client, prompt_base, modelo_resuelto)
        latencia_ms = (time.perf_counter() - inicio) * 1000
        costo_usd = _calcular_costo(uso, modelo_resuelto, proveedor=proveedor)

        try:
            salida = Salida.model_validate_json(texto)
            return {
                "ok": True,
                "proveedor": proveedor,
                "modelo": modelo_resuelto,
                "salida": salida.model_dump(mode="json"),
                "tokens": uso,
                "costo_usd": costo_usd,
                "latencia_ms": round(latencia_ms, 1),
            }
        except ValidationError as err_1:
            campos_fallidos_1 = [
                {"campo": ".".join(str(x) for x in e["loc"]), "error": e["msg"]}
                for e in err_1.errors()
            ]

            prompt_reintento = (
                f"{prompt_base}\n\n"
                f"ATENCIÓN: Tu respuesta anterior falló la validación Pydantic en: {campos_fallidos_1}.\n"
                "Corregí estrictamente esos campos y devolvé solo el JSON válido."
            )
            inicio_reintento = time.perf_counter()
            texto_2, uso_2 = _llamar_llm(proveedor, client, prompt_reintento, modelo_resuelto)
            latencia_ms += (time.perf_counter() - inicio_reintento) * 1000
            uso_total = {
                "tokens_entrada": uso["tokens_entrada"] + uso_2["tokens_entrada"],
                "tokens_salida": uso["tokens_salida"] + uso_2["tokens_salida"],
            }
            costo_usd = _calcular_costo(uso_total, modelo_resuelto, proveedor=proveedor)

            try:
                salida_2 = Salida.model_validate_json(texto_2)
                return {
                    "ok": True,
                    "proveedor": proveedor,
                    "modelo": modelo_resuelto,
                    "reintento_utilizado": True,
                    "campos_fallidos_primer_intento": campos_fallidos_1,
                    "salida": salida_2.model_dump(mode="json"),
                    "tokens": uso_total,
                    "costo_usd": costo_usd,
                    "latencia_ms": round(latencia_ms, 1),
                }
            except ValidationError as err_2:
                campos_fallidos_2 = [
                    {"campo": ".".join(str(x) for x in e["loc"]), "error": e["msg"]}
                    for e in err_2.errors()
                ]
                return {
                    "ok": False,
                    "proveedor": proveedor,
                    "modelo": modelo_resuelto,
                    "tipo_error": "validation_error_tras_reintento",
                    "campos_fallidos_intento_1": campos_fallidos_1,
                    "campos_fallidos_intento_2": campos_fallidos_2,
                    "tokens": uso_total,
                    "costo_usd": costo_usd,
                    "latencia_ms": round(latencia_ms, 1),
                }

    except (GeminiAPIError, GroqError) as api_err:
        latencia_ms = (time.perf_counter() - inicio) * 1000
        return {
            "ok": False,
            "tipo_error": "api_error",
            "detalle": str(api_err),
            "latencia_ms": round(latencia_ms, 1),
        }
    except Exception as exc:
        latencia_ms = (time.perf_counter() - inicio) * 1000
        return {
            "ok": False,
            "tipo_error": "runtime_or_connection_error",
            "detalle": str(exc),
            "latencia_ms": round(latencia_ms, 1),
        }