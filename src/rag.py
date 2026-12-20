from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import chromadb
from pydantic import ValidationError
from rank_bm25 import BM25Okapi

from src.motor import (
    Entrada,
    RutaOperativa,
    Salida,
    _calcular_costo,
    _llamar_llm,
    _resolver_config_llm,
)

ROLES_CONOCIDOS = ["soporte", "tecnico_it", "rrhh", "admin"]


def sanitizar_texto(texto: str) -> str:
    """Limpia espacios redundantes y enmascara patrones básicos de PII (DNI/CUIT)."""
    limpio = re.sub(r"\s+", " ", texto).strip()
    # Enmascara secuencias numéricas de 7-8 dígitos (ej. DNI) o CUIT con guiones
    limpio = re.sub(r"\b\d{2}-\d{7,8}-\d{1}\b", "[CUIT_ANONIMIZADO]", limpio)
    limpio = re.sub(r"\b\d{8}\b", "[ID_ANONIMIZADO]", limpio)
    return limpio


def fragmentar_texto(texto: str, tamano: int = 35, solapamiento: int = 8) -> list[str]:
    """Fragmenta por palabras con solapamiento controlado."""
    palabras = texto.split()
    if not palabras:
        return []
    if tamano <= 0:
        raise ValueError("tamano debe ser mayor que 0")
    if solapamiento >= tamano:
        raise ValueError("solapamiento debe ser menor que tamano")

    paso = tamano - solapamiento
    fragmentos: list[str] = []
    for i in range(0, len(palabras), paso):
        trozo = " ".join(palabras[i : i + tamano]).strip()
        if trozo:
            fragmentos.append(trozo)
        if i + tamano >= len(palabras):
            break
    return fragmentos


def _parsear_documento_md(ruta_archivo: Path) -> dict[str, Any]:
    contenido = ruta_archivo.read_text(encoding="utf-8")
    doc_id = ruta_archivo.stem
    seccion = "General"
    roles: list[str] = ["soporte", "admin"]
    cuerpo = contenido

    if contenido.startswith("---"):
        partes = contenido.split("---", 2)
        if len(partes) == 3:
            cabecera, cuerpo = partes[1], partes[2]
            for linea in cabecera.splitlines():
                if ":" not in linea:
                    continue
                clave, valor = linea.split(":", 1)
                clave = clave.strip().lower()
                valor = valor.strip()
                if clave == "id" and valor:
                    doc_id = valor
                elif clave == "seccion" and valor:
                    seccion = valor
                elif clave == "roles":
                    limpio_lista = valor.strip("[]")
                    roles = [r.strip().strip("'\"") for r in limpio_lista.split(",") if r.strip()]

    return {
        "id": doc_id,
        "seccion": seccion,
        "roles": roles,
        "texto": sanitizar_texto(cuerpo),
    }


def _normalizar_roles_usuario(usuario: str | dict[str, Any]) -> list[str]:
    if isinstance(usuario, dict):
        roles = usuario.get("roles") or []
        return [str(r).strip().lower() for r in roles if str(r).strip()]
    rol = str(usuario).strip().lower()
    return [rol] if rol else ["soporte"]


def _filtro_permisos_chroma(usuario: str | dict[str, Any]) -> dict[str, Any]:
    roles = _normalizar_roles_usuario(usuario)
    condiciones = [{f"rol_{r}": True} for r in roles if f"rol_{r}" in {f"rol_{x}" for x in ROLES_CONOCIDOS}]
    if not condiciones:
        return {"rol_ninguno": True}
    if len(condiciones) == 1:
        return condiciones[0]
    return {"$or": condiciones}


import hashlib
import math
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Embedding vectorial local liviano (sin ONNX) compatible con ChromaDB."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectores: Embeddings = []
        for texto in input:
            vec = [0.0] * self.dim
            tokens = _tokenizar(texto)
            if not tokens:
                tokens = ["vacio"]
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                signo = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += signo
            norma = math.sqrt(sum(x * x for x in vec))
            if norma > 0:
                vec = [x / norma for x in vec]
            vectores.append(vec)
        return vectores
        

def ingestar(
    carpeta_documentos: str | Path,
    tamano: int = 35,
    solapamiento: int = 8,
    persist_dir: Optional[str] = None,
    nombre_coleccion: str = "triage_rag",
) -> Any:
    """Lee documentos desde una carpeta, los limpia, fragmenta y guarda en ChromaDB."""
    carpeta = Path(carpeta_documentos)
    if not carpeta.exists() or not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {carpeta}")

    archivos = sorted(
        list(carpeta.glob("*.md")) + list(carpeta.glob("*.txt"))
    )

    documentos = [_parsear_documento_md(p) for p in archivos]

    if persist_dir:
        cliente = chromadb.PersistentClient(path=persist_dir)
    else:
        cliente = chromadb.EphemeralClient()

    try:
        cliente.delete_collection(nombre_coleccion)
    except Exception:
        pass

    ef = HashingEmbeddingFunction()
    coleccion = cliente.get_or_create_collection(name=nombre_coleccion, embedding_function=ef)

    ids: list[str] = []
    textos: list[str] = []
    metadatos: list[dict[str, Any]] = []

    for doc in documentos:
        roles_doc = [r.lower() for r in doc["roles"]]
        for idx, frag in enumerate(fragmentar_texto(doc["texto"], tamano=tamano, solapamiento=solapamiento)):
            frag_id = f"{doc['id']}#c{idx}"
            ids.append(frag_id)
            textos.append(frag)
            meta: dict[str, Any] = {
                "documento": doc["id"],
                "seccion": doc["seccion"],
                "roles": ", ".join(roles_doc),
            }
            for rol in ROLES_CONOCIDOS:
                meta[f"rol_{rol}"] = rol in roles_doc
            metadatos.append(meta)

    if ids:
        coleccion.add(ids=ids, documents=textos, metadatas=metadatos)

    return coleccion


def _tokenizar(texto: str) -> list[str]:
    return re.findall(r"\w+", texto.lower())


def buscar(
    consulta: str,
    usuario: str | dict[str, Any],
    k: int = 3,
    coleccion: Any = None,
    carpeta_documentos: str | Path = "docs_triage",
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """
    Búsqueda híbrida (vectorial + BM25 con RRF) aplicando pre-filtrado por rol del usuario.
    Devuelve lista de dicts con: documento, fragmento_id, texto, puntaje.
    """
    if coleccion is None:
        coleccion = ingestar(carpeta_documentos)

    where_filter = _filtro_permisos_chroma(usuario)

    # 1. Búsqueda vectorial filtrada por permisos antes de recuperar
    res_vec = coleccion.query(
        query_texts=[consulta],
        n_results=max(k * 2, k),
        where=where_filter,
    )
    vec_ids = res_vec["ids"][0] if res_vec.get("ids") and res_vec["ids"] else []
    vec_docs = res_vec["documents"][0] if res_vec.get("documents") and res_vec["documents"] else []
    vec_metas = res_vec["metadatas"][0] if res_vec.get("metadatas") and res_vec["metadatas"] else []

    # 2. Búsqueda léxica BM25 solo sobre fragmentos autorizados para el rol
    permitidos = coleccion.get(where=where_filter)
    perm_ids = permitidos.get("ids") or []
    perm_docs = permitidos.get("documents") or []
    perm_metas = permitidos.get("metadatas") or []

    lex_ids_ordenados: list[str] = []
    if perm_ids:
        bm25 = BM25Okapi([_tokenizar(t) for t in perm_docs])
        scores_bm25 = bm25.get_scores(_tokenizar(consulta))
        orden = sorted(range(len(scores_bm25)), key=lambda i: scores_bm25[i], reverse=True)
        lex_ids_ordenados = [perm_ids[i] for i in orden[: max(k * 2, k)]]

    # 3. Fusión RRF
    rrf_scores: dict[str, float] = {}
    lookup: dict[str, dict[str, Any]] = {}

    for i, frag_id in enumerate(perm_ids):
        lookup[frag_id] = {
            "documento": (perm_metas[i] or {}).get("documento", "desconocido"),
            "seccion": (perm_metas[i] or {}).get("seccion", ""),
            "fragmento_id": frag_id,
            "texto": perm_docs[i],
        }

    for rank, frag_id in enumerate(vec_ids, start=1):
        if frag_id not in lookup:
            idx_vec = vec_ids.index(frag_id)
            lookup[frag_id] = {
                "documento": (vec_metas[idx_vec] or {}).get("documento", "desconocido"),
                "seccion": (vec_metas[idx_vec] or {}).get("seccion", ""),
                "fragmento_id": frag_id,
                "texto": vec_docs[idx_vec],
            }
        rrf_scores[frag_id] = rrf_scores.get(frag_id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, frag_id in enumerate(lex_ids_ordenados, start=1):
        if frag_id in lookup:
            rrf_scores[frag_id] = rrf_scores.get(frag_id, 0.0) + (1.0 / (rrf_k + rank))

    ordenados = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:k]

    return [
        {
            "documento": lookup[frag_id]["documento"],
            "fragmento_id": frag_id,
            "texto": lookup[frag_id]["texto"],
            "puntaje": round(puntaje, 6),
        }
        for frag_id, puntaje in ordenados
    ]


PROMPT_RAG = """Sos el asistente de triage de siniestros de notebooks de la Mesa de Ayuda IT (Empresa XYZ).
Respondé ÚNICAMENTE basándote en los FRAGMENTOS RECUPERADOS abajo. No inventes políticas ni datos ausentes.
Si la evidencia en los fragmentos es insuficiente, ambigua o contradictoria, elegí ruta "escalar_coordinador" y poné "requiere_aprobacion_humana": true explicando en "motivo_escalamiento" qué falta.

Devolvé ÚNICAMENTE un JSON válido con las claves:
- "ruta": uno de ["reparacion_simple_it", "garantia_marca", "reposicion_baja", "escalar_coordinador"]
- "politica_aplicada": string citando los fragmento_id usados (ej. [politica_reparacion_it#c0])
- "serie_sugerida": string con N/A o código de serie candidato solo si aplica reposición; si no aplica, null
- "requiere_aprobacion_humana": booleano
- "motivo_escalamiento": string si requiere escalamiento/revisión o falta evidencia; si no, null
- "confianza": número decimal entre 0.0 y 1.0

Fragmentos recuperados autorizados:
{contexto_fragmentos}

Datos del caso:
- ID Ticket: {id_ticket}
- Modelo notebook: {modelo_notebook}
- Estado de garantía: {estado_garantia}
- Stock disponible (no reservado): {stock_disponible}
- Stock reservado: {stock_reservado}
- Reporte de siniestro e inspección: {reporte_inspeccion}
"""


def construir_prompt_rag(entrada: Entrada, fragmentos: list[dict[str, Any]]) -> str:
    if not fragmentos:
        bloque_ctx = "[SIN FRAGMENTOS AUTORIZADOS O RECUPERADOS]"
    else:
        lineas = []
        for f in fragmentos:
            lineas.append(
                f"- [{f['fragmento_id']}] (doc: {f['documento']}, puntaje: {f['puntaje']}): {f['texto']}"
            )
        bloque_ctx = "\n".join(lineas)

    return PROMPT_RAG.format(
        contexto_fragmentos=bloque_ctx,
        id_ticket=entrada.id_ticket,
        modelo_notebook=entrada.modelo_notebook,
        estado_garantia=entrada.estado_garantia.value,
        stock_disponible=entrada.stock_disponible,
        stock_reservado=entrada.stock_reservado,
        reporte_inspeccion=entrada.reporte_inspeccion,
    )


def responder(
    entrada: Entrada,
    usuario: str | dict[str, Any] = "soporte",
    k: int = 3,
    coleccion: Any = None,
    carpeta_documentos: str | Path = "docs_triage",
    model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Recibe una Entrada de PE2, recupera contexto híbrido filtrado por permisos,
    invoca el LLM con grounding estricto y devuelve la Salida + fuentes.
    """
    consulta = f"{entrada.modelo_notebook} garantía {entrada.estado_garantia.value} {entrada.reporte_inspeccion}"
    fragmentos = buscar(
        consulta=consulta,
        usuario=usuario,
        k=k,
        coleccion=coleccion,
        carpeta_documentos=carpeta_documentos,
    )

    fuentes = sorted({f["documento"] for f in fragmentos})
    prompt = construir_prompt_rag(entrada, fragmentos)

    # Si no hay fragmentos recuperados, no inventamos: escalamos y pedimos humano
    if not fragmentos:
        salida_sin_evidencia = Salida(
            ruta=RutaOperativa.escalar_coordinador,
            politica_aplicada="Sin evidencia documental autorizada en el contexto recuperado.",
            serie_sugerida=None,
            requiere_aprobacion_humana=True,
            motivo_escalamiento="Evidencia insuficiente en documentos permitidos para el rol.",
            confianza=0.0,
        )
        datos = salida_sin_evidencia.model_dump(mode="json")
        datos["requiere_humano"] = datos["requiere_aprobacion_humana"]
        datos["fuentes"] = []
        datos["fragmentos_usados"] = []
        return datos

    proveedor, cliente, modelo_resuelto = _resolver_config_llm(model_override=model)
    texto, uso = _llamar_llm(proveedor, cliente, prompt, modelo_resuelto)
    costo = _calcular_costo(uso, modelo_resuelto, proveedor=proveedor)

    try:
        salida_obj = Salida.model_validate_json(texto)
    except ValidationError:
        salida_obj = Salida(
            ruta=RutaOperativa.escalar_coordinador,
            politica_aplicada="Respuesta no validó contrato; se aplica contingencia con revisión humana.",
            serie_sugerida=None,
            requiere_aprobacion_humana=True,
            motivo_escalamiento="Salida del modelo inválida o sin evidencia concluyente.",
            confianza=0.2,
        )

    datos = salida_obj.model_dump(mode="json")
    # Regla del criterio: si la confianza es baja (< 0.5) o no hay fuentes, exigir revisión humana
    if datos["confianza"] < 0.5 or not fuentes:
        datos["requiere_aprobacion_humana"] = True
        if not datos.get("motivo_escalamiento"):
            datos["motivo_escalamiento"] = "Evidencia insuficiente o baja confianza en la recuperación."

    datos["requiere_humano"] = datos["requiere_aprobacion_humana"]
    datos["fuentes"] = fuentes
    datos["fragmentos_usados"] = [f["fragmento_id"] for f in fragmentos]
    datos["tokens"] = uso
    datos["costo_usd"] = costo
    return datos