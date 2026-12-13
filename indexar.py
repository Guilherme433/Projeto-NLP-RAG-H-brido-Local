import os
import json
import re
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = "docs"
INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
MODEL_NAME = "intfloat/multilingual-e5-small"

CHUNK_WORDS = 250
OVERLAP_WORDS = 40


def limpar_texto(texto: str) -> str:
    # Junta quebras de linha no meio de frases e remove espaços duplicados
    texto = re.sub(r"-\n", "", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def dividir_em_chunks(texto: str, chunk_size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS):
    palavras = texto.split()
    if not palavras:
        return []
    chunks = []
    passo = chunk_size - overlap
    for i in range(0, len(palavras), passo):
        bloco = " ".join(palavras[i : i + chunk_size])
        if len(bloco.split()) >= 20:  # Ignora fragmentos demasiado curtos (ex.: cabeçalhos isolados)
            chunks.append(bloco)
        if i + chunk_size >= len(palavras):
            break
    return chunks


def extrair_chunks_pdfs(pasta_docs: str):
    todos_chunks = []
    ficheiros = [f for f in os.listdir(pasta_docs) if f.lower().endswith(".pdf")]

    if not ficheiros:
        raise FileNotFoundError(f"Nenhum ficheiro PDF encontrado na pasta '{pasta_docs}'.")

    chunk_id = 0
    for nome_ficheiro in ficheiros:
        caminho = os.path.join(pasta_docs, nome_ficheiro)
        doc = fitz.open(caminho)
        print(f"A processar: {nome_ficheiro} ({len(doc)} páginas)...")

        for num_pagina, pagina in enumerate(doc, start=1):
            texto = limpar_texto(pagina.get_text("text"))
            if not texto:
                continue

            for bloco in dividir_em_chunks(texto):
                todos_chunks.append({
                    "id": chunk_id,
                    "ficheiro": nome_ficheiro,
                    "pagina": num_pagina,
                    "texto": bloco
                })
                chunk_id += 1
        doc.close()

    return todos_chunks


def main():
    print("1. A extrair texto e criar chunks dos PDFs...")
    chunks = extrair_chunks_pdfs(DOCS_DIR)
    print(f"   -> Total de chunks gerados: {len(chunks)}")

    if not chunks:
        print("ERRO: Não foi possível extrair texto. Verifica se os PDFs não são apenas imagens digitalizadas.")
        return

    print(f"2. A carregar modelo de embeddings ({MODEL_NAME}) em CPU...")
    embedder = SentenceTransformer(MODEL_NAME, device="cpu")

    print("3. A gerar embeddings (com prefixo 'passage: ')...")
    textos_para_indexar = [f"passage: {c['texto']}" for c in chunks]
    embeddings = embedder.encode(
        textos_para_indexar,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    ).astype("float32")

    print("4. A construir e guardar índice FAISS e metadados...")
    dimensao = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimensao)
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"\nSUCESSO! Criados '{INDEX_FILE}' ({index.ntotal} vetores) e '{CHUNKS_FILE}'.")


if __name__ == "__main__":
    main()