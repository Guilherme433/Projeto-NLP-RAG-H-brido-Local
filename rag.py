import os
import json
import re
import faiss
import ollama
import pymupdf
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline
import os
os.environ["HF_HUB_OFFLINE"] = "1"

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
CHUNK_WORDS = 250
OVERLAP_WORDS = 40


def limpar_texto(texto: str) -> str:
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
        if len(bloco.split()) >= 20:
            chunks.append(bloco)
        if i + chunk_size >= len(palavras):
            break
    return chunks


class RAGEngine:
    def __init__(self):
        print("A carregar índice FAISS e chunks...")
        self.index = faiss.read_index(INDEX_FILE)
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        print("A carregar modelos auxiliares em CPU (Embeddings, Reranker, NLI)...")
        self.embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
        self.reranker = CrossEncoder(RERANK_MODEL, device="cpu")
        self.nli = pipeline("text-classification", model=NLI_MODEL, device=-1)
        print("Motor RAG pronto!\n")

    def criar_indice_temporario(self, caminhos_pdfs: list):
        chunks_temp = []
        chunk_id = 0

        for caminho in caminhos_pdfs:
            nome_ficheiro = os.path.basename(caminho)
            doc = pymupdf.open(caminho)
            for num_pagina, pagina in enumerate(doc, start=1):
                texto = limpar_texto(pagina.get_text("text"))
                if not texto:
                    continue
                for bloco in dividir_em_chunks(texto):
                    chunks_temp.append({
                        "id": chunk_id,
                        "ficheiro": nome_ficheiro,
                        "pagina": num_pagina,
                        "texto": bloco
                    })
                    chunk_id += 1
            doc.close()

        if not chunks_temp:
            return None, []

        textos = [f"passage: {c['texto']}" for c in chunks_temp]
        embeddings = self.embedder.encode(
            textos,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        index_temp = faiss.IndexFlatIP(embeddings.shape[1])
        index_temp.add(embeddings)
        return index_temp, chunks_temp

    def pesquisar(
        self,
        pergunta: str,
        top_k_faiss: int = 6,
        top_k_final: int = 3,
        index_custom=None,
        chunks_custom=None
    ):
        index_alvo = index_custom if index_custom is not None else self.index
        chunks_alvo = chunks_custom if chunks_custom is not None else self.chunks

        q_vec = self.embedder.encode(
            [f"query: {pergunta}"],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        k = min(top_k_faiss, len(chunks_alvo))
        _, indices = index_alvo.search(q_vec, k)
        candidatos = [dict(chunks_alvo[i]) for i in indices[0] if i != -1]

        pares = [(pergunta, c["texto"]) for c in candidatos]
        scores = self.reranker.predict(pares)

        for c, s in zip(candidatos, scores):
            c["score_rerank"] = float(s)

        candidatos.sort(key=lambda x: x["score_rerank"], reverse=True)
        return candidatos[:top_k_final]

    def gerar_resposta(self, pergunta: str, fontes: list) -> str:
        contexto_str = ""
        for idx, f in enumerate(fontes, start=1):
            contexto_str += (
                f"[Fonte {idx}] ({f['ficheiro']}, Pág. {f['pagina']}):\n"
                f"{f['texto']}\n\n"
            )

        prompt_sistema = (
            "És um assistente rigoroso de análise documental em Português de Portugal. "
            "Responde à pergunta usando EXCLUSIVAMENTE as fontes fornecidas abaixo.\n"
            "Regras obrigatórias:\n"
            "1. No final de CADA frase factual, inclui a citação exata no formato [Fonte X].\n"
            "2. Não inventes informação nem uses conhecimento externo.\n"
            "3. Se as fontes não tiverem informação suficiente para responder, diz exatamente: "
            "'Não encontrei informação suficiente nos documentos fornecidos.'"
        )

        prompt_utilizador = f"FONTES:\n{contexto_str}\nPERGUNTA: {pergunta}"

        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": prompt_utilizador},
            ],
            options={"temperature": 0, "num_ctx": 2048},
            keep_alive="30m"
        )
        return resp["message"]["content"].strip()

    def verificar_factos(self, resposta: str, fontes: list) -> list:
        frases = [
            f.strip()
            for f in re.split(r"(?<!Pág)(?<!pág)(?<!Art)(?<!art)(?<=[.!?])\s+(?![^\[]*\])", resposta)
            if f.strip()
        ]
        verificacoes = []

        for frase in frases:
            citacoes = re.findall(r"\[Fonte\s*(\d+)[^\]]*\]", frase)
            if not citacoes:
                verificacoes.append({
                    "frase": frase,
                    "fonte_id": None,
                    "estado": "sem_citacao",
                    "confianca": 0.0
                })
                continue

            num_fonte = int(citacoes[0])
            if 1 <= num_fonte <= len(fontes):
                premissa = fontes[num_fonte - 1]["texto"]
                hipotese = re.sub(r"\[Fonte\s*\d+[^\]]*\]", "", frase).strip()

                res = self.nli({"text": premissa, "text_pair": hipotese})
                label = res["label"].lower()
                score = float(res["score"])

                verificacoes.append({
                    "frase": frase,
                    "fonte_id": num_fonte,
                    "estado": label,
                    "confianca": score
                })
            else:
                verificacoes.append({
                    "frase": frase,
                    "fonte_id": num_fonte,
                    "estado": "fonte_invalida",
                    "confianca": 0.0
                })

        return verificacoes

    def perguntar(self, pergunta: str, index_custom=None, chunks_custom=None):
        fontes = self.pesquisar(
            pergunta,
            index_custom=index_custom,
            chunks_custom=chunks_custom
        )
        resposta = self.gerar_resposta(pergunta, fontes)
        verificacoes = self.verificar_factos(resposta, fontes)
        return {
            "resposta": resposta,
            "fontes": fontes,
            "verificacoes": verificacoes
        }