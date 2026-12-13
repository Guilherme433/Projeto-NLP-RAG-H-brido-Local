import ollama
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline

print("1. A testar LLM local (Ollama na GPU)...")
resp = ollama.chat(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": "Diz apenas 'OK' se estiveres operacional."}],
    options={"temperature": 0}
)
print("   -> Resposta LLM:", resp["message"]["content"])

print("2. A carregar modelo de Embeddings (CPU)...")
embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
vec = embedder.encode("Teste de frase em português.")
print(f"   -> Embedding gerado com sucesso (dimensão: {len(vec)})")

print("3. A carregar modelo Reranker (CPU)...")
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
score = reranker.predict([("O que é CLN?", "CLN significa Computação da Linguagem Natural.")])
print(f"   -> Score do Reranker: {score[0]:.4f}")

print("4. A carregar modelo Verificador NLI (CPU)...")
nli = pipeline("text-classification", model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", device=-1)
res = nli({"text": "O prazo de entrega é 11 de dezembro.", "text_pair": "O trabalho entrega-se dia 11 de dezembro."})
print("   -> Resultado NLI:", res)

print("\nSUCESSO: Todos os modelos estão prontos e a correr localmente!")