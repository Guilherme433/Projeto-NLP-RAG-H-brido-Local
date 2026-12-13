Sistema RAG Híbrido Local com Verificação NLI

Sistema de Retrieval-Augmented Generation (RAG) 100% local e offline, com verificação automática de fidelidade frase a frase através de Inferência em Linguagem Natural (NLI) e interface web em Gradio.

Estrutura dos Ficheiros

indexar.py — Extrai texto dos PDFs colocados na pasta docs/, gera os embeddings e guarda o índice permanente (index.faiss e chunks.json).

rag.py — Motor RAG (pesquisa FAISS, reordenação com Cross-Encoder, geração via Ollama, verificação NLI e indexação temporária em RAM).

app.py — Interface web local em Gradio com dois separadores (Base Permanente e Sessão Temporária).

Pré-requisitos

Python 3.10 ou superior.

Ollama instalado localmente (https://ollama.com).

Descarregar o modelo gerador (requer ligação à Internet apenas na instalação inicial):

ollama pull qwen2.5:7b


Instalar as dependências Python:

pip install pymupdf faiss-cpu sentence-transformers transformers torch ollama gradio


Como Executar

Colocar os ficheiros PDF da base permanente (ex.: Regulamento Académico da UBI) numa pasta chamada docs/ na raiz do projeto.

Criar o índice vetorial permanente:

python indexar.py


Iniciar a interface web:

python app.py


Aceder no browser ao endereço local indicado no terminal (por defeito http://127.0.0.1:7860).

Nota sobre Operação Offline

Na primeira execução, os modelos auxiliares (intfloat/multilingual-e5-small, cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 e MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) são descarregados para a cache local do Hugging Face. Com a variável HF_HUB_OFFLINE=1 definida no topo de rag.py e o Ollama a correr em localhost, o sistema opera posteriormente sem qualquer ligação à Internet.
