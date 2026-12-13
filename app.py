import gradio as gr
from rag import RAGEngine

motor = RAGEngine()

MAPA_ESTADOS = {
    "entailment": "SUPORTADO",
    "neutral": "NEUTRO / EXTRAPOLACAO",
    "contradiction": "CONTRADICAO",
    "sem_citacao": "SEM CITACAO",
    "fonte_invalida": "FONTE INVALIDA"
}


def formatar_resultado(resultado):
    resposta = resultado["resposta"]

    tabela_nli = []
    for v in resultado["verificacoes"]:
        estado = MAPA_ESTADOS.get(v["estado"], v["estado"])
        fonte_str = f"Fonte {v['fonte_id']}" if v["fonte_id"] else "-"
        tabela_nli.append([
            v["frase"],
            estado,
            f"{v['confianca']:.0%}",
            fonte_str
        ])

    fontes_md = ""
    for i, f in enumerate(resultado["fontes"], start=1):
        fontes_md += (
            f"### [Fonte {i}] {f['ficheiro']} (Pág. {f['pagina']}) — Rerank: {f['score_rerank']:.2f}\n\n"
            f"{f['texto']}\n\n---\n\n"
        )

    return resposta, tabela_nli, fontes_md


def processar_permanente(pergunta):
    if not pergunta or not pergunta.strip():
        return "", [], ""
    resultado = motor.perguntar(pergunta.strip())
    return formatar_resultado(resultado)


def carregar_pdfs_temporarios(ficheiros):
    if not ficheiros:
        return None, "Nenhum ficheiro PDF selecionado."

    caminhos = [f if isinstance(f, str) else f.name for f in ficheiros]
    index_temp, chunks_temp = motor.criar_indice_temporario(caminhos)

    if index_temp is None:
        return None, "Não foi possível extrair texto dos PDFs enviados."

    estado = {"index": index_temp, "chunks": chunks_temp}
    msg = f"Sessão pronta: {len(caminhos)} ficheiro(s) indexado(s) em RAM ({len(chunks_temp)} blocos)."
    return estado, msg


def limpar_sessao():
    return None, None, "Sessão limpa. Nenhum documento temporário carregado.", "", [], ""


def processar_temporario(pergunta, estado):
    if not pergunta or not pergunta.strip():
        return "", [], ""
    if estado is None:
        return "Carrega e indexa pelo menos um PDF antes de fazer perguntas.", [], ""
    resultado = motor.perguntar(
        pergunta.strip(),
        index_custom=estado["index"],
        chunks_custom=estado["chunks"]
    )
    return formatar_resultado(resultado)


with gr.Blocks(title="Sistema RAG Local com Verificação NLI") as demo:
    gr.Markdown("# Sistema RAG Local com Verificação de Factos (NLI)")
    gr.Markdown("Arquitetura híbrida offline: base institucional permanente e análise temporária de PDFs em RAM.")

    estado_temp = gr.State(value=None)

    with gr.Tabs():
        with gr.Tab("Regulamentos UBI (Base Permanente)"):
            with gr.Row():
                pergunta_perm = gr.Textbox(
                    label="Pergunta",
                    placeholder="Ex.: Qual é o prazo para pedir a revisão de uma prova de avaliação?",
                    scale=4
                )
                botao_perm = gr.Button("Pesquisar", variant="primary", scale=1)

            resposta_perm = gr.Textbox(
                label="Resposta do LLM (Qwen 2.5 7B)",
                lines=5,
                interactive=False
            )

            tabela_perm = gr.Dataframe(
                headers=["Frase", "Estado NLI", "Confiança", "Fonte Citada"],
                column_widths=["55%", "20%", "12%", "13%"],
                label="Verificação de Factos (mDeBERTa-v3 NLI)",
                wrap=True,
                interactive=False
            )

            with gr.Accordion("Fontes Recuperadas (Excertos Originais)", open=True):
                fontes_perm = gr.Markdown()

            botao_perm.click(
                fn=processar_permanente,
                inputs=pergunta_perm,
                outputs=[resposta_perm, tabela_perm, fontes_perm]
            )
            pergunta_perm.submit(
                fn=processar_permanente,
                inputs=pergunta_perm,
                outputs=[resposta_perm, tabela_perm, fontes_perm]
            )

        with gr.Tab("Análise Temporária de PDFs (Sessão)"):
            with gr.Row():
                upload_pdfs = gr.File(
                    label="Carregar PDFs Temporários",
                    file_count="multiple",
                    file_types=[".pdf"],
                    scale=3
                )
                with gr.Column(scale=1):
                    botao_indexar = gr.Button("Indexar na Sessão", variant="primary")
                    botao_limpar = gr.Button("Limpar Sessão")

            estado_texto = gr.Textbox(
                label="Estado da Sessão Temporária",
                value="Nenhum documento temporário carregado.",
                interactive=False
            )

            with gr.Row():
                pergunta_temp = gr.Textbox(
                    label="Pergunta sobre os PDFs carregados",
                    placeholder="Faz uma pergunta sobre os documentos desta sessão...",
                    scale=4
                )
                botao_temp = gr.Button("Pesquisar", variant="primary", scale=1)

            resposta_temp = gr.Textbox(
                label="Resposta do LLM (Qwen 2.5 7B)",
                lines=5,
                interactive=False
            )

            tabela_temp = gr.Dataframe(
                headers=["Frase", "Estado NLI", "Confiança", "Fonte Citada"],
                column_widths=["55%", "20%", "12%", "13%"],
                label="Verificação de Factos (mDeBERTa-v3 NLI)",
                wrap=True,
                interactive=False
            )

            with gr.Accordion("Fontes Recuperadas (Excertos Originais)", open=True):
                fontes_temp = gr.Markdown()

            botao_indexar.click(
                fn=carregar_pdfs_temporarios,
                inputs=upload_pdfs,
                outputs=[estado_temp, estado_texto]
            )
            botao_limpar.click(
                fn=limpar_sessao,
                inputs=None,
                outputs=[estado_temp, upload_pdfs, estado_texto, resposta_temp, tabela_temp, fontes_temp]
            )
            botao_temp.click(
                fn=processar_temporario,
                inputs=[pergunta_temp, estado_temp],
                outputs=[resposta_temp, tabela_temp, fontes_temp]
            )
            pergunta_temp.submit(
                fn=processar_temporario,
                inputs=[pergunta_temp, estado_temp],
                outputs=[resposta_temp, tabela_temp, fontes_temp]
            )

if __name__ == "__main__":
    demo.launch(inbrowser=True)