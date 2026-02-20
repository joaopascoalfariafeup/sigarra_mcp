#!/usr/bin/env python3
"""
Cliente MCP + Claude para perguntas em linguagem natural sobre o SIGARRA.

Uso:
    # Pergunta directa na linha de comandos:
    python client.py "Quando terminam as aulas do 1.º semestre?"

    # Modo interactivo:
    python client.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

load_dotenv()

API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-6"          # pode trocar por claude-opus-4-6
SERVER_SCRIPT = Path(__file__).parent / "server.py"

SYSTEM_PROMPT = """\
És um assistente especializado no SIGARRA da Universidade do Porto, \
com foco na FEUP (Faculdade de Engenharia da Universidade do Porto).

Responde sempre em português europeu, de forma clara e directa.

Quando te perguntarem sobre o calendário escolar, usa as ferramentas \
disponíveis para obter informações actualizadas do SIGARRA — nunca \
inventes datas ou períodos.

Se precisares de saber a data actual para contextualizar a resposta, \
usa a ferramenta get_current_date antes de responder.\
"""


# ---------------------------------------------------------------------------
# Lógica principal
# ---------------------------------------------------------------------------

async def ask(question: str, verbose: bool = True) -> str:
    """
    Envia uma pergunta em linguagem natural ao Claude, que usa o servidor
    MCP do SIGARRA para obter os dados necessários.

    Retorna a resposta final do modelo.
    """
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Listar ferramentas disponíveis e convertê-las para o formato Anthropic
            tools_result = await session.list_tools()
            anthropic_tools = [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema,
                }
                for tool in tools_result.tools
            ]

            if verbose:
                names = [t["name"] for t in anthropic_tools]
                print(f"  [MCP] Ferramentas disponíveis: {names}")

            client = anthropic.Anthropic(api_key=API_KEY)
            messages: list[dict] = [{"role": "user", "content": question}]

            # Loop de raciocínio com uso de ferramentas (agentic loop)
            while True:
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=4096,
                    system=SYSTEM_PROMPT,
                    tools=anthropic_tools,
                    messages=messages,
                )

                tool_uses = [b for b in response.content if b.type == "tool_use"]
                text_blocks = [b for b in response.content if b.type == "text"]

                # Sem chamadas a ferramentas → resposta final
                if not tool_uses:
                    return "\n".join(b.text for b in text_blocks)

                # Registar chamadas de ferramentas na conversa
                messages.append({"role": "assistant", "content": response.content})

                # Executar cada ferramenta via MCP e recolher resultados
                tool_results = []
                for tu in tool_uses:
                    if verbose:
                        args_str = (
                            json.dumps(tu.input, ensure_ascii=False)
                            if tu.input
                            else "{}"
                        )
                        print(f"  [MCP] Ferramenta: {tu.name}({args_str})")

                    mcp_result = await session.call_tool(
                        tu.name, arguments=tu.input or {}
                    )
                    content = (
                        mcp_result.content[0].text
                        if mcp_result.content
                        else "(sem resultado)"
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu.id,
                            "content": content,
                        }
                    )

                messages.append({"role": "user", "content": tool_results})

                # Se o modelo já terminou após usar ferramentas, sair do loop
                if response.stop_reason == "end_turn":
                    # Pedir ao modelo que formule a resposta final
                    continue  # o próximo ciclo terá stop_reason sem tool_use


def _banner() -> None:
    print("=" * 60)
    print("  Assistente SIGARRA — Calendário Escolar da FEUP")
    print("  Modelo:", MODEL)
    print("=" * 60)


async def interactive_mode() -> None:
    """Modo de conversa interactiva em loop."""
    _banner()
    print("Escreva a sua pergunta ou 'sair' para terminar.\n")

    while True:
        try:
            question = input("Pergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nA terminar…")
            break

        if not question:
            continue
        if question.lower() in {"sair", "exit", "quit"}:
            break

        print()
        answer = await ask(question)
        print("\nResposta:")
        print(answer)
        print()


async def single_question_mode(question: str) -> None:
    """Modo de pergunta única passada na linha de comandos."""
    _banner()
    print(f"\nPergunta: {question}\n")
    answer = await ask(question)
    print("Resposta:")
    print(answer)


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

def main() -> None:
    if not API_KEY:
        print(
            "Erro: a variável ANTHROPIC_API_KEY não está definida.\n"
            "Crie um ficheiro .env com:  ANTHROPIC_API_KEY=sk-ant-…"
        )
        sys.exit(1)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        asyncio.run(single_question_mode(question))
    else:
        asyncio.run(interactive_mode())


if __name__ == "__main__":
    main()
