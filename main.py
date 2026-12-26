"""Punto de entrada: pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr:  python main.py
Cambiá LLM_PROVIDER en el .env (openai | anthropic | mock) y volvé a correr: este archivo no cambia.
"""

import asyncio

from fabrica import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def main():
    try:
        manager = AsyncLLMManager()  # lee LLM_PROVIDER del .env
    except ValueError as error:  # por ejemplo: falta la API key
        print(f"❌ {error}")
        return

    mensajes = [
        ChatMessage(
            role="system",
            content="Sos un profesor de física. Respondé en dos oraciones.",
        ),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(max_tokens=1000)  # sin temperature: cada modelo usa su valor por defecto

    # 1) Modo normal: esperamos la respuesta completa
    print("--- Modo normal ---")
    respuesta = await manager.generate(mensajes, config)
    if respuesta.error:
        print(f"❌ {respuesta.error}")
    else:
        print(f"[{respuesta.provider}] {respuesta.content}")

    # 2) Modo streaming: mostramos cada pedacito apenas llega
    print("\n--- Modo streaming ---")
    async for pedazo in manager.stream(mensajes, config):
        print(pedazo, end="", flush=True)  # end="": no salta de línea; flush: muestra ya
    print()


if __name__ == "__main__":
    asyncio.run(main())  # arranca el event loop y ejecuta main()
