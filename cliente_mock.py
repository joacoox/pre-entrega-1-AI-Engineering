"""Cliente FALSO: no llama a ninguna API. Sirve para practicar sin internet y sin gastar."""

import asyncio
from collections.abc import AsyncIterator

from base import BaseLLMClient
from schemas import ChatMessage, ModelConfig, ModelResponse

RESPUESTA = "La entropía mide el desorden de un sistema. Cuanto más desordenado está, mayor es su entropía."


class MockClient(BaseLLMClient):
    provider = "mock"

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        await asyncio.sleep(0.5)  # simulamos que esperamos a la red
        return ModelResponse(provider=self.provider, content=RESPUESTA)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        for palabra in RESPUESTA.split():
            await asyncio.sleep(0.1)
            yield palabra + " "  # yield: entrega un pedacito y sigue con el próximo
