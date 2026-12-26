"""Cliente real de Anthropic (Claude)."""

from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic, omit

from base import BaseLLMClient
from config import settings
from schemas import ChatMessage, ModelConfig, ModelResponse


class AnthropicClient(BaseLLMClient):
    provider = "anthropic"

    def __init__(self):
        # AsyncAnthropic es la versión asíncrona del SDK (la que se usa con await)
        self.client = AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=30,  # segundos sin recibir nada antes de cortar
            max_retries=0,  # los reintentos los hace AsyncLLMManager
        )
        self.model = settings.anthropic_model

    def _parametros(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        """Lo que se manda igual en generate() y en stream()."""
        # Anthropic recibe el mensaje "system" aparte, no dentro de la lista
        system = " ".join(m.content for m in messages if m.role == "system")
        return {
            "model": self.model,
            "system": system or omit,  # omit: "no mandes este parámetro" si no hay system
            "messages": [m.model_dump() for m in messages if m.role != "system"],
            "max_tokens": config.max_tokens,  # en Anthropic es obligatorio
            # Ojo: la API actual de Anthropic ya no acepta temperature, por eso no la mandamos
        }

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        resp = await self.client.messages.create(**self._parametros(messages, config))
        # content es una lista de bloques: el modelo puede "pensar" antes de responder,
        # y entonces el primer bloque no es texto. Por eso juntamos solo los de texto.
        texto = "".join(b.text for b in resp.content if b.type == "text")
        return ModelResponse(provider=self.provider, content=texto)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        async with self.client.messages.stream(
            **self._parametros(messages, config)
        ) as respuesta:
            async for pedazo in respuesta.text_stream:
                yield pedazo
