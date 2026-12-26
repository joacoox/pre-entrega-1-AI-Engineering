"""Cliente real de OpenAI."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI, omit

from base import BaseLLMClient
from config import settings
from schemas import ChatMessage, ModelConfig, ModelResponse


class OpenAIClient(BaseLLMClient):
    provider = "openai"

    def __init__(self):
        # AsyncOpenAI es la versión asíncrona del SDK (la que se usa con await)
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=30,  # segundos sin recibir nada antes de cortar
            max_retries=0,  # los reintentos los hace AsyncLLMManager
        )
        self.model = settings.openai_model

    def _parametros(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        """Lo que se manda igual en generate() y en stream()."""
        return {
            "model": self.model,
            # OpenAI acepta el mensaje "system" dentro de la lista
            "messages": [m.model_dump() for m in messages],
            # max_completion_tokens es el nombre nuevo de max_tokens en OpenAI
            "max_completion_tokens": config.max_tokens,
            # omit: "no mandes este parámetro"
            "temperature": omit if config.temperature is None else config.temperature,
        }

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        resp = await self.client.chat.completions.create(
            **self._parametros(messages, config)
        )
        texto = resp.choices[0].message.content or ""  # puede venir None
        return ModelResponse(provider=self.provider, content=texto)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        respuesta = await self.client.chat.completions.create(
            **self._parametros(messages, config), stream=True
        )
        async with respuesta:  # cierra la conexión al terminar
            async for evento in respuesta:
                # algunos eventos no traen texto (por ejemplo, el último)
                if evento.choices and evento.choices[0].delta.content:
                    yield evento.choices[0].delta.content
