"""AsyncLLMManager: elige el cliente según el .env y maneja los errores.

  1. Lee LLM_PROVIDER y crea el cliente que corresponde (patrón Factory).
  2. Ante errores temporales (límite de tasa, red, timeout, servidor caído),
     espera y reintenta. Cada espera es el doble de la anterior.
  3. Si el error no tiene arreglo (por ejemplo, una key inválida), devuelve
     un mensaje controlado: el programa no se cae.
"""

import asyncio
from collections.abc import AsyncIterator

import anthropic
import httpx2  # la librería de red que usan los dos SDK por dentro
import openai

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import settings
from schemas import ChatMessage, ModelConfig, ModelResponse

# Errores "temporales", en los que vale la pena esperar y volver a intentar
ERRORES_TEMPORALES = (
    openai.RateLimitError,  # 429: demasiados pedidos
    openai.APIConnectionError,  # sin red (incluye el timeout del SDK)
    openai.InternalServerError,  # 5xx: falló el servidor
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
    httpx2.TransportError,  # la conexión se cortó en medio del streaming
    TimeoutError,  # nuestro propio timeout
)

# Cualquier otro error de los SDK: key inválida, modelo que no existe, etc.
ERRORES_DEL_PROVEEDOR = (openai.APIError, anthropic.APIError)


def crear_cliente(proveedor: str) -> BaseLLMClient:
    """Devuelve el cliente que corresponde al proveedor."""
    if proveedor == "openai":
        if not settings.openai_api_key:
            raise ValueError("Falta OPENAI_API_KEY en el .env")
        return OpenAIClient()

    if proveedor == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("Falta ANTHROPIC_API_KEY en el .env")
        return AnthropicClient()

    if proveedor == "mock":
        return MockClient()

    raise ValueError(
        f"Proveedor desconocido: {proveedor}. Usá openai, anthropic o mock"
    )


def describir_error(error: Exception) -> str:
    """Un mensaje corto y claro para mostrarle al usuario."""
    if isinstance(error, (openai.RateLimitError, anthropic.RateLimitError)):
        return "Límite de tasa o de cuota alcanzado. Probá de nuevo más tarde."
    if isinstance(error, (openai.AuthenticationError, anthropic.AuthenticationError)):
        return "API key inválida. Revisá el .env."
    if isinstance(error, (openai.InternalServerError, anthropic.InternalServerError)):
        return "El servidor del proveedor falló. Probá de nuevo más tarde."
    if isinstance(error, ERRORES_TEMPORALES):  # lo que queda es de red o timeout
        return "No se pudo conectar con el proveedor, o tardó demasiado."
    return f"Error del proveedor ({type(error).__name__}): {error}"


class AsyncLLMManager:
    """Lo único que usa main.py: por fuera es igual para todos los proveedores."""

    def __init__(self, proveedor: str | None = None, intentos: int = 3):
        # Si no le pasan un proveedor, usa LLM_PROVIDER del .env
        self.cliente = crear_cliente(proveedor or settings.llm_provider)
        self.intentos = intentos

    async def _esperar(self, intento: int, error: Exception) -> None:
        """Avisa y espera 2, 4, 8... segundos (backoff exponencial)."""
        print(
            f"⚠️  Error temporal ({type(error).__name__}). Intento {intento} de {self.intentos}"
        )
        await asyncio.sleep(2**intento)

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Respuesta completa. Si falla, devuelve un ModelResponse con el campo error."""
        for intento in range(1, self.intentos + 1):
            try:
                async with asyncio.timeout(30):  # si tarda más de 30 s, cortamos
                    respuesta = await self.cliente.generate(messages, config)
                if not respuesta.content:
                    respuesta.error = "El modelo no devolvió texto. Probá con más max_tokens."
                return respuesta

            except ERRORES_TEMPORALES as error:
                if intento == self.intentos:  # era el último intento
                    return self._respuesta_con_error(error)
                await self._esperar(intento, error)

            except ERRORES_DEL_PROVEEDOR as error:  # reintentar no sirve
                return self._respuesta_con_error(error)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Respuesta de a pedacitos. Si falla, el último pedacito es el mensaje de error."""
        for intento in range(1, self.intentos + 1):
            empezo = False  # ¿ya entregamos algo de texto?
            try:
                async for pedazo in self.cliente.stream(messages, config):
                    empezo = True
                    yield pedazo
                if not empezo:
                    yield "❌ El modelo no devolvió texto. Probá con más max_tokens."
                return

            except ERRORES_TEMPORALES as error:
                # Si ya entregamos texto no reintentamos: se vería repetido
                if empezo or intento == self.intentos:
                    yield f"\n❌ {describir_error(error)}"
                    return
                await self._esperar(intento, error)

            except ERRORES_DEL_PROVEEDOR as error:
                yield f"\n❌ {describir_error(error)}"
                return

    def _respuesta_con_error(self, error: Exception) -> ModelResponse:
        return ModelResponse(
            provider=self.cliente.provider, error=describir_error(error)
        )
