"""El "contrato" que tienen que cumplir todos los clientes (como una interface en TS)."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig, ModelResponse


class BaseLLMClient(ABC):
    """Todo cliente de LLM tiene que tener estos dos métodos."""

    provider: str  # nombre del proveedor: "openai", "anthropic" o "mock"

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Devuelve la respuesta completa de una vez."""

    @abstractmethod
    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve la respuesta de a pedacitos (streaming)."""
        yield ""  # nunca se ejecuta: con un yield, Python sabe que es un generador asíncrono
