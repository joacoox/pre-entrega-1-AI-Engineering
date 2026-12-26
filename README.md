# Pre-entrega 1: cliente de LLM robusto y asíncrono

Un cliente en Python 3.12 que habla con OpenAI o con Anthropic a través de la misma interfaz. Es asíncrono, tiene streaming, valida los datos con Pydantic y maneja los errores sin que se caiga el programa.

## Cómo ejecutarlo

Hace falta Python 3.12. Los comandos son para Windows (PowerShell).

1. Crear y activar el entorno virtual:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   En Mac o Linux: `python3.12 -m venv .venv` y `source .venv/bin/activate`.

2. Instalar las dependencias:

   ```powershell
   pip install -r requirements.txt
   ```

3. Crear el `.env` a partir del ejemplo y completarlo:

   ```powershell
   copy .env.example .env
   ```

4. Ejecutar:

   ```powershell
   python main.py
   ```

`main.py` pregunta "¿Qué es la entropía?" dos veces: primero en modo normal y después en streaming. Con `LLM_PROVIDER=mock` funciona sin clave y sin internet.

## Variables de entorno

| Variable | Para qué sirve | ¿Obligatoria? |
|---|---|---|
| `LLM_PROVIDER` | Proveedor: `openai`, `anthropic` o `mock` | No (por defecto, `mock`) |
| `OPENAI_API_KEY` | Clave de OpenAI | Solo con `openai` |
| `OPENAI_MODEL` | Modelo de OpenAI | No (por defecto, `gpt-6-luna`) |
| `ANTHROPIC_API_KEY` | Clave de Anthropic | Solo con `anthropic` |
| `ANTHROPIC_MODEL` | Modelo de Anthropic | No (por defecto, `claude-haiku-5-5`) |

## Archivos

| Archivo | Qué tiene |
|---|---|
| `schemas.py` | `ChatMessage`, `ModelConfig` y `ModelResponse` (Pydantic) |
| `config.py` | Lee las variables del `.env` |
| `base.py` | `BaseLLMClient`, la clase abstracta con `generate()` y `stream()` |
| `cliente_openai.py` | `OpenAIClient`, con `AsyncOpenAI` |
| `cliente_anthropic.py` | `AnthropicClient`, con `AsyncAnthropic` |
| `cliente_mock.py` | `MockClient`, un cliente falso para probar sin gastar |
| `fabrica.py` | `AsyncLLMManager`, que elige el cliente y maneja los errores |
| `main.py` | Script de prueba |

## Manejo de errores

- **Errores temporales** (límite de tasa, red, timeout, error 5xx del servidor): hasta 3 intentos, con esperas de 2 y 4 segundos.
- **Errores sin arreglo** (por ejemplo, una clave inválida): no se reintenta.
- En los dos casos el programa sigue. `generate()` devuelve un `ModelResponse` con el campo `error`, y `stream()` entrega el mensaje de error como último fragmento.
- Si el streaming se corta después de haber entregado texto, no se reintenta, para no repetir lo que ya se mostró.

## Sobre `temperature`

`ModelConfig` la valida entre 0 y 2, pero es opcional. La versión actual de la API de Anthropic no la acepta, así que `AnthropicClient` no la envía. `OpenAIClient` la envía solo si se define.
