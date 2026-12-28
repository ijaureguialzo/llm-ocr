# Proposal

## Why

Hoy el programa solo consulta LM Studio (`LLM_BASE_URL`) y lista sus modelos al arrancar. El usuario quiere disponer también de Ollama y Splash como fuentes de modelos, probando los proveedores en orden **LM Studio → Ollama → Splash**, y poder elegir cualquier modelo disponible en cualquier proveedor.

## What Changes

- Nueva consulta de tres proveedores al arrancar (mismo timeout de 5s por proveedor):
  - **LM Studio**: `GET {LLM_BASE_URL}/api/v1/models`, filtra `type == "llm"` **y** `capabilities.vision`; modelo cargado = clave con instancias cargadas (`loaded_instances`).
  - **Ollama**: `GET {OLLAMA_BASE_URL}/api/tags`, filtra `capabilities` que contienen `completion` **y** `vision`; modelo cargado = modelo de `GET {OLLAMA_BASE_URL}/api/ps` que exista en la lista.
  - **Splash**: `GET {SPLASH_BASE_URL}/v1/models` (formato OpenAI-compatible), filtra `vision == true`; sin noción de modelo cargado.
- Configuración vía variables de entorno para los tres proveedores (`LLM_BASE_URL`, `OLLAMA_BASE_URL`, `SPLASH_BASE_URL`), con los defaults `http://localhost:1234/v1`, `http://127.0.0.1:11434/v1` y `http://127.0.0.1:8000/v1` respectivamente. `env-example` se actualiza.
- Selector interactivo rediseñado: **lista agrupada por proveedor** (LM Studio → Ollama → Splash), numeración continua 1..N, modelo cargado marcado en su sección y listado al principio de ella. Un proveedor caído o sin modelos válidos muestra su sección con lista vacía y mensaje `no disponible`.
- Enter vacío (interactivo y no interactivo) = primer modelo cargado (LM Studio → Ollama), o el primer modelo de la lista si ninguno está cargado.
- Si ningún proveedor responde o ninguno tiene modelos válidos: el programa **termina con error** (mensaje y código distinto de 0).
- El chat completions usa la base URL del proveedor elegido (los tres son compatibles con OpenAI); el endpoint de cancelación (`/cancel`) solo aplica a LM Studio.
- **BREAKING**: el final sin modelo seleccionado deja de ser código 0 con un mensaje informativo y pasa a terminar con error.

## Capabilities

### New Capabilities
- _Ninguna._

### Modified Capabilities
- `model-selection`: requisitos de consulta de modelos (multi-proveedor, filtrado por visión, modelo cargado en LM Studio y Ollama), requisitos de selección interactiva (lista agrupada por proveedor, numeración continua, Enter = primer cargado), selección no interactiva y salida sin modelo (código de error).

## Impact

- Código: `_fetch_models` → helpers `_fetch_*_models`/`_providers` en `ocr.py`; `_select_model` reescrito para la lista agrupada; `call_llm` y la cancelación usan la base URL del proveedor elegido; `main()` comprueba el error de proveedor.
- Configuración: `env-example` (nuevas variables `OLLAMA_BASE_URL` y `SPLASH_BASE_URL`); `.env` local si aplica.
- Documentación: `AGENTS.md` (arquitectura, configuración y flujo de datos) y el spec `model-selection`.
- Specs: delta en `model-selection` (requisitos y escenarios reemplazados).
