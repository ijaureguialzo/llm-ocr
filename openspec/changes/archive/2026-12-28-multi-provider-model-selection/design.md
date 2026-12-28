# Design

## Context

See proposal.md — Why. La aplicación es un único fichero (`ocr.py`); el selector de modelo vive en `_select_model()` y la consulta de modelos se hace en `_fetch_models()`, que hoy consulta solo LM Studio. `call_llm()` y la cancelación usan la global `LLM_BASE_URL`.

## Goals / Non-Goals

**Goals:**

- Consultar LM Studio → Ollama → Splash al arrancar, con 5s de timeout por proveedor.
- Filtrado por visión por proveedor, listas ordenadas alfabéticamente, orden fijo de grupos.
- Lista interactiva agrupada por proveedor con numeración continua y modelo cargado marcado.
- Errores locales: un proveedor caído no detiene a los demás.
- URLs de los tres proveedores configurables por variables de entorno.

**Non-Goals:**

- No introducir nuevos archivos ni módulos (mantener `ocr.py` como único fichero).
- No cambiar el pipeline de OCR (renderizado, llamada al LLM, Markdown).
- No agregar noción de «modelo cargado» a Splash (no la expone).
- No añadir soporte de autenticación en ningún proveedor (LM Studio mantiene su header `Bearer lm-studio` hardcodeado como hoy).

## Decisions

### 1. Estructuras internas: un dict por proveedor

Cada proveedor pasa a ser un diccionario `(nombre, base_url, modelos, modelo_cargado)`:

```python
Providers = [
    {"nombre": "LM Studio", "base_url": ..., "modelos": [...], "modelo_cargado": "cargado-o-None"},
    {"nombre": "Ollama",    "base_url": ..., "modelos": [...], "modelo_cargado": "cargado-o-None"},
    {"nombre": "Splash",    "base_url": ..., "modelos": [...], "modelo_cargado": None},
]
```

Un helper `_fetch_provider_info(nombre, base_url)` devuelve el diccionario; los helpers `_fetch_lm_studio()`, `_fetch_ollama()` y `_fetch_splash()` implementan la consulta específica. Mantener `_fetch_models()` eliminada por completo: la consulta actual pasa a ser un solo llamador que arma la lista de proveedores en orden fijo.

### 2. Fuentes de datos por proveedor

- **LM Studio** (`/api/v1/models`, sin `/v1` en la URL): `type == "llm"` AND `capabilities.vision == true` AND tiene `key`; modelo cargado = primer `key` con `loaded_instances` no vacío.
- **Ollama** (`/api/tags`, sin `/v1` en la URL): filtra `capabilities` que contengan `completion` Y `vision`; modelo cargado = primer entrada de `GET /api/ps` cuyo `name` (o `model`) matchee un modelo en la lista filtrada. Si `/api/ps` falla: `modelo_cargado = None` (no es fatal).
- **Splash** (`/v1/models`, URL con `/v1`): `data[].id` como nombre; filtra `vision == true`; siempre `modelo_cargado = None`.

Nombres de modelo: `key` (LM Studio), `name` (Ollama), `id` (Splash). Todo lo demás es comparable con el código actual: el prompt de cabecera y `_process_pages()` leen `LLM_MODEL` / `LLM_BASE_URL` como hoy.

### 3. Configuración por variables de entorno

```env
LLM_BASE_URL=http://localhost:1234/v1
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
SPLASH_BASE_URL=http://127.0.0.1:8000/v1
```

Se carga con `load_dotenv` como hoy. En el código, el sufijo `/v1` se quita antes de llamar al endpoint de modelos de LM Studio y Ollama (`/api/...`); Splash consume `/v1/models` directamente. Si el usuario omite una URL, se usa el default de la tabla anterior.

**Alternativa considerada**: hardcodear las tres URLs — rechazada porque `LLM_BASE_URL` ya existe y el usuario pidió los tres configurables.

### 4. Selección interactiva agrupada

```
── LM Studio ──────────────────────────────────────
  1  qwen/qwen3.6-35b-a3b  (cargado)
  2  google/gema... 
── Ollama ─────────────────────────────────────────
  3  qwen3.5:0.8b-mlx  (cargado)
  4  gemma4:e4b-mlx
── Splash ─────────────────────────────────────────
  5  mlx-community/Inkling-2-Mini-4bit
── (ninguno): proveedor caído → sección con "no disponible" y lista vacía
```

- Numeración continua 1..N en todo el listado; cada modelo se ubica por su índice global (en vez del número relativo a la sección).
- Modelo cargado marcado con `(cargado)` y listado al inicio de su sección.
- Sección vacía / error → el encabezado muestra `no disponible` y debajo líneas vacías.
- Enter vacío → primer `modelo_cargado` en orden LM Studio → Ollama → Splash; si ninguno, primer modelo de la lista.
- `q` / retroceso / Enter / número inválido → mismos comportamientos que hoy (q conserva sin selección, números inválidos re-preguntan).

### 5. Selección no interactiva y error al finalizar

- Misma regla de elección que el modo interactivo (cargado LM Studio → cargado Ollama → primer modelo), sin mostrar la lista.
- Si tras esto `LLM_MODEL` sigue vacío: imprimir mensaje de error y `sys.exit(1)` (era `exit(0)` con mensaje informativo). **BREAKING**.
- `main()` no imprime cabecera `Modelo:` hasta después de asignar; prints ya existentes usan `LLM_PROVIDER` para mostrar el proveedor en la línea de «Modelo:».

### 6. Cancelación por Escape

El endpoint de cancelación (`POST /chat/completions/{generation_id}/cancel`) es específico de LM Studio: solo se llama para ese proveedor. Para Ollama y Splash, cerrar el socket HTTP sigue siendo suficiente para cancelar (comportamiento actual de timeout).

### 7. Variables globales

`LLM_MODEL` y `LLM_BASE_URL` (ya existen, se re-asignan en `_select_model()`) y se añade `LLM_PROVIDER` (nombre para mostrar). `call_llm()` no cambia de firma.

## Risks / Trade-offs

- **[Riesgo] Respuesta de Ollama `/api/ps` con formato distinto al esperado** → el modelo cargado de Ollama simplemente no se marca; el usuario aún puede elegirlo por número.
- **[Riesgo] Splash (o algún otro proveedor) no exponga `vision`** → el filtrado por visión se haría defensivamente (`.get("vision")` falsy = descartado). Si el diseño del proveedor divergiera, se documenta en el design; no se añade un tercer modo de fallback.
- **[Riesgo] URLs mal formadas en `.env`** (p. ej. sin `/v1`) → el helper valida quitando el sufijo `/v1` solo si está presente; si no está, usa la base cruda. Se documenta en el README/env-example.
- **[Trade-off] Pasos de consulta en serie** → 3 peticiones síncronas con timeout 5s cada una: el peor caso es 15s de arranque. Es aceptable: el selector no bloquea la CLI en modo no interactivo, y las respuestas son locales. Alternativa rechazada: paralelizar con threads, es una complejidad innecesaria para este caso.

## Migration Plan

- Se actualiza en el `.env` de respaldo y en `env-example`. Ningún spec previo cambia al cambiar los valores por defecto.
- Sin migración de datos; el comportamiento de selección queda cubierto por el nuevo delta spec, aplicado vía `openspec apply` y `openspec archive`.

## Open Questions

- Ninguna.
