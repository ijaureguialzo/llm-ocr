# Extracción de página vía LLM

## Purpose

Convierte una única imagen PNG en texto Markdown mediante el LLM, mediante streaming SSE con reintentos controlados.

## Requirements

### Requirement: Envío de la imagen al LLM
El sistema DEBE enviar la imagen PNG en base64 al LLM (`POST <LLM_BASE_URL>/chat/completions`) como contenido `image_url` (`data:image/png;base64,...`) junto a una instrucción para extraer el contenido en Markdown, con `stream: true` y `stream_options.include_usage: true`.

#### Scenario: Petición con streaming
- **WHEN** se envía una página
- **THEN** el sistema usa POST a `/chat/completions` con streaming y solicitud de estadísticas de uso

### Requirement: Reintento por límite de tokens
Si la respuesta indica `finish_reason == "length"`, el sistema DEBE duplicar `max_tokens`, reiniciar el identificador de generación y re-emitir la misma petición para la misma página (sin volver a renderizar la imagen).

#### Scenario: Límite de tokens alcanzado
- **WHEN** el modelo corta la respuesta por límite de tokens
- **THEN** el sistema duplica el límite y reintenta la misma página

#### Scenario: Reintento exitoso
- **WHEN** el primer intento se corta por `length` y el segundo se completa
- **THEN** el texto devuelto es el de la respuesta completa

### Requirement: Reintento por límite de tiempo
Si la petición no finaliza dentro de `STREAM_CHUNK_TIMEOUT` segundos, el sistema DEBE cancelar el cliente HTTP y lanzar un `TimeoutError`.

#### Scenario: Timeout
- **WHEN** la petición tarda más de `STREAM_CHUNK_TIMEOUT` segundos
- **THEN** el sistema cancela la petición y lanza un error de timeout

### Requirement: Extracción de metadatos y tokens
El sistema DEBE procesar el stream SSE línea por línea, ignorando las líneas que no comienzan por `data:` y los chunks inválidos, y DEBE capturar el texto acumulado de los deltas y las estadísticas de uso (tokens de entrada/salida). Al terminar, DEBE eliminar un bloque de front-matter al inicio delimitado por `---` y devolver el texto recortado.

#### Scenario: Stream válido
- **WHEN** el stream contiene chunks válidos
- **THEN** el sistema devuelve el texto concatenado de los deltas

#### Scenario: Front-matter al inicio
- **WHEN** el modelo devuelve un bloque `---` con metadatos al inicio
- **THEN** el sistema lo elimina y devuelve solo el contenido Markdown

### Requirement: Propagación de errores
Cualquier error de red o de HTTP durante la llamada, o la cancelación externa (Escape/S), DEBE propagarse al llamador como excepción.

#### Scenario: Error de red
- **WHEN** la petición al LLM falla
- **THEN** el sistema lanza la excepción al llamador

#### Scenario: Escape durante la petición
- **WHEN** el usuario pulsa Escape durante la petición
- **THEN** el sistema lanza un InterruptedError y la página no se escribe
