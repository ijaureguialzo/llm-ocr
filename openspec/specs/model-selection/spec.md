# Selección de modelo

## Purpose

Determina el modelo y proveedor (LM Studio, Ollama o Splash) que usará la ejecución. El modelo no se lee de la configuración: se selecciona al arrancar el programa, antes de procesar cualquier entrada.

## Requirements

### Requirement: Consulta la API de modelos de LM Studio
El sistema MUST consultar en orden LM Studio → Ollama → Splash, con un timeout de 5 segundos por proveedor, y MUST devolver por cada proveedor solo los modelos válidos para OCR (con soporte de visión) y ordenados alfabéticamente. Las claves de modelo son `key` en LM Studio, `name` en Ollama y `id` en Splash.

#### Scenario: Consulta exitosa
- **WHEN** LM Studio está disponible y devuelve la lista de modelos
- **THEN** el sistema filtra los modelos de tipo `llm` con `key` que tengan `capabilities.vision == true`, los ordena alfabéticamente y marca como cargado el modelo que tiene instancias cargadas

#### Scenario: LM Studio no disponible
- **WHEN** la petición a la API de LM Studio falla, la respuesta no es JSON válido o el cuerpo contiene un campo `error`
- **THEN** el sistema trata LM Studio como no disponible y continúa con Ollama y Splash

#### Scenario: Ollama consulta exitosa
- **WHEN** Ollama responde al `/api/tags` con la lista de modelos
- **THEN** el sistema filtra los modelos cuya `capabilities` contienen `completion` y `vision`, y los ordena alfabéticamente

#### Scenario: Splash consulta exitosa
- **WHEN** Splash responde al `/v1/models` (formato OpenAI-compatible) con la lista de modelos
- **THEN** el sistema filtra los modelos con `vision == true`, y los ordena alfabéticamente

### Requirement: Selección interactiva de modelo
Cuando stdin es un terminal y hay al menos un modelo disponible, el sistema MUST mostrar una lista agrupada por proveedor (LM Studio → Ollama → Splash) con un encabezado de sección por proveedor, numeración continua de 1 a N en todo el listado y el modelo cargado marcado y listado al inicio de su sección. Un proveedor no disponible MUST mostrar su sección con lista vacía y el mensaje "no disponible". El sistema MUST imprimir el modelo elegido al confirmarlo, indicando su proveedor.

#### Scenario: Seleccionar con modelo cargado
- **WHEN** existe un modelo cargado y el usuario elige el número 2
- **THEN** el sistema usa el segundo modelo de la lista completa y lo imprime con su proveedor

#### Scenario: Enter con modelo cargado
- **WHEN** el usuario pulsa Enter con la línea vacía y existe un modelo cargado (LM Studio primero, luego Ollama)
- **THEN** el sistema usa ese modelo cargado y lo imprime con su proveedor

#### Scenario: Enter vacío sin modelo cargado
- **WHEN** el usuario pulsa Enter con la línea vacía y ningún proveedor tiene modelo cargado
- **THEN** el sistema usa el primer modelo de la lista y lo imprime con su proveedor

#### Scenario: Sin modelo cargado
- **WHEN** ningún proveedor tiene modelo cargado y el usuario elige el número de un modelo
- **THEN** el sistema usa ese modelo y lo imprime con su proveedor

#### Scenario: Cancelar con q
- **WHEN** el usuario pulsa q o Q
- **THEN** el sistema conserva ningún modelo seleccionado

#### Scenario: Número inválido
- **WHEN** el usuario escribe un número fuera de rango
- **THEN** el sistema vuelve a mostrar el prompt de selección

#### Scenario: Proveedor no disponible
- **WHEN** un proveedor no responde o no tiene modelos válidos
- **THEN** su sección se muestra con la lista vacía y el mensaje "no disponible", y los demás proveedores se listan con sus modelos

### Requirement: Selección automática en modo no interactivo
Cuando stdin no es un terminal (salida redirigida o en pipe), el sistema MUST usar el primer modelo cargado (LM Studio primero, luego Ollama); si no hay ningún cargado, MUST usar el primer modelo de la lista. El sistema MUST omitir la lista de selección.

#### Scenario: Entrada en pipe con modelo cargado
- **WHEN** stdin no es un terminal y LM Studio tiene un modelo cargado
- **THEN** el sistema usa ese modelo sin mostrar la lista

#### Scenario: Entrada en pipe con modelo cargado de Ollama
- **WHEN** stdin no es un terminal y LM Studio no tiene modelo cargado pero Ollama sí
- **THEN** el sistema usa el modelo cargado de Ollama sin mostrar la lista

#### Scenario: Entrada en pipe sin modelo cargado
- **WHEN** stdin no es un terminal y ningún proveedor tiene modelo cargado
- **THEN** el sistema usa el primer modelo de la lista sin mostrar la lista

### Requirement: Salida si no hay modelo seleccionado
Si al finalizar la selección no hay ningún modelo asignado (sin modelos disponibles, selección cancelada con q, o modo no interactivo sin modelos válidos), el sistema MUST imprimir un mensaje de error y terminar con código distinto de 0 sin procesar nada.

#### Scenario: Sin modelos disponibles
- **WHEN** no hay modelos disponibles de ningún proveedor al iniciar
- **THEN** el sistema imprime el mensaje de error y termina con código distinto de 0 sin procesar ningún archivo

#### Scenario: Cancelación con q
- **WHEN** el usuario pulsa q o Q durante la selección interactiva
- **THEN** el sistema imprime el mensaje de error y termina con código distinto de 0 sin procesar ningún archivo

### Requirement: Modelo cargado por proveedor
LM Studio MUST marcar como cargado al primer modelo con instancias cargadas (`loaded_instances`). Ollama MUST marcar como cargado al primer modelo de `/api/ps` que exista en la lista válida. Splash no tiene noción de modelo cargado.

#### Scenario: LM Studio con modelo cargado
- **WHEN** LM Studio responde y un modelo tiene instancias cargadas
- **THEN** ese modelo aparece marcado como cargado en la lista

#### Scenario: Ollama con modelo cargado
- **WHEN** Ollama responde y tiene modelos corriendo en `/api/ps` que existen en la lista válida
- **THEN** el primer modelo de `/api/ps` presente en la lista aparece marcado como cargado

#### Scenario: Ollama sin modelos corriendo o sin coincidencia
- **WHEN** Ollama responde pero `/api/ps` está vacío o ningún modelo de su lista válida aparece allí
- **THEN** Ollama no tiene modelo cargado
