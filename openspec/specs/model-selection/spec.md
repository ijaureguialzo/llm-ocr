# Selección de modelo

## Purpose

Determina el modelo LM Studio que usará la ejecución. El modelo no se lee de la configuración: se selecciona al arrancar el programa, antes de procesar cualquier entrada.

## Requirements

### Requirement: Consulta la API de modelos de LM Studio
El sistema DEBE consultar `<base>/api/v1/models` (donde `<base>` es `LLM_BASE_URL` sin el sufijo `/v1`) al iniciar, con un timeout de 5 segundos, y DEBE devolver únicamente los modelos de tipo `llm` que tengan `key`, ordenados alfabéticamente. El modelo cargado es el modelo cuya instancia de carga no está vacía.

#### Scenario: Consulta exitosa
- **WHEN** LM Studio está disponible y devuelve la lista de modelos
- **THEN** el sistema filtra los modelos de tipo `llm` con `key`, los ordena y marca como modelo cargado el que tiene instancias cargadas

#### Scenario: LM Studio no disponible
- **WHEN** la petición a la API falla, la respuesta no es JSON válido o el cuerpo contiene un campo `error`
- **THEN** el sistema continúa sin procesar modelos (lista vacía)

### Requirement: Selección interactiva de modelo
Cuando stdin es un terminal y hay modelos disponibles, el sistema DEBE mostrar una lista numerada (0 = modelo cargado si existe) y DEBE imprimir el modelo elegido al confirmarlo.

#### Scenario: Seleccionar con modelo cargado
- **WHEN** hay un modelo cargado y el usuario elige el número 2
- **THEN** el sistema usa el segundo modelo de la lista restante y lo imprime

#### Scenario: Enter con modelo cargado
- **WHEN** el usuario pulsa Enter con la línea vacía
- **THEN** el sistema usa el modelo cargado y lo imprime

#### Scenario: Sin modelo cargado
- **WHEN** no hay ningún modelo cargado y el usuario elige el número de un modelo
- **THEN** el sistema usa ese modelo y lo imprime

#### Scenario: Cancelar con q
- **WHEN** el usuario pulsa q o Q
- **THEN** el sistema conserva ningún modelo seleccionado

#### Scenario: Número inválido
- **WHEN** el usuario escribe un número fuera de rango
- **THEN** el sistema vuelve a mostrar el prompt de selección

### Requirement: Selección automática en modo no interactivo
Cuando stdin no es un terminal (salida redirigida o en pipe), el sistema DEBE usar automáticamente el modelo cargado si existe y DEBE omitir la lista de selección.

#### Scenario: Entrada en pipe con modelo cargado
- **WHEN** stdin no es un terminal y hay un modelo cargado
- **THEN** el sistema usa ese modelo sin mostrar la lista

#### Scenario: Entrada en pipe sin modelo cargado
- **WHEN** stdin no es un terminal y ningún modelo está cargado
- **THEN** el sistema no selecciona ningún modelo y finaliza sin procesar nada

### Requirement: Salida si no hay modelo seleccionado
Si al finalizar la selección no hay ningún modelo asignado (sin modelos disponibles, selección cancelada o modo no interactivo sin modelo cargado), el sistema DEBE imprimir "No se ha seleccionado ningún modelo." y terminar con código 0 sin procesar nada.

#### Scenario: Sin modelos disponibles
- **WHEN** no hay modelos disponibles al iniciar
- **THEN** el sistema imprime el mensaje y termina sin procesar ningún archivo
