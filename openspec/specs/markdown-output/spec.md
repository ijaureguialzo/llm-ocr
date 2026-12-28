# Escritura del Markdown

## Purpose

Maneja el archivo Markdown de salida: nombrado, escritura ordenada, recuperación de huecos y la condición de "ya completo".

## Requirements

### Requirement: Nombrado del Markdown
El sistema MUST derivar el nombre del Markdown del nombre del fichero o directorio fuente aplicando `slugify` (normalización NFC, reemplazar caracteres no válidos y espacios por `_`, quitar los guiones bajos al principio y al final: los caracteres no ASCII se conservan).

#### Scenario: Slugify
- **WHEN** el nombre contiene espacios, signos y caracteres no ASCII
- **THEN** el Markdown se nombra con `_` en sustitución de los caracteres no válidos conservando los caracteres no ASCII

### Requirement: Archivo completo se salta
Si el Markdown existe y las páginas están completas (la última página procesada es la última esperada y no hay páginas hueco), el sistema MUST saltarse el archivo: no hace llamadas al LLM ni crea ningún archivo nuevo.

#### Scenario: Archivo completo
- **WHEN** el Markdown existe y ya contiene todas las páginas esperadas
- **THEN** el sistema salta la fuente sin procesar

### Requirement: Reanudación y recuperación de huecos
Si el Markdown existe pero no está completo, el sistema MUST primero reprocesar las páginas hueco dentro del rango ya procesado (`get_missing_pages`) insertándolas en su posición, y luego continuar desde la última página procesada (`get_last_processed_page`).

#### Scenario: Reanudación con hueco
- **WHEN** el Markdown existe con un hueco en mitad del rango
- **THEN** el sistema reprocesa el hueco primero y lo inserta en su posición

#### Scenario: Reanudación sin hueco
- **WHEN** el Markdown existe y termina justo a mitad del rango
- **THEN** el sistema continúa desde la última página procesada

### Requirement: Inserción ordenada
El sistema MUST insertar el bloque `## Página N` justo antes del primer `## Página M` con M mayor que N; si no existe ninguno, MUST añadirlo al final del fichero con una línea en blanco de separación.

#### Scenario: Inserción en posición
- **WHEN** una página hueco es insertable en el rango existente
- **THEN** queda en la posición correcta del fichero

### Requirement: Contenido vacío
Si el LLM devuelve texto vacío para una página, el sistema MUST escribir el encabezado `## Página N` con el marcador "Sin contenido." (y un mensaje en la consola).

#### Scenario: Texto vacío
- **WHEN** el LLM devuelve texto vacío para una página
- **THEN** el Markdown contiene `## Página N` y "Sin contenido."

### Requirement: Tolerancia a errores por página
Un error o timeout en una página MUST NOT detener el procesamiento de las demás; debe contarla como no procesada (impresa al final con su número). El sistema MUST detenerse tras `MAX_CONSECUTIVE_ERRORS` errores consecutivos.

#### Scenario: Error en una página
- **WHEN** una página falla con un error
- **THEN** las páginas siguientes se procesan igualmente y la página fallida se contabiliza

#### Scenario: Demasiados errores consecutivos
- **WHEN** se acumulan `MAX_CONSECUTIVE_ERRORS` errores consecutivos
- **THEN** el sistema se detiene

### Requirement: Resumen de procesamiento
Al terminar, el sistema MUST imprimir el número de páginas procesadas correctamente y, si hay errores, el número de páginas no procesadas con sus números.

#### Scenario: Resumen de cierre
- **WHEN** el procesamiento finaliza
- **THEN** el sistema imprime el número de páginas procesadas y, si los hay, el número de páginas fallidas con sus números
