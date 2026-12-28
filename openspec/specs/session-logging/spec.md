# Registro de la sesión

## Purpose

Duplica la salida del programa a la consola y a un fichero de log, y presenta el resumen final de la sesión.

## Requirements

### Requirement: Tee de salida a fichero de log
El sistema MUST duplicar toda la salida a la consola y a un fichero de log `<LOGS_DIR>/llm-ocr-<YYYYMMDD_HHMMSS>.txt`, creando `LOGS_DIR` (con `parents=True`) si no existe.

#### Scenario: Archivo de log creado
- **WHEN** el programa arranca
- **THEN** el sistema crea el fichero de log y duplica la salida a consola y a ese fichero

### Requirement: Limpieza de líneas de progreso
El fichero de log MUST únicamente contener la última parte de cada línea que contenga `\r` (retorno de carro); las líneas de progreso deben sobreescribirse, no duplicarse.

#### Scenario: Línea de progreso en el log
- **WHEN** la salida contiene una línea de progreso con `\r`
- **THEN** el log contiene solo el contenido final de esa línea

### Requirement: Fin de sesión
Al terminar el programa, el sistema MUST restaurar los streams originales, volcar el buffer pendiente del log y imprimir "Log guardado en: <ruta>".

#### Scenario: Fin normal
- **WHEN** el programa finaliza
- **THEN** el sistema imprime la ruta del log y restaura stdout/stderr

### Requirement: Resumen de la sesión
Al terminar el procesamiento, el sistema MUST imprimir el número total de tokens de entrada/salida y el total (si hay al menos uno), y el tiempo total de procesamiento (si es mayor que 0).

#### Scenario: Resumen de cierre
- **WHEN** el programa procesa alguna página
- **THEN** el sistema imprime los tokens totales y el tiempo total de procesamiento
