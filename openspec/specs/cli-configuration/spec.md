# Configuración y argumentos de línea de comandos

## Purpose

Configura la ejecución: carga las variables de entorno desde `.env`, resuelve el directorio de entrada desde el argumento CLI o la variable de entorno y valida sus precondiciones antes de procesar.

## Requirements

### Requirement: Carga de .env
El sistema DEBE cargar `.env` desde el directorio junto al ejecutable o al script (la carpeta del binario si está compilado con PyInstaller, si no la carpeta de `ocr.py`) antes de leer la configuración. Las variables de entorno ya definidas tienen precedencia sobre las del archivo `.env`.

#### Scenario: .env junto al script
- **WHEN** se ejecuta `ocr.py` en desarrollo
- **THEN** el sistema lee `.env` junto a `ocr.py`

### Requirement: Variables de configuración con valores por defecto
El sistema DEBE leer las variables de entorno siguientes, usando estos valores por defecto si no están definidas: `LLM_BASE_URL` (`http://localhost:1234/v1`), `LOGS_DIR` (`./logs`), `MAX_LONG_SIDE` (1288), `STREAM_CHUNK_TIMEOUT` (300), `MAX_CONSECUTIVE_ERRORS` (3), `MAX_TOKENS` (4096) y `DEBUG` (false).

#### Scenario: Variables no definidas
- **WHEN** ninguna variable está definida y `.env` no existe
- **THEN** el sistema usa los valores por defecto

#### Scenario: Variables definidas en .env
- **WHEN** `.env` define los valores
- **THEN** el sistema usa esos valores (las variables de entorno reales prevalecen)

### Requirement: Elegir el directorio de entrada
El sistema DEBE seleccionar el directorio de entrada con esta prioridad: argumento de línea de comandos (`directorio`) > variable de entorno `DATOS_DIR` > directorio actual.

#### Scenario: Argumento de línea de comandos
- **WHEN** el usuario pasa un directorio como argumento
- **THEN** el sistema procesa ese directorio

#### Scenario: Variable de entorno sin argumento
- **WHEN** no se pasa argumento y `DATOS_DIR` está definida
- **THEN** el sistema procesa el directorio indicado por `DATOS_DIR`

#### Scenario: Sin argumento ni variable
- **WHEN** no se pasa argumento y `DATOS_DIR` no está definida
- **THEN** el sistema procesa el directorio actual

### Requirement: Validación de directorio de entrada
Si el directorio resuelto no existe, el sistema DEBE imprimir un mensaje de error y terminar con código de salida 1.

#### Scenario: Directorio inexistente
- **WHEN** el directorio resuelto no existe
- **THEN** el sistema imprime "Error: el directorio '<directorio>' no existe." y sale con código 1
