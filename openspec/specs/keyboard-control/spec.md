# Controles de teclado

## Purpose

Permite controlar la ejecución visualmente con dos atajos de tecla (Escape y S) sin bloquear el hilo principal del procesamiento.

## Requirements

### Requirement: Atajos de teclado
El sistema MUST escuchar en un hilo daemon la tecla Escape (detener el proceso) y la tecla S/s (saltar la página actual) sin bloquear el hilo principal, leyendo carácter a carácter con `termios`/`cbreak` y `select`.

#### Scenario: Lectura no bloqueante
- **WHEN** la petición al LLM está en curso
- **THEN** el hilo principal sigue procesando y el listener sigue leyendo las teclas

### Requirement: Escape detiene el proceso
Al pulsar Escape, el sistema MUST imprimir el mensaje de detención, activar la bandera de parada y cancelar la petición en curso (cerrando el socket HTTP y enviando `POST /chat/completions/{generation_id}/cancel` al servidor).

#### Scenario: Detener con Escape
- **WHEN** el usuario pulsa Escape durante el procesamiento
- **THEN** el sistema cancela la petición en curso y deja de procesar páginas

### Requirement: S salta la página actual
Al pulsar S o s, el sistema MUST imprimir el mensaje de salto, cancelar la petición en curso y marcar la página como omitida (con el texto "Página omitida." escrito en el Markdown), continuando con la siguiente página.

#### Scenario: Saltar página con S
- **WHEN** el usuario pulsa S durante la petición
- **THEN** la página actual se marca como omitida y el sistema continúa con la siguiente página
