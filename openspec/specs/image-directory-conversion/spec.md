# Conversión de directorio de imágenes a Markdown

## Purpose

Procesa un directorio de imágenes como un proyecto, convirtiendo cada imagen a PNG, enviándola al LLM y escribiendo el Markdown junto al directorio.

## Requirements

### Requirement: Renderizar cada imagen a PNG
El sistema MUST procesar todas las imágenes del directorio en orden alfabético de nombre de fichero, reescalando cada una a un lado largo de `MAX_LONG_SIDE` píxeles (usando PyMuPDF). Las imágenes procesadas son las que tienen extensión `.png`, `.jpg` o `.jpeg` (comparación insensible a mayúsculas).

#### Scenario: Imágenes ordenadas
- **WHEN** el directorio contiene `c.jpeg`, `a.jpg` y `b.png`
- **THEN** se procesan en orden `a.jpg`, `b.png`, `c.jpeg`

#### Scenario: Imágenes no válidas ignoradas
- **WHEN** el directorio contiene un fichero `.txt`
- **THEN** ese fichero no se procesa

### Requirement: Directorio sin imágenes
Si el directorio no contiene imágenes, el sistema MUST NOT escribir ningún Markdown ni hacer ninguna llamada al LLM.

#### Scenario: Directorio sin imágenes
- **WHEN** el directorio no contiene ninguna imagen
- **THEN** el sistema finaliza sin escribir ningún fichero

### Requirement: Nombre del Markdown a partir de la fuente
El sistema MUST escribir el Markdown junto al directorio de imágenes, en el mismo directorio que contiene al directorio, con el nombre `<slug>.md` derivado del nombre del directorio (ver `markdown-output`).

#### Scenario: Nombre del Markdown
- **WHEN** se procesa el directorio `fotografías 2024/`
- **THEN** el Markdown se escribe como `fotografías_2024.md` en el directorio padre
