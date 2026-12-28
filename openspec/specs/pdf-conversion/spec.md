# Conversión de PDF a Markdown

## Purpose

Convierte cada página de un PDF a PNG en memoria, la envía al LLM y escribe el Markdown resultante junto al fichero fuente.

## Requirements

### Requirement: Renderizar cada página del PDF a PNG
El sistema DEBE renderizar cada página del PDF a PNG con PyMuPDF, escalando el transform para que el lado largo del PNG resultante sea `MAX_LONG_SIDE` píxeles (escala proporcional, aplicada tanto a PDFs más grandes como más pequeños que ese lado).

#### Scenario: Escalado proporcional
- **WHEN** se renderiza una página de un PDF
- **THEN** el lado largo del PNG resultante es `MAX_LONG_SIDE` píxeles (escala `MAX_LONG_SIDE / lado largo original`)

#### Scenario: Renderizado por página
- **WHEN** se procesa un PDF de N páginas
- **THEN** el sistema renderiza exactamente N imágenes PNG, una por página

### Requirement: Nombre del Markdown a partir de la fuente
El sistema DEBE escribir el Markdown junto al PDF, en el mismo directorio, con el nombre `<slug>.md` derivado del nombre base del fichero (ver `markdown-output`).

#### Scenario: Nombre del Markdown
- **WHEN** se procesa `informe final.pdf`
- **THEN** el Markdown se escribe como `informe_final.md` en el mismo directorio

### Requirement: Procesar las páginas en orden
El sistema DEBE procesar las páginas en orden creciente y escribir el Markdown con una sección `## Página N` por página.

#### Scenario: Orden secuencial
- **WHEN** se procesa un PDF
- **THEN** las páginas se procesan en orden numérico y el Markdown contiene una sección `## Página N` por página
