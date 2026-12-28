# Descubrimiento de entrada

## Purpose

Localiza recursivamente los PDFs y los directorios de imágenes dentro del directorio de entrada antes de procesarlos.

## Requirements

### Requirement: Descubrimiento recursivo de PDFs
El sistema DEBE recorrer de forma recursiva el directorio de entrada y recolectar todos los ficheros `*.pdf` encontrados, ordenados alfabéticamente.

#### Scenario: PDFs anidados
- **WHEN** el directorio contiene PDFs en subdirectorios
- **THEN** el sistema los encuentra ordenados alfabéticamente

### Requirement: Descubrimiento recursivo de directorios de imágenes
El sistema DEBE recolectar todos los directorios que contienen directamente al menos un fichero de imagen con extensión `.png`, `.jpg` o `.jpeg` (comparación insensible a mayúsculas), incluidos los directorios anidados dentro de otros directorios de imágenes. Los resultados se ordenan alfabéticamente.

#### Scenario: Directorios de imágenes anidados
- **WHEN** un directorio raíz contiene un subdirectorio que también tiene imágenes
- **THEN** ambos directorios aparecen como proyectos independientes

### Requirement: Mensaje sin contenido
Si no se encuentra ningún PDF ni directorio de imágenes, el sistema DEBE imprimir "No se encontraron archivos PDF ni directorios con imágenes en '<directorio>'." y terminar sin procesar nada.

#### Scenario: Directorio sin contenido
- **WHEN** el directorio de entrada no contiene PDFs ni imágenes
- **THEN** el sistema imprime el mensaje y termina

### Requirement: Orden de procesamiento
El sistema DEBE procesar primero todos los PDFs encontrados y después todos los directorios de imágenes, ambos en orden alfabético, respetando la orden de parada si el usuario la solicita.

#### Scenario: Orden PDFs y directorios
- **WHEN** el directorio contiene PDFs y directorios de imágenes
- **THEN** el sistema procesa primero todos los PDFs y luego todos los directorios de imágenes
