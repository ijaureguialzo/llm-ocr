# Tasks

## 1. Configuración y helpers de consulta

- [x] 1.1 Añadir los tres proveedores a la configuración por variables de entorno (`LLM_BASE_URL`, `OLLAMA_BASE_URL`, `SPLASH_BASE_URL`) con sus valores por defecto, y actualizar `env-example` con las dos nuevas variables — verificar con `poetry run python -c "import ocr; print(ocr.LLM_BASE_URL, ocr.OLLAMA_BASE_URL, ocr.SPLASH_BASE_URL)"`
- [x] 1.2 Implementar `_fetch_provider_info(nombre, base_url)` y los tres helpers de consulta (`_fetch_lm_studio()`, `_fetch_ollama()` con `/api/tags` + `/api/ps`, `_fetch_splash()` con `/v1/models`), filtrados por `vision` y ordenados — verificar importando el módulo y imprimiendo el resultado de los tres helpers contra los proveedores reales

## 2. Selector interactivo agrupado

- [x] 2.1 Reescribir `_select_model()` para la lista agrupada por proveedor (LM Studio → Ollama → Splash), numeración continua 1..N, modelo cargado marcado y listado al inicio de su sección, secciones vacías para proveedores no disponibles, Enter vacío = primer cargado (LM Studio → Ollama) o el primer modelo, `q` sin selección, número inválido re-pregunta — verificar con `poetry run python ocr.py <dir-vacio>` en pipe (modo no interactivo) y con una entrada interactiva simulada
- [x] 2.2 Reasignar `LLM_BASE_URL` y añadir `LLM_PROVIDER` al seleccionar un proveedor; hacer que `call_llm` y el endpoint de cancelación (solo LM Studio) usen la base URL del proveedor elegido — verificar leyendo el código y ejecutando una consulta que imprime «Modelo: <modelo> (<proveedor>)»

## 3. Salida de error

- [x] 3.1 Hacer que `main()` imprima un mensaje de error y termine con código distinto de 0 cuando no haya ningún modelo seleccionado — verificar con `LLM_BASE_URL=http://127.0.0.1:1/v1 OLLAMA_BASE_URL=http://127.0.0.1:1/v1 SPLASH_BASE_URL=http://127.0.0.1:1/v1 poetry run python ocr.py <dir-vacio> | echo "exit=$?"` (debe imprimir el mensaje y devolver código distinto de 0)

## 4. Documentación y verificación final

- [x] 4.1 Actualizar `AGENTS.md` (arquitectura, configuración y comportamiento de selección) — verificar leyendo las secciones actualizadas para confirmar coherencia
- [ ] 4.2 Verificación final: ejecutar el programa en pipe sobre un directorio vacío y confirmar que imprime «Modelo: <modelo> (<proveedor>)» seguido del mensaje de «sin archivos» — verificar probando los tres proveedores con la entrada de datos existente

## Workflow follow-up

- Aplicar el cambio (`openspec apply`) una vez confirmado el diseño.
- Archivar el cambio tras la verificación final.
