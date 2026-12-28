import argparse
import base64
import datetime
import json
import os
import re
import select
import sys
import termios
import threading
import time
import tty
import unicodedata
from collections.abc import Callable
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    import httpx
from dotenv import load_dotenv

# Cuando el programa está compilado con PyInstaller, __file__ apunta a un
# directorio temporal interno del bundle; sys.executable apunta al binario real.
_app_dir = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
load_dotenv(_app_dir / ".env")

MAX_LONG_SIDE = int(os.getenv("MAX_LONG_SIDE", "1288"))
LOGS_DIR = Path(os.getenv("LOGS_DIR", "./logs"))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
SPLASH_BASE_URL = os.getenv("SPLASH_BASE_URL", "http://127.0.0.1:8000/v1")
LLM_MODEL: str = ""  # siempre se asigna en _select_model() antes de procesar
LLM_PROVIDER: str = ""  # nombre del proveedor elegido en _select_model() ("LM Studio" | "Ollama" | "Splash")
STREAM_CHUNK_TIMEOUT = int(os.getenv("STREAM_CHUNK_TIMEOUT", "300"))
MAX_CONSECUTIVE_ERRORS = int(os.getenv("MAX_CONSECUTIVE_ERRORS", "3"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))
DEBUG = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes"}


class _ProviderInfo(TypedDict):
    """Resultado de la consulta de modelos de un proveedor."""

    nombre: str
    base_url: str
    modelos: list[str]
    modelo_cargado: str | None


def _strip_v1_suffix(base_url: str) -> str:
    """Quita el sufijo `/v1` si está presente; si no, devuelve la base cruda."""
    if base_url.endswith("/v1"):
        return base_url[: -len("/v1")]
    return base_url


def _empty_provider(nombre: str, base_url: str) -> _ProviderInfo:
    """Devuelve el diccionario de proveedor vacío (sin modelos, sin cargado)."""
    return {"nombre": nombre, "base_url": base_url, "modelos": [], "modelo_cargado": None}


def _fetch_provider_info(nombre: str, base_url: str) -> _ProviderInfo:
    """Devuelve los datos del proveedor consultado (LM Studio, Ollama o Splash)."""
    if nombre == "LM Studio":
        return _fetch_lm_studio(base_url)
    if nombre == "Ollama":
        return _fetch_ollama(base_url)
    if nombre == "Splash":
        return _fetch_splash(base_url)
    raise ValueError(f"Proveedor desconocido: {nombre!r}")


def _fetch_lm_studio(base_url: str) -> _ProviderInfo:
    """Consulta LM Studio: filtra type=="llm" + capabilities.vision y marca el cargado."""
    # Chat completions usa /v1/... pero models usa /api/v1/... (LM Studio)
    base = _strip_v1_suffix(base_url) + "/api/v1"
    try:
        resp = _httpx().get(f"{base}/models", timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return _empty_provider("LM Studio", base_url)

    if not isinstance(data, dict) or "error" in data:
        return _empty_provider("LM Studio", base_url)

    loaded_model: str | None = None
    all_models: list[str] = []

    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        if m.get("type") != "llm":
            continue
        key = m.get("key")
        if not key:
            continue
        capabilities = m.get("capabilities") or {}
        if not isinstance(capabilities, dict) or capabilities.get("vision") is not True:
            continue
        all_models.append(key)
        if loaded_model is None:
            loaded_instances = m.get("loaded_instances")
            if loaded_instances and len(loaded_instances) > 0:
                loaded_model = key

    all_models.sort()
    return {"nombre": "LM Studio", "base_url": base_url, "modelos": all_models, "modelo_cargado": loaded_model}


def _fetch_ollama(base_url: str) -> _ProviderInfo:
    """Consulta Ollama: filtra capabilities con completion + vision y marca el cargado."""
    base = _strip_v1_suffix(base_url)
    try:
        resp = _httpx().get(f"{base}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return _empty_provider("Ollama", base_url)

    if not isinstance(data, dict) or "error" in data:
        return _empty_provider("Ollama", base_url)

    all_models: list[str] = []
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        capabilities = m.get("capabilities")
        if not isinstance(capabilities, list):
            continue
        caps = set(capabilities)
        if "completion" not in caps or "vision" not in caps:
            continue
        name = m.get("name") or m.get("model")
        if name:
            all_models.append(name)

    all_models.sort()

    # Modelo cargado: primer modelo de /api/ps que exista en la lista válida.
    # Si /api/ps falla, el proveedor sigue listado pero sin modelo cargado.
    loaded_model: str | None = None
    try:
        ps_resp = _httpx().get(f"{base}/api/ps", timeout=5)
        ps_resp.raise_for_status()
        ps_data = ps_resp.json()
        valid = set(all_models)
        for pm in (ps_data or {}).get("models") or []:
            if not isinstance(pm, dict):
                continue
            for key in (pm.get("name"), pm.get("model")):
                if key and key in valid:
                    loaded_model = key
                    break
            if loaded_model:
                break
    except Exception:
        pass

    return {"nombre": "Ollama", "base_url": base_url, "modelos": all_models, "modelo_cargado": loaded_model}


def _fetch_splash(base_url: str) -> _ProviderInfo:
    """Consulta Splash: filtra data[].vision == true (sin noción de modelo cargado)."""
    try:
        resp = _httpx().get(f"{base_url.rstrip('/')}/models", timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return _empty_provider("Splash", base_url)

    if not isinstance(data, dict) or "error" in data:
        return _empty_provider("Splash", base_url)

    all_models: list[str] = []
    for m in data.get("data") or []:
        if not isinstance(m, dict):
            continue
        if m.get("vision") is not True:
            continue
        mid = m.get("id")
        if mid:
            all_models.append(mid)

    all_models.sort()
    return {"nombre": "Splash", "base_url": base_url, "modelos": all_models, "modelo_cargado": None}


def _fetch_providers() -> list[_ProviderInfo]:
    """Devuelve los datos de los tres proveedores en orden LM Studio → Ollama → Splash."""
    return [
        _fetch_provider_info("LM Studio", LLM_BASE_URL),
        _fetch_provider_info("Ollama", OLLAMA_BASE_URL),
        _fetch_provider_info("Splash", SPLASH_BASE_URL),
    ]


# ── Lazy-imports: se cargan la primera vez que se usan, no al arrancar ────────
def _fitz():
    """Devuelve el módulo fitz (PyMuPDF), importándolo la primera vez."""
    if _fitz._mod is None:
        import fitz as _mod  # type: ignore[import]
        _fitz._mod = _mod
    return _fitz._mod


_fitz._mod = None  # type: ignore[attr-defined]


def _httpx():
    """Devuelve el módulo httpx, importándolo la primera vez."""
    if _httpx._mod is None:
        import httpx as _mod  # type: ignore[import]
        _httpx._mod = _mod
    return _httpx._mod


_httpx._mod = None  # type: ignore[attr-defined]


class _TeeWriter:
    """Duplica la escritura a la consola original y a un fichero de log.

    En el fichero de log se limpia el retorno de carro (\\r) para conservar
    solo la versión final de cada línea de progreso.
    """

    def __init__(self, console: TextIOWrapper, log_file: TextIOWrapper) -> None:
        self._console = console
        self._log_file = log_file
        self._log_line_buf = ""

    # ── API mínima compatible con sys.stdout ──────────────────────────────
    @property
    def encoding(self) -> str:  # type: ignore[override]
        return self._console.encoding

    def fileno(self) -> int:
        return self._console.fileno()

    def isatty(self) -> bool:
        return self._console.isatty()

    def write(self, s: str) -> int:
        # Consola: escribir tal cual (los \r sobreescriben la línea visualmente)
        self._console.write(s)
        # Fichero de log: acumular en buffer y volcar líneas completas
        self._log_line_buf += s
        while "\n" in self._log_line_buf:
            line, self._log_line_buf = self._log_line_buf.split("\n", 1)
            # Si la línea tiene \r, quedarse solo con la parte tras el último \r
            if "\r" in line:
                line = line.rsplit("\r", 1)[-1]
            self._log_file.write(line + "\n")
        return len(s)

    def flush(self) -> None:
        self._console.flush()
        self._log_file.flush()

    def close_log(self) -> None:
        """Vuelca el buffer pendiente y cierra el fichero de log."""
        if self._log_line_buf:
            remaining = self._log_line_buf
            if "\r" in remaining:
                remaining = remaining.rsplit("\r", 1)[-1]
            if remaining:
                self._log_file.write(remaining + "\n")
            self._log_line_buf = ""
        self._log_file.close()


# Flag compartido: se activa cuando el usuario pulsa Escape
stop_requested = threading.Event()
# Flag compartido: se activa cuando el usuario pulsa S/s (saltar página actual)
skip_page_requested = threading.Event()
# Flag interno: señal para que el hilo listener termine sin que el usuario haya pulsado Escape
_listener_exit = threading.Event()

# Contadores globales de tokens (thread-safe gracias al GIL para operaciones simples)
_total_prompt_tokens: int = 0
_total_completion_tokens: int = 0
_tokens_lock = threading.Lock()

# Estado de la petición LLM en curso (accedido desde el listener de teclado y call_llm)
_current_http_client: "httpx.Client | None" = None
_current_generation_id: str | None = None
_current_lock = threading.Lock()


class SkipPageError(Exception):
    """Se lanza cuando el usuario pulsa S/s para saltar la página actual."""


def _cancel_current_request() -> None:
    """Interrumpe la petición LLM en curso cerrando el socket y notificando al servidor."""
    with _current_lock:
        client = _current_http_client
        generation_id = _current_generation_id

    if client is not None:
        try:
            client.close()
        except Exception:
            pass

    # El endpoint de cancelación (/cancel) es específico de LM Studio: para
    # Ollama y Splash, cerrar el socket HTTP ya interrumpe la petición.
    if generation_id is not None and LLM_PROVIDER == "LM Studio":
        try:
            _httpx().post(
                f"{LLM_BASE_URL}/chat/completions/{generation_id}/cancel",
                headers={"Authorization": "Bearer lm-studio"},
                timeout=5,
            )
        except Exception:
            pass


def _keyboard_listener() -> None:
    """Hilo que espera la tecla Escape sin poner el terminal en modo raw."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # cbreak: entrega caracteres de uno en uno pero mantiene \r\n intactos
        while not _listener_exit.is_set():
            # Esperar hasta 200 ms para no bloquear indefinidamente
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if ready:
                ch = sys.stdin.read(1)
                if ch == "\x1b":  # tecla Escape
                    print("\n\n  [Escape] Deteniendo el proceso...")
                    stop_requested.set()
                    _cancel_current_request()
                    return
                if ch in ("s", "S"):  # tecla S: saltar la página actual
                    print("\n\n  [S] Saltando la página actual...")
                    skip_page_requested.set()
                    _cancel_current_request()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _fmt(seconds: float) -> str:
    """Formatea una duración en segundos como m:ss."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _print_banner() -> None:
    print(r"""
  ██╗     ██╗     ███╗   ███╗       ██████╗  ██████╗██████╗
  ██║     ██║     ████╗ ████║      ██╔═══██╗██╔════╝██╔══██╗
  ██║     ██║     ██╔████╔██║      ██║   ██║██║     ██████╔╝
  ██║     ██║     ██║╚██╔╝██║      ██║   ██║██║     ██╔══██╗
  ███████╗███████╗██║ ╚═╝ ██║      ╚██████╔╝╚██████╗██║  ██║
  ╚══════╝╚══════╝╚═╝     ╚═╝       ╚═════╝  ╚═════╝╚═╝  ╚═╝
""")


def slugify(text: str) -> str:
    """Convierte un texto en un slug válido para nombre de directorio.

    Conserva caracteres no ASCII (kanji, hiragana, katakana, etc.) y solo
    reemplaza los caracteres que son inválidos o problemáticos en nombres de archivo.
    """
    # Normalizar a forma NFC para consistencia sin eliminar caracteres no ASCII
    text = unicodedata.normalize("NFC", text)
    # Reemplazar caracteres inválidos en nombres de archivo y espacios por guion bajo
    # Se conservan letras, dígitos, guiones, puntos y cualquier carácter unicode de palabra (incluye CJK)
    text = re.sub(r'[<>:"/\\|?*\s]+', "_", text)
    # Eliminar guiones bajos al inicio y al final
    text = text.strip("_")
    return text


def call_llm(image_bytes: bytes) -> tuple[str, int, int]:
    """Envía una imagen en bytes al LLM en base64 usando streaming SSE y devuelve el texto.

    Devuelve (texto, prompt_tokens, completion_tokens).
    Lanza TimeoutError si la petición completa tarda más de STREAM_CHUNK_TIMEOUT segundos.
    """
    image_data = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": LLM_MODEL,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": MAX_TOKENS,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": """
                            Eres un motor de extracción y formateo de documentos. Analiza la imagen proporcionada (un documento escrito con párrafos, tablas, imágenes y diagramas) y devuelve ÚNICAMENTE el contenido en formato Markdown válido, respetando estrictamente la estructura visual y jerárquica original de la página.

                            🔹 Reglas de procesamiento:
                            1. **Estructura y párrafos:** Preserva el orden original, los títulos/subtítulos del cuerpo y las listas. Separa cada bloque de texto con un salto de línea doble (`\n\n`). **Ignora por completo los encabezados y pies de página**, así como cualquier numeración de página que aparezca en el documento.
                            2. **Tablas:** Detecta todas las tablas, extrae sus encabezados y filas, y represéntalas como tablas Markdown estándar (`| Cabecera 1 | Cabecera 2 | ... |`). Si una tabla está cortada, borrosa o ilegible, escribe `[Tabla parcial/ilegible]`.
                            3. **Tablas de contenido:** Si detectas una tabla de contenidos (generalmente al inicio del documento), represéntala como una lista Markdown jerárquica (`-` u `1.`). Preserva la indentación para subsecciones. **Omite por completo los números de página** y deja únicamente los títulos/subtítulos. Si no es claramente una lista o está muy fragmentada, marca `[Tabla de contenidos: descripción]`.
                            4. **Imágenes y diagramas:**
                               - Para fotos o ilustraciones: insértalas como `[Imagen: descripción objetiva y concisa del contenido]`.
                               - Para diagramas, flujogramas o gráficos: genera una representación en formato Mermaid lo más fiel posible. Si no es viable, genera una representación en ASCII o, si eso tampoco es viable, usa `[Diagrama: descripción breve]`.
                            5. **Formato estricto:** Devuelve SOLO texto Markdown válido. No incluyas conversaciones, explicaciones, metadatos, notas al margen ni código fuera del contenido extraído. Si un elemento no se puede interpretar, omítelo o marca claramente `[No reconocido]`.
                            6. **Idioma:** Conserva el idioma original del documento. Si es ambiguo, traduce al castellano (español de España) de forma natural.

                            Procede con la conversión ahora.
                        """
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_data}"},
                    }
                ],
            }
        ],
    }

    result: dict = {"text": None, "error": None, "generation_id": None,
                    "prompt_tokens": 0, "completion_tokens": 0}
    # Cliente httpx compartido: cerrarlo desde el hilo principal interrumpe el socket
    http_client = _httpx().Client(timeout=None)

    global _current_http_client, _current_generation_id
    with _current_lock:
        _current_http_client = http_client
        _current_generation_id = None

    def _do_request() -> None:
        try:
            current_max_tokens = payload["max_tokens"]

            while True:
                payload["max_tokens"] = current_max_tokens
                finish_reason: str | None = None
                chunks = []

                with http_client.stream(
                    "POST",
                    f"{LLM_BASE_URL}/chat/completions",
                    json=payload,
                    headers={"Authorization": "Bearer lm-studio"},
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:"):].strip()
                        if DEBUG:
                            print(f"\n  [DEBUG] {data_str}", flush=True)
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except (json.JSONDecodeError, KeyError):
                            continue
                        if result["generation_id"] is None:
                            result["generation_id"] = data.get("id")
                        # Capturar estadísticas de uso de tokens
                        usage = data.get("usage")
                        if usage:
                            result["prompt_tokens"] = usage.get("prompt_tokens", 0) or 0
                            result["completion_tokens"] = usage.get("completion_tokens", 0) or 0
                        choice = (data.get("choices") or [{}])[0]
                        delta = choice.get("delta", {})
                        content = delta.get("content")
                        if content:
                            chunks.append(content)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]

                if finish_reason != "length":
                    # Respuesta completa o error del modelo: salir del bucle
                    break

                # El modelo cortó por límite de tokens: duplicar y reintentar
                current_max_tokens *= 2
                print(
                    f"\n  [tokens] Límite alcanzado ({current_max_tokens // 2} tokens). "
                    f"Reintentando con {current_max_tokens}...",
                    flush=True,
                )
                # Reiniciar el generation_id para que el hilo principal lo actualice
                # con el id de la nueva petición
                result["generation_id"] = None

            result["text"] = "".join(chunks)
        except (_httpx().HTTPError, OSError) as exc:
            result["error"] = exc

    thread = threading.Thread(target=_do_request, daemon=True)
    thread.start()

    deadline = STREAM_CHUNK_TIMEOUT
    while deadline > 0 and thread.is_alive():
        thread.join(timeout=0.1)
        deadline -= 0.1
        # Propagar el generation_id al estado global en cuanto esté disponible
        if result["generation_id"] is not None:
            with _current_lock:
                _current_generation_id = result["generation_id"]

    if thread.is_alive():
        _cancel_current_request()
        raise TimeoutError(
            f"La petición al LLM superó el límite de {STREAM_CHUNK_TIMEOUT}s sin completarse"
        )

    with _current_lock:
        _current_http_client = None
        _current_generation_id = None
    try:
        http_client.close()
    except OSError:
        pass

    # Si la petición fue cancelada externamente (Escape o timeout ya gestionado), ignorar el error
    if skip_page_requested.is_set():
        raise SkipPageError("Página saltada por el usuario")
    if stop_requested.is_set():
        raise InterruptedError("Petición cancelada por el usuario")

    if result["error"] is not None:
        raise result["error"]

    text = result["text"] or ""

    # Eliminar el bloque de metadatos al inicio (delimitado por ---).
    # Acepta espacios/tabuladores tras los delimitadores y bloque al final del texto.
    text = re.sub(r"^---[ \t]*\n.*?---[ \t]*(?:\n|$)", "", text, flags=re.DOTALL)
    text = text.strip()

    # Si tras eliminar el bloque no queda contenido útil, devolver cadena vacía
    # para que el llamador pueda decidir si escribe o no la página.
    return text, result["prompt_tokens"], result["completion_tokens"]


def get_last_processed_page(markdown_path: Path) -> int:
    """Devuelve el número de la última página procesada en el Markdown, o 0 si no hay ninguna."""
    content = markdown_path.read_text(encoding="utf-8")
    matches = re.findall(r"^## Página (\d+)", content, flags=re.MULTILINE)
    if matches:
        return max(int(m) for m in matches)
    return 0


def get_missing_pages(markdown_path: Path) -> list[int]:
    """Devuelve lista (1-based) de páginas que faltan en el rango [1, max_found].

    Solo busca huecos dentro del rango ya procesado, no las páginas pendientes al final.
    """
    content = markdown_path.read_text(encoding="utf-8")
    found = {int(m) for m in re.findall(r"^## Página (\d+)", content, flags=re.MULTILINE)}
    if not found:
        return []
    max_found = max(found)
    return [p for p in range(1, max_found + 1) if p not in found]


def _insert_page_into_markdown(markdown_path: Path, page_number: int, text: str) -> None:
    """Inserta el bloque '## Página N' en la posición correcta dentro del Markdown.

    Busca el primer encabezado '## Página M' con M > page_number y coloca el nuevo
    bloque justo antes. Si no hay ninguno posterior, lo añade al final del fichero.
    """
    content = markdown_path.read_text(encoding="utf-8")

    # Localizar la posición del primer '## Página M' con M > page_number
    pattern = re.compile(r"^(## Página (\d+))", re.MULTILINE)
    insert_pos: int | None = None
    for m in pattern.finditer(content):
        if int(m.group(2)) > page_number:
            insert_pos = m.start()
            break

    block = f"## Página {page_number}\n\n{text}\n\n" if text else f"## Página {page_number}\n\nSin contenido.\n\n"

    if insert_pos is None:
        # Añadir al final asegurándonos de que hay exactamente una línea en blanco de separación
        new_content = content.rstrip("\n") + "\n\n" + block
    else:
        new_content = content[:insert_pos] + block + content[insert_pos:]

    markdown_path.write_text(new_content, encoding="utf-8")


def _process_pages(
    title: str,
    markdown_path: Path,
    total_pages: int,
    start_page: int,
    file_mode: str,
    get_image_bytes: Callable[[int], bytes],
) -> float:
    """Bucle común de procesado de páginas: llama al LLM y escribe el Markdown.

    get_image_bytes(page_number) debe devolver los bytes PNG de la página indicada.

    Si el fichero ya existía (file_mode == "a"), primero intenta recuperar las páginas
    hueco (omitidas por errores en ejecuciones previas) e insertarlas en su posición.
    """
    page_times: list[float] = []
    error_pages: list[int] = []
    global _total_prompt_tokens, _total_completion_tokens

    # ── Fase 1: recuperar páginas hueco ──────────────────────────────────────
    if file_mode == "a":
        missing = get_missing_pages(markdown_path)
        if missing:
            print(f"\n  Páginas hueco detectadas: {missing}")
            print("  Intentando recuperarlas antes de continuar...\n")
            recovered = 0
            for page_num in list(missing):
                if stop_requested.is_set():
                    break
                page_number = page_num - 1  # convertir a 0-based

                t_start = time.monotonic()
                done_event = threading.Event()

                def _display_timer_gap(pn: int = page_num) -> None:
                    while not done_event.wait(timeout=1.0):
                        elapsed_time = time.monotonic() - t_start
                        print(
                            f"\r  [hueco] Página {pn}/{total_pages} — llamando al LLM... {_fmt(elapsed_time)}",
                            end="", flush=True,
                        )

                image_bytes = get_image_bytes(page_number)
                text = ""
                print(f"  [hueco] Página {page_num}/{total_pages} — llamando al LLM...", end="", flush=True)
                timer_thread = threading.Thread(target=_display_timer_gap, daemon=True)
                timer_thread.start()

                try:
                    text, pt, ct = call_llm(image_bytes)
                    with _tokens_lock:
                        _total_prompt_tokens += pt
                        _total_completion_tokens += ct
                except SkipPageError:
                    elapsed = time.monotonic() - t_start
                    done_event.set()
                    timer_thread.join()
                    skip_page_requested.clear()
                    print(f"\r  [hueco] Página {page_num}/{total_pages} — OMITIDA ({_fmt(elapsed)})")
                    _insert_page_into_markdown(markdown_path, page_num, "Página omitida.")
                    continue
                except InterruptedError:
                    done_event.set()
                    timer_thread.join()
                    break
                except (TimeoutError, OSError, Exception) as e:
                    elapsed = time.monotonic() - t_start
                    done_event.set()
                    timer_thread.join()
                    print(f"\r  [hueco] Página {page_num}/{total_pages} — ERROR ({_fmt(elapsed)}) — {e}")
                    error_pages.append(page_num)
                    continue
                finally:
                    done_event.set()

                elapsed = time.monotonic() - t_start
                page_times.append(elapsed)
                recovered += 1
                print(f"\r  [hueco] Página {page_num}/{total_pages} — OK ({_fmt(elapsed)})")
                _insert_page_into_markdown(markdown_path, page_num, text)

            if recovered:
                print(f"\n  {recovered} página(s) hueco recuperada(s).\n")

    # ── Fase 2: bucle principal (páginas nuevas desde start_page) ────────────
    with markdown_path.open(file_mode if file_mode == "w" else "a", encoding="utf-8") as md_file:
        if file_mode == "w":
            md_file.write(f"# {title}\n\n")

        consecutive_errors = 0

        for page_number in range(start_page, total_pages):
            if stop_requested.is_set():
                break

            image_bytes = get_image_bytes(page_number)

            t_start = time.monotonic()
            done_event = threading.Event()

            def _display_timer(pn: int = page_number) -> None:
                while not done_event.wait(timeout=1.0):
                    elapsed_time = time.monotonic() - t_start
                    print(f"\r  Página {pn + 1}/{total_pages} — llamando al LLM... {_fmt(elapsed_time)}",
                          end="", flush=True)

            print(f"  Página {page_number + 1}/{total_pages} — llamando al LLM...", end="", flush=True)
            timer_thread = threading.Thread(target=_display_timer, daemon=True)
            timer_thread.start()

            try:
                text, pt, ct = call_llm(image_bytes)
                with _tokens_lock:
                    _total_prompt_tokens += pt
                    _total_completion_tokens += ct
                consecutive_errors = 0
            except SkipPageError:
                elapsed = time.monotonic() - t_start
                done_event.set()
                timer_thread.join()
                skip_page_requested.clear()
                print(f"\r  Página {page_number + 1}/{total_pages} — OMITIDA ({_fmt(elapsed)})")
                md_file.write(f"## Página {page_number + 1}\n\nPágina omitida.\n\n")
                md_file.flush()
                continue
            except InterruptedError:
                done_event.set()
                timer_thread.join()
                break
            except (TimeoutError, OSError, Exception) as e:
                elapsed = time.monotonic() - t_start
                done_event.set()
                timer_thread.join()
                consecutive_errors += 1
                error_pages.append(page_number + 1)
                print(f"\r  Página {page_number + 1}/{total_pages} — ERROR ({_fmt(elapsed)}) — {e}")
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    print(f"\n  {MAX_CONSECUTIVE_ERRORS} errores consecutivos. Deteniendo el proceso...")
                    break
                continue
            finally:
                done_event.set()

            elapsed = time.monotonic() - t_start
            page_times.append(elapsed)

            pages_done = len(page_times)
            pages_left = total_pages - (start_page + pages_done)
            avg = sum(page_times) / pages_done
            eta = avg * pages_left

            print(f"\r  Página {page_number + 1}/{total_pages} — OK ({_fmt(elapsed)}) — "
                  f"media {_fmt(avg)}/pág — estimado restante: {_fmt(eta)}")

            if text:
                md_file.write(f"## Página {page_number + 1}\n\n{text}\n\n")
            else:
                md_file.write(f"## Página {page_number + 1}\n\nSin contenido.\n\n")
                print(f"  Página {page_number + 1}/{total_pages} — sin contenido.")
            md_file.flush()

    pages_processed = len(page_times)
    print(f"\n  {pages_processed} página(s) procesada(s) correctamente.")
    if error_pages:
        print(f"  {len(error_pages)} página(s) no procesada(s) por error: {error_pages}")
    print()
    return sum(page_times)


def convert_pdf_to_images(pdf_path: Path, output_base: Path) -> float:
    """Convierte cada página de un PDF en una imagen PNG en memoria y la envía al LLM."""
    slug = slugify(pdf_path.stem)
    markdown_path = output_base / f"{slug}.md"

    doc = _fitz().open(str(pdf_path))
    total_pages = len(doc)

    if markdown_path.exists():
        last_page = get_last_processed_page(markdown_path)
        if last_page >= total_pages and not get_missing_pages(markdown_path):
            print(f"Saltando (ya completo): {pdf_path.name}  →  {markdown_path}\n")
            doc.close()
            return 0.0
        start_page = last_page
        file_mode = "a"
        print(f"Reanudando: {output_base}/{pdf_path.name}")
        print(f"Markdown:   {markdown_path}\n")
    else:
        start_page = 0
        file_mode = "w"
        print(f"Procesando: {output_base}/{pdf_path.name}")
        print(f"Markdown:   {markdown_path}\n")

    def get_image_bytes(page_number: int) -> bytes:
        page = doc[page_number]
        long_side = max(page.rect.width, page.rect.height)
        scale = MAX_LONG_SIDE / long_side
        mat = _fitz().Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")

    elapsed = _process_pages(pdf_path.stem, markdown_path, total_pages, start_page, file_mode, get_image_bytes)
    doc.close()
    return elapsed


def process_image_dir(dir_path: Path, output_base: Path) -> float:
    """Procesa todas las imágenes PNG/JPEG de un subdirectorio como si fuera un proyecto."""
    slug = slugify(dir_path.name)
    markdown_path = output_base / f"{slug}.md"

    image_files = sorted(
        f for f in dir_path.iterdir()
        if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    if not image_files:
        return 0.0

    total_pages = len(image_files)

    if markdown_path.exists():
        last_page = get_last_processed_page(markdown_path)
        if last_page >= total_pages and not get_missing_pages(markdown_path):
            print(f"Saltando (ya completo): {dir_path.name}/  →  {markdown_path}\n")
            return 0.0
        start_page = last_page
        file_mode = "a"
        print(f"Reanudando: {output_base}/{dir_path.name}/")
        print(f"Markdown:   {markdown_path}\n")
    else:
        start_page = 0
        file_mode = "w"
        print(f"Procesando: {output_base}/{dir_path.name}/")
        print(f"Markdown:   {markdown_path}\n")

    def get_image_bytes(page_number: int) -> bytes:
        img_path = image_files[page_number]
        # Reescalar con fitz para respetar MAX_LONG_SIDE igual que con los PDFs
        doc = _fitz().open(str(img_path))
        page = doc[0]
        long_side = max(page.rect.width, page.rect.height)
        scale = MAX_LONG_SIDE / long_side
        mat = _fitz().Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        doc.close()
        return pix.tobytes("png")

    return _process_pages(dir_path.name, markdown_path, total_pages, start_page, file_mode, get_image_bytes)


def _select_model() -> None:
    """Selector interactivo agrupado por proveedor (LM Studio → Ollama → Splash).

    Asigna las globales LLM_MODEL, LLM_PROVIDER y LLM_BASE_URL con el modelo elegido.
    En modo no interactivo (pipe/redirección) usa automáticamente el primer modelo
    cargado (LM Studio → Ollama) o el primer modelo de la lista. En modo interactivo
    muestra la lista agrupada por proveedor con numeración continua 1..N; Enter vacío
    usa el primer modelo cargado o el primer modelo de la lista, q conserva ningún
    modelo seleccionado y un número inválido re-pregunta.

    Si no se asigna ningún modelo, main() termina con error.
    """
    global LLM_MODEL, LLM_PROVIDER, LLM_BASE_URL

    # Reiniciar las selecciones: si el usuario cancela o no hay modelos válidos,
    # las globales se quedan vacías para que main() termine con error.
    LLM_MODEL = ""
    LLM_PROVIDER = ""

    providers = _fetch_providers()

    # Aplanar la lista por proveedor en un listado global con numeración continua
    sections: list[dict] = []
    flat: list[dict] = []

    for info in providers:
        nombre = info["nombre"]
        cargado = info["modelo_cargado"]
        restantes = [m for m in info["modelos"] if m != cargado]
        seccion = {"nombre": nombre, "base_url": info["base_url"],
                   "desde": len(flat) + 1, "modelos": []}
        if cargado:
            seccion["modelos"].append((cargado, True))
        seccion["modelos"].extend((m, False) for m in restantes)
        for modelo, es_cargado in seccion["modelos"]:
            flat.append({
                "proveedor": nombre,
                "base_url": info["base_url"],
                "modelo": modelo,
                "cargado": es_cargado,
            })
        sections.append(seccion)

    def _usar(entry: dict) -> None:
        """Asigna las globales de modelo elegido y lo muestra."""
        global LLM_MODEL, LLM_PROVIDER, LLM_BASE_URL
        LLM_PROVIDER = entry["proveedor"]
        LLM_BASE_URL = entry["base_url"]
        LLM_MODEL = entry["modelo"]
        print(f"  Usando modelo: {LLM_MODEL} ({LLM_PROVIDER})")

    def _primer_cargado() -> dict | None:
        """Devuelve el primer modelo cargado (LM Studio → Ollama → Splash)."""
        for entry in flat:
            if entry["cargado"]:
                return entry
        return None

    if not flat:
        return  # ningún proveedor tiene modelos válidos: main() terminará con error

    is_tty = sys.stdin.isatty()

    if not is_tty:
        # Modo no interactivo: cargado (LM Studio → Ollama) o primer modelo
        _usar(_primer_cargado() or flat[0])
        return

    # Modo interactivo: mostrar la lista agrupada por proveedor y pedir selección
    separador = "-" * 80
    for seccion in sections:
        print(separador)
        print(f"  {seccion['nombre']}")
        print(separador)
        if not seccion["modelos"]:
            print("  no disponible")
        for i, (modelo, es_cargado) in enumerate(seccion["modelos"]):
            num = seccion["desde"] + i
            marca = "  (cargado)" if es_cargado else ""
            print(f"  {num}\t{modelo}{marca}")
    print(separador)

    total = len(flat)

    while True:
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            print("  Elige número: ", end="", flush=True)
            choice = ""
            while True:
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                if ready:
                    ch = sys.stdin.read(1)
                    if ch in ("\n", "\r"):  # Enter → confirmar
                        print()  # salto de línea tras el prompt
                        break
                    if ch in ("q", "Q"):  # q para salir sin cambiar modelo
                        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                        return  # Mantener LLM_MODEL de .env
                    if ch in ("\x7f", "\b"):  # retroceso: borrar último carácter
                        if choice:
                            choice = choice[:-1]
                            sys.stdout.write("\b \b")  # sobrescribir carácter en pantalla
                        continue
                    choice += ch
                    sys.stdout.write(ch)  # eco manual (setcbreak no hace eco)
                    sys.stdout.flush()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

        # Enter vacío → usar modelo cargado (LM Studio → Ollama) o primer modelo
        if not choice.strip():
            _usar(_primer_cargado() or flat[0])
            return

        # Debe ser un número válido
        try:
            num = int(choice.strip())
        except ValueError:
            continue

        if num < 1 or num > total:
            continue

        _usar(flat[num - 1])
        return


def main() -> None:
    # ── Selección de modelo desde los proveedores ─────────────────────────────
    _select_model()

    if not LLM_MODEL:
        print("Error: no se ha seleccionado ningún modelo.")
        sys.exit(1)

    # ── Parsear argumentos de línea de comandos ───────────────────────────────
    parser = argparse.ArgumentParser(
        description="LLM OCR — Extrae texto de PDFs e imágenes usando un LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "directorio",
        nargs="?",
        default=None,
        metavar="DIRECTORIO",
        help="Directorio con los archivos a procesar (por defecto: directorio actual)",
    )
    args = parser.parse_args()

    # Prioridad: argumento CLI > variable de entorno DATOS_DIR > directorio actual
    if args.directorio is not None:
        datos_dir = Path(args.directorio).resolve()
    elif os.getenv("DATOS_DIR"):
        datos_dir = Path(os.environ["DATOS_DIR"]).resolve()
    else:
        datos_dir = Path.cwd()

    if not datos_dir.is_dir():
        print(f"Error: el directorio '{datos_dir}' no existe.")
        sys.exit(1)

    # ── Configurar log tee: toda la salida va a consola y al fichero de log ──
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_name = f"llm-ocr-{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
    log_path = LOGS_DIR / log_name
    log_file = open(log_path, "w", encoding="utf-8")  # noqa: SIM115
    _original_stdout = sys.stdout
    _original_stderr = sys.stderr
    tee_out = _TeeWriter(sys.stdout, log_file)
    sys.stdout = tee_out  # type: ignore[assignment]
    sys.stderr = tee_out  # type: ignore[assignment]

    try:
        _main_inner(datos_dir)
    finally:
        sys.stdout = _original_stdout
        sys.stderr = _original_stderr
        tee_out.close_log()
        print(f"Log guardado en: {log_path}")


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _collect_items(root: Path) -> tuple[list[Path], list[Path]]:
    """Recorre root de forma recursiva y devuelve (pdf_files, image_dirs) ordenados.

    - pdf_files: todos los .pdf encontrados en cualquier nivel del árbol.
    - image_dirs: directorios que contienen directamente al menos un PNG/JPEG/JPG
      (se consideran "proyectos de imágenes" completos y no se procesan sus
      subdirectorios como proyectos independientes).
    """
    pdf_files: list[Path] = sorted(root.rglob("*.pdf"))

    image_dirs: list[Path] = []
    for dirpath in sorted(root.rglob("*")):
        if not dirpath.is_dir():
            continue
        if any(f.suffix.lower() in _IMAGE_EXTENSIONS for f in dirpath.iterdir() if f.is_file()):
            image_dirs.append(dirpath)

    return pdf_files, image_dirs


def _main_inner(datos_dir: Path) -> None:
    """Lógica principal del programa (ejecutada bajo el tee de log)."""
    _print_banner()
    print(f"Modelo:     {LLM_MODEL} ({LLM_PROVIDER})\n")
    pdf_files, image_dirs = _collect_items(datos_dir)

    if not pdf_files and not image_dirs:
        print(f"No se encontraron archivos PDF ni directorios con imágenes en '{datos_dir}'.")
        return

    total = len(pdf_files) + len(image_dirs)
    print(
        f"Se encontraron {len(pdf_files)} PDF(s) y {len(image_dirs)} directorio(s) con imágenes ({total} proyecto(s) en total).")
    print("Pulsa Escape en cualquier momento para detener el procesamiento o S para omitir una página.\n")

    listener = threading.Thread(target=_keyboard_listener, daemon=True)
    listener.start()

    total_elapsed = 0.0

    for pdf_path in pdf_files:
        if stop_requested.is_set():
            break
        total_elapsed += convert_pdf_to_images(pdf_path, pdf_path.parent)

    for dir_path in image_dirs:
        if stop_requested.is_set():
            break
        total_elapsed += process_image_dir(dir_path, dir_path.parent)

    # Restaurar el terminal si el listener sigue vivo (salida normal)
    if not stop_requested.is_set():
        _listener_exit.set()
    listener.join(timeout=1)

    if stop_requested.is_set():
        print("\nProcesamiento detenido por el usuario.")

    # Resumen de uso de tokens
    with _tokens_lock:
        pt = _total_prompt_tokens
        ct = _total_completion_tokens
    if pt or ct:
        print(f"  Tokens de entrada (prompt):  {pt:,}")
        print(f"  Tokens de salida (completion): {ct:,}")
        print(f"  Tokens totales:                {pt + ct:,}")

    if total_elapsed > 0:
        print()
        print(f"  Tiempo total de procesamiento: {_fmt(total_elapsed)}")

    print()


if __name__ == "__main__":
    main()
