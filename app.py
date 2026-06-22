from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from analysis_engine import analizar

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"
ALLOWED_EXTENSIONS = {"csv"}
MAX_FILE_SIZE = 12 * 1024 * 1024

# Los resultados permanecen disponibles solo durante este tiempo para que el
# navegador pueda cargar las imágenes y el usuario pueda descargar el Excel.
# En el VPS puedes cambiarlo con RESULT_TTL_SECONDS.
RESULT_TTL_SECONDS = int(os.environ.get("RESULT_TTL_SECONDS", "600"))

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY", "solo-desarrollo-cambia-esta-clave"
)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def extension_permitida(nombre: str) -> bool:
    return "." in nombre and nombre.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def eliminar_carpeta(ruta: Path) -> None:
    """Elimina una carpeta temporal sin interrumpir la aplicación."""
    shutil.rmtree(ruta, ignore_errors=True)


def programar_eliminacion(ruta: Path, segundos: int = RESULT_TTL_SECONDS) -> None:
    """Programa la eliminación automática de un resultado temporal."""
    temporizador = threading.Timer(segundos, eliminar_carpeta, args=(ruta,))
    temporizador.daemon = True
    temporizador.start()


def limpiar_temporales_antiguos() -> None:
    """Elimina restos antiguos incluso si el proceso se reinició."""
    limite = time.time() - RESULT_TTL_SECONDS

    # Los uploads no deberían sobrevivir a una petición. Se eliminan todos los
    # que lleven más de 10 minutos para cubrir cierres inesperados.
    for directorio in UPLOAD_DIR.iterdir():
        if directorio.is_dir() and directorio.stat().st_mtime < limite:
            eliminar_carpeta(directorio)

    for directorio in RESULT_DIR.iterdir():
        if directorio.is_dir() and directorio.stat().st_mtime < limite:
            eliminar_carpeta(directorio)


def identificador_valido(valor: str) -> bool:
    return len(valor) == 12 and all(c in "0123456789abcdef" for c in valor)


@app.before_request
def limpieza_preventiva() -> None:
    limpiar_temporales_antiguos()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/analizar")
def analizar_archivo():
    archivo = request.files.get("archivo")

    if archivo is None or not archivo.filename:
        flash("Selecciona un archivo CSV antes de continuar.", "error")
        return redirect(url_for("index"))

    if not extension_permitida(archivo.filename):
        flash("El archivo debe estar en formato CSV.", "error")
        return redirect(url_for("index"))

    identificador = uuid.uuid4().hex[:12]
    nombre_original = archivo.filename
    nombre_seguro = secure_filename(nombre_original) or "encuesta.csv"
    carpeta_trabajo = UPLOAD_DIR / identificador
    carpeta_resultado = RESULT_DIR / identificador
    ruta_csv = carpeta_trabajo / nombre_seguro

    carpeta_trabajo.mkdir(parents=True, exist_ok=True)

    try:
        archivo.save(ruta_csv)
        resultado = analizar(ruta_csv)
        salida_generada = Path(resultado["carpeta_salida"])

        eliminar_carpeta(carpeta_resultado)
        shutil.move(str(salida_generada), str(carpeta_resultado))

        archivos = sorted(
            p.name for p in carpeta_resultado.iterdir() if p.is_file()
        )

        # El CSV original se elimina inmediatamente después del análisis.
        eliminar_carpeta(carpeta_trabajo)

        # Los resultados se borran automáticamente después del tiempo indicado.
        programar_eliminacion(carpeta_resultado)

        return render_template(
            "resultados.html",
            identificador=identificador,
            archivos=archivos,
            nombre_original=nombre_original,
            resumen=resultado["resumen"],
            tablas=resultado["tablas"],
            imagenes=resultado["imagenes"],
            tiempo_disponible_minutos=max(1, RESULT_TTL_SECONDS // 60),
        )

    except Exception as exc:
        eliminar_carpeta(carpeta_trabajo)
        eliminar_carpeta(carpeta_resultado)
        flash(f"No se pudo analizar el archivo: {exc}", "error")
        return redirect(url_for("index"))


@app.get("/ver/<identificador>/<nombre>")
def ver_resultado(identificador: str, nombre: str):
    if not identificador_valido(identificador):
        abort(404)

    carpeta = RESULT_DIR / identificador
    if not carpeta.exists():
        abort(404)

    return send_from_directory(
        carpeta,
        secure_filename(nombre),
        as_attachment=False,
    )


@app.get("/resultados/<identificador>/<nombre>")
def descargar_resultado(identificador: str, nombre: str):
    if not identificador_valido(identificador):
        abort(404)

    carpeta = RESULT_DIR / identificador
    if not carpeta.exists():
        abort(404)

    return send_from_directory(
        carpeta,
        secure_filename(nombre),
        as_attachment=True,
    )


@app.errorhandler(413)
def archivo_demasiado_grande(_error):
    flash("El archivo supera el tamaño máximo permitido de 12 MB.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
