"""
Analisis multivariable de encuesta Likert - Ingeniería Industrial USIL

Qué hace:
1) Limpia y convierte respuestas Likert a números 1-5.
2) Representa a cada estudiante como un vector.
3) Calcula estadística descriptiva y alfa de Cronbach.
4) Construye puntajes por dimensión.
5) Reduce los vectores a 2 dimensiones con PCA.
6) Estima un campo escalar de satisfacción/permanencia.
7) Calcula su gradiente y dibuja el campo vectorial.
8) Exporta tablas y gráficos.

Uso:
    python analisis_tqm.py "ruta/archivo.csv"

Dependencias:
    pip install pandas numpy matplotlib scikit-learn openpyxl
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

SECCIONES_PREDICTORAS = {
    "Factores laborales y económicos":
        "Factores laborales y económicos:",

    "Factores vocacionales e intereses personales":
        "Factores vocacionales e intereses personales:",

    "Factores familiares y sociales":
        "Factores familiares y sociales:",

    "Factores institucionales y características de USIL":
        "Factores institucionales y características de USIL:",

    "Oportunidades ofrecidas por USIL":
        "Oportunidades ofrecidas por USIL:",
}

SECCION_RESULTADO = {
    "Estabilidad de elección académica":
        "Estabilidad de elección académica:"
}


def normalizar_texto(valor) -> str:
    """Normaliza texto para comparar respuestas aunque tengan tildes o espacios."""
    import unicodedata

    if pd.isna(valor):
        return ""

    texto = str(valor).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        caracter for caracter in texto
        if not unicodedata.combining(caracter)
    )
    texto = re.sub(r"\s+", " ", texto)
    return texto


def extraer_likert(valor) -> float:
    """Convierte respuestas Likert textuales o numéricas a valores entre 1 y 5."""
    texto = normalizar_texto(valor)

    if not texto:
        return np.nan

    mapa = {
        # Escala de influencia
        "no influyo nada": 1.0,
        "influyo poco": 2.0,
        "influyo de manera regular": 3.0,
        "influyo bastante": 4.0,
        "influyo mucho": 5.0,

        # Escala de acuerdo
        "totalmente en desacuerdo": 1.0,
        "en desacuerdo": 2.0,
        "ni de acuerdo ni en desacuerdo": 3.0,
        "de acuerdo": 4.0,
        "totalmente de acuerdo": 5.0,
    }

    if texto in mapa:
        return mapa[texto]

    # Respaldo para respuestas como "5", "5 - Influyó mucho", etc.
    coincidencia = re.search(r"(?<!\d)([1-5])(?!\d)", texto)
    if coincidencia:
        return float(coincidencia.group(1))

    return np.nan


def nombre_corto(columna: str) -> str:
    """Obtiene el texto dentro de corchetes para tablas y gráficos."""
    coincidencia = re.search(r"\[(.*?)\]\s*$", columna)
    return coincidencia.group(1) if coincidencia else columna


def alpha_cronbach(datos: pd.DataFrame) -> float:
    """Calcula alfa de Cronbach. Requiere al menos dos ítems."""
    x = datos.dropna(axis=0, how="any")
    k = x.shape[1]
    if k < 2 or x.shape[0] < 2:
        return np.nan

    var_items = x.var(axis=0, ddof=1).sum()
    var_total = x.sum(axis=1).var(ddof=1)

    if var_total == 0:
        return np.nan

    return float((k / (k - 1)) * (1 - var_items / var_total))


def kernel_regression_2d(
    puntos: np.ndarray,
    valores: np.ndarray,
    resolucion: int = 35,
    bandwidth: float | None = None,
):
    """
    Estima una superficie escalar suave S(x,y) mediante regresión kernel
    Nadaraya-Watson. El gradiente de S forma el campo vectorial.
    """
    x, y = puntos[:, 0], puntos[:, 1]
    margen_x = max(0.4, 0.12 * (x.max() - x.min() + 1e-9))
    margen_y = max(0.4, 0.12 * (y.max() - y.min() + 1e-9))

    gx = np.linspace(x.min() - margen_x, x.max() + margen_x, resolucion)
    gy = np.linspace(y.min() - margen_y, y.max() + margen_y, resolucion)
    X, Y = np.meshgrid(gx, gy)

    if bandwidth is None:
        # Regla práctica estable para muestras pequeñas.
        dispersion = np.mean(np.std(puntos, axis=0, ddof=1))
        bandwidth = max(0.55, dispersion * (len(puntos) ** (-1 / 6)))

    dx = X[..., None] - x
    dy = Y[..., None] - y
    pesos = np.exp(-(dx**2 + dy**2) / (2 * bandwidth**2))
    suma_pesos = pesos.sum(axis=2)

    Z = (pesos * valores).sum(axis=2) / np.where(
        suma_pesos > 1e-10, suma_pesos, np.nan
    )

    dZ_dy, dZ_dx = np.gradient(Z, gy, gx)
    return X, Y, Z, dZ_dx, dZ_dy, bandwidth


def guardar_grafico_promedios(promedios: pd.Series, salida: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    promedios.sort_values().plot(kind="barh", ax=ax)
    ax.set_xlabel("Promedio Likert (1-5)")
    ax.set_ylabel("Factor")
    ax.set_title("Promedio de influencia por ítem")
    ax.set_xlim(1, 5)
    fig.tight_layout()
    fig.savefig(salida, dpi=220)
    plt.close(fig)


def guardar_grafico_dimensiones(promedios: pd.Series, salida: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    promedios.sort_values().plot(kind="barh", ax=ax)
    ax.set_xlabel("Promedio Likert (1-5)")
    ax.set_ylabel("Dimensión")
    ax.set_title("Promedio por dimensión")
    ax.set_xlim(1, 5)
    fig.tight_layout()
    fig.savefig(salida, dpi=220)
    plt.close(fig)


def guardar_pareto(promedios: pd.Series, salida: Path) -> None:
    orden = promedios.sort_values(ascending=False)
    peso = orden / orden.sum()
    acumulado = peso.cumsum() * 100

    fig, ax1 = plt.subplots(figsize=(13, 7))
    posiciones = np.arange(len(orden))
    ax1.bar(posiciones, orden.values)
    ax1.set_ylabel("Promedio Likert")
    ax1.set_xticks(posiciones)
    ax1.set_xticklabels(orden.index, rotation=75, ha="right", fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(posiciones, acumulado.values, marker="o")
    ax2.axhline(80, linestyle="--")
    ax2.set_ylabel("Porcentaje acumulado (%)")
    ax2.set_ylim(0, 105)

    ax1.set_title("Diagrama de Pareto exploratorio de factores")
    fig.tight_layout()
    fig.savefig(salida, dpi=220)
    plt.close(fig)


def guardar_campo_vectorial(
    puntos: np.ndarray,
    resultados: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    salida: Path,
) -> None:
    magnitud = np.sqrt(U**2 + V**2)
    escala = np.nanpercentile(magnitud, 90)
    if not np.isfinite(escala) or escala == 0:
        escala = 1.0

    U_normal = U / escala
    V_normal = V / escala

    fig, ax = plt.subplots(figsize=(10, 8))
    contorno = ax.contourf(X, Y, Z, levels=15)
    fig.colorbar(contorno, ax=ax, label="Satisfacción/permanencia estimada")

    salto = max(1, X.shape[0] // 18)
    ax.quiver(
        X[::salto, ::salto],
        Y[::salto, ::salto],
        U_normal[::salto, ::salto],
        V_normal[::salto, ::salto],
        angles="xy",
    )

    dispersion = ax.scatter(
        puntos[:, 0],
        puntos[:, 1],
        c=resultados,
        edgecolors="black",
        s=65,
    )
    fig.colorbar(dispersion, ax=ax, label="Puntaje observado")
    ax.set_xlabel("Componente principal 1")
    ax.set_ylabel("Componente principal 2")
    ax.set_title(
        "Campo vectorial: dirección de máximo aumento\n"
        "de satisfacción y permanencia"
    )
    fig.tight_layout()
    fig.savefig(salida, dpi=240)
    plt.close(fig)


def analizar(ruta_csv: str | Path) -> dict:
    ruta_csv = Path(ruta_csv)
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_csv}")

    # sep=None permite detectar automáticamente coma, punto y coma u otro separador.
    df_original = pd.read_csv(
        ruta_csv,
        encoding="utf-8-sig",
        sep=None,
        engine="python",
    )

    # Eliminar filas completamente vacías.
    df = df_original.dropna(how="all").copy()

    print(f"Filas originales detectadas: {len(df_original)}")
    print(f"Columnas detectadas: {len(df_original.columns)}")

    # Excluir únicamente a quienes no aceptaron participar.
    columna_consentimiento = next(
        (
            c for c in df.columns
            if "aceptas participar" in normalizar_texto(c)
        ),
        None,
    )

    if columna_consentimiento is not None:
        consentimiento = df[columna_consentimiento].map(normalizar_texto)

        # Acepta "Sí", "Si", "Sí, acepto", "Acepto", etc.
        acepto = consentimiento.str.contains(
            r"(^|\b)(si|acepto)(\b|$)",
            regex=True,
            na=False,
        )

        print(f"Respuestas con consentimiento: {int(acepto.sum())}")
        df = df.loc[acepto].copy()

    prefijos = (
        list(SECCIONES_PREDICTORAS.values())
        + list(SECCION_RESULTADO.values())
    )

    columnas_likert = [
        columna
        for columna in df.columns
        if any(
            str(columna).strip().startswith(prefijo)
            for prefijo in prefijos
        )
    ]

    print(f"Columnas Likert detectadas: {len(columnas_likert)}")

    if not columnas_likert:
        raise ValueError(
            "No se detectaron preguntas Likert. "
            "Verifica que los encabezados correspondan a las dimensiones esperadas."
        )

    # Convertir todas las respuestas de todos los estudiantes.
    likert = df[columnas_likert].apply(
        lambda columna: columna.map(extraer_likert)
    )

    conteo_por_estudiante = likert.notna().sum(axis=1)

    # Una fila se acepta si tiene por lo menos 80 % de las preguntas Likert.
    minimo_respuestas = max(1, int(np.ceil(len(columnas_likert) * 0.80)))
    filas_validas = conteo_por_estudiante >= minimo_respuestas

    print(f"Mínimo de respuestas requerido: {minimo_respuestas}")
    print("Respuestas Likert válidas por fila:")
    print(conteo_por_estudiante.to_string())
    print(f"Estudiantes válidos detectados: {int(filas_validas.sum())}")

    df = df.loc[filas_validas].reset_index(drop=True)
    likert = likert.loc[filas_validas].reset_index(drop=True)

    n = len(likert)
    if n == 0:
        raise ValueError(
            "No se encontraron estudiantes con suficientes respuestas Likert."
        )

    salida = ruta_csv.parent / "resultados_tqm"
    salida.mkdir(exist_ok=True)

    # Matriz/vector de cada estudiante.
    matriz_vectores = likert.copy()
    matriz_vectores.columns = [nombre_corto(c) for c in matriz_vectores.columns]
    matriz_vectores.insert(0, "Estudiante", np.arange(1, n + 1))

    # Estadística por ítem.
    resumen_items = pd.DataFrame(
        {
            "Promedio": likert.mean(),
            "Desviación estándar": likert.std(ddof=1),
            "Mínimo": likert.min(),
            "Máximo": likert.max(),
            "Respuestas válidas": likert.count(),
        }
    )
    resumen_items.index = [nombre_corto(c) for c in resumen_items.index]
    resumen_items.index.name = "Ítem"

    # Puntajes por dimensión.
    puntajes_dimensiones = pd.DataFrame(index=likert.index)
    alfa_filas = []

    for dimension, prefijo in {
        **SECCIONES_PREDICTORAS,
        **SECCION_RESULTADO,
    }.items():
        cols = [c for c in likert.columns if c.startswith(prefijo)]
        bloque = likert[cols]
        puntajes_dimensiones[dimension] = bloque.mean(axis=1)
        alfa_filas.append(
            {
                "Dimensión": dimension,
                "Número de ítems": len(cols),
                "Alfa de Cronbach": alpha_cronbach(bloque),
            }
        )

    puntajes_dimensiones.insert(0, "Estudiante", np.arange(1, n + 1))
    confiabilidad = pd.DataFrame(alfa_filas)

    # Variables predictoras y resultado.
    columnas_predictoras = [
        c
        for c in likert.columns
        if any(c.startswith(p) for p in SECCIONES_PREDICTORAS.values())
    ]
    columnas_resultado = [
        c
        for c in likert.columns
        if any(c.startswith(p) for p in SECCION_RESULTADO.values())
    ]

    X_original = likert[columnas_predictoras].copy()
    y = likert[columnas_resultado].mean(axis=1)

    # Imputación simple por mediana, únicamente para permitir el análisis.
    X_completo = X_original.fillna(X_original.median())
    y_completo = y.fillna(y.median())

    resultados_pca = pd.DataFrame()
    cargas_pca = pd.DataFrame()
    resumen_modelo = pd.DataFrame()
    crecimiento_maximo = pd.DataFrame()
    resumen_gradiente = {
        "disponible": False,
        "mensaje": "No fue posible calcular el campo vectorial.",
    }

    if n >= 5 and X_completo.shape[1] >= 2:
        escalador = StandardScaler()
        X_estandar = escalador.fit_transform(X_completo)

        pca = PCA(n_components=2)
        coordenadas = pca.fit_transform(X_estandar)

        resultados_pca = pd.DataFrame(
            {
                "Estudiante": np.arange(1, n + 1),
                "PC1": coordenadas[:, 0],
                "PC2": coordenadas[:, 1],
                "Resultado_satisfaccion": y_completo.values,
            }
        )

        cargas_pca = pd.DataFrame(
            pca.components_.T,
            index=[nombre_corto(c) for c in columnas_predictoras],
            columns=["Carga_PC1", "Carga_PC2"],
        )
        cargas_pca.index.name = "Ítem"

        Xg, Yg, Zg, Ug, Vg, bandwidth = kernel_regression_2d(
            coordenadas, y_completo.to_numpy()
        )
        guardar_campo_vectorial(
            coordenadas,
            y_completo.to_numpy(),
            Xg,
            Yg,
            Zg,
            Ug,
            Vg,
            salida / "campo_vectorial_gradiente.png",
        )

        # Punto donde la magnitud del gradiente es máxima. Para evitar bordes
        # artificiales, se restringe a la caja ocupada por los estudiantes.
        magnitud = np.sqrt(Ug**2 + Vg**2)
        mascara = (
            np.isfinite(magnitud)
            & (Xg >= coordenadas[:, 0].min())
            & (Xg <= coordenadas[:, 0].max())
            & (Yg >= coordenadas[:, 1].min())
            & (Yg <= coordenadas[:, 1].max())
        )
        magnitud_valida = np.where(mascara, magnitud, np.nan)
        indice_plano = int(np.nanargmax(magnitud_valida))
        fila_max, col_max = np.unravel_index(indice_plano, magnitud.shape)
        gradiente_pca = np.array([Ug[fila_max, col_max], Vg[fila_max, col_max]])
        magnitud_max = float(magnitud[fila_max, col_max])

        # Proyecta la dirección del gradiente del plano PCA al espacio de
        # variables estandarizadas. Valores positivos indican qué respuestas
        # deberían aumentar en la dirección local de mayor crecimiento.
        direccion_original = pca.components_.T @ gradiente_pca
        crecimiento_maximo = pd.DataFrame({
            "Factor": [nombre_corto(c) for c in columnas_predictoras],
            "Contribución direccional": direccion_original,
        }).sort_values("Contribución direccional", ascending=False)
        crecimiento_maximo["Sentido"] = np.where(
            crecimiento_maximo["Contribución direccional"] > 0,
            "Aumentar",
            "Disminuir",
        )

        principales = crecimiento_maximo.head(5)
        resumen_gradiente = {
            "disponible": True,
            "pc1": float(gradiente_pca[0]),
            "pc2": float(gradiente_pca[1]),
            "magnitud": magnitud_max,
            "punto_pc1": float(Xg[fila_max, col_max]),
            "punto_pc2": float(Yg[fila_max, col_max]),
            "valor_superficie": float(Zg[fila_max, col_max]),
            "principales": principales.to_dict(orient="records"),
            "mensaje": (
                "La flecha de mayor magnitud representa el aumento local más rápido "
                "del puntaje estimado de satisfacción y permanencia dentro del plano PCA."
            ),
        }

        resumen_modelo = pd.DataFrame(
            {
                "Métrica": [
                    "Número de estudiantes",
                    "Número de variables predictoras",
                    "Varianza explicada PC1 (%)",
                    "Varianza explicada PC2 (%)",
                    "Varianza acumulada PC1+PC2 (%)",
                    "Ancho de banda kernel",
                ],
                "Valor": [
                    n,
                    X_completo.shape[1],
                    pca.explained_variance_ratio_[0] * 100,
                    pca.explained_variance_ratio_[1] * 100,
                    pca.explained_variance_ratio_.sum() * 100,
                    bandwidth,
                ],
            }
        )
    else:
        resumen_modelo = pd.DataFrame(
            {
                "Métrica": ["Advertencia"],
                "Valor": [
                    "Se requieren al menos 5 respuestas válidas para PCA y campo vectorial."
                ],
            }
        )

    # Gráficos descriptivos.
    guardar_grafico_promedios(
        resumen_items["Promedio"], salida / "promedios_por_item.png"
    )
    promedios_dimensiones = (
        puntajes_dimensiones.drop(columns="Estudiante").mean().sort_values()
    )
    guardar_grafico_dimensiones(
        promedios_dimensiones, salida / "promedios_por_dimension.png"
    )
    guardar_pareto(resumen_items["Promedio"], salida / "pareto_factores.png")

    # Exportación.
    archivo_excel = salida / "analisis_tqm_resultados.xlsx"
    with pd.ExcelWriter(archivo_excel, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Datos_limpios", index=False)
        matriz_vectores.to_excel(writer, sheet_name="Vectores_estudiantes", index=False)
        resumen_items.to_excel(writer, sheet_name="Resumen_items")
        puntajes_dimensiones.to_excel(
            writer, sheet_name="Puntajes_dimensiones", index=False
        )
        confiabilidad.to_excel(writer, sheet_name="Alfa_Cronbach", index=False)
        resultados_pca.to_excel(writer, sheet_name="Coordenadas_PCA", index=False)
        cargas_pca.to_excel(writer, sheet_name="Cargas_PCA")
        resumen_modelo.to_excel(writer, sheet_name="Resumen_modelo", index=False)
        crecimiento_maximo.to_excel(writer, sheet_name="Mayor_gradiente", index=False)

    print(f"Respuestas válidas detectadas: {n}")
    print(f"Resultados guardados en: {salida.resolve()}")

    tabla_dimensiones = (
        puntajes_dimensiones.drop(columns="Estudiante")
        .agg(["mean", "std"])
        .T
        .reset_index()
        .rename(columns={"index": "Dimensión", "mean": "Promedio", "std": "Desviación estándar"})
        .sort_values("Promedio", ascending=False)
    )
    tabla_items = resumen_items.reset_index().sort_values("Promedio", ascending=False)

    return {
        "carpeta_salida": salida,
        "resumen": {
            "n_estudiantes": n,
            "n_variables": int(len(columnas_likert)),
            "mejor_dimension": tabla_dimensiones.iloc[0].to_dict() if not tabla_dimensiones.empty else {},
            "gradiente": resumen_gradiente,
        },
        "tablas": {
            "dimensiones": tabla_dimensiones.round(3).to_dict(orient="records"),
            "items": tabla_items.head(15).round(3).to_dict(orient="records"),
            "cronbach": confiabilidad.round(3).to_dict(orient="records"),
            "pca": resumen_modelo.round(3).to_dict(orient="records"),
        },
        "imagenes": [
            nombre for nombre in [
                "campo_vectorial_gradiente.png",
                "promedios_por_dimension.png",
                "promedios_por_item.png",
                "pareto_factores.png",
            ] if (salida / nombre).exists()
        ],
    }


def main() -> None:
    if len(sys.argv) < 2:
        print('Uso: python analisis_tqm.py "archivo.csv"')
        raise SystemExit(1)

    try:
        analizar(sys.argv[1])
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
