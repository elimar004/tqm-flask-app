# Analizador TQM en Flask

La aplicación permite subir un CSV exportado de Google Forms y muestra en el navegador:

- número de estudiantes y variables Likert;
- promedios por dimensión e ítem;
- alfa de Cronbach;
- PCA;
- superficie escalar de satisfacción/permanencia;
- campo vectorial `F = grad(S)`;
- punto y dirección de mayor crecimiento;
- factores originales que más contribuyen a esa dirección;
- gráficos y tablas descargables.

## Instalación en Windows

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abre `http://127.0.0.1:5000`.

## Interpretación

Cada estudiante es un vector de respuestas Likert. Las variables predictoras se reducen a dos componentes mediante PCA. Sobre esas coordenadas se estima una función escalar de satisfacción y permanencia `S(PC1, PC2)`. El campo mostrado es su gradiente.

La dirección de mayor crecimiento se calcula buscando la mayor magnitud de `grad(S)` dentro de la zona ocupada por la muestra. Luego esa dirección se proyecta de vuelta a las variables originales para identificar qué factores aportan más.

Con muestras pequeñas, el resultado es exploratorio y no causal.
