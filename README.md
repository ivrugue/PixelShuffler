# PixelShuffler: Transferencia de estilo mediante reordenamiento continuo de píxeles

[![Paper](https://img.shields.io/badge/Paper-ICIP%202025-blue)](https://ieeexplore.ieee.org/document/11084515)
[![Repositorio original](https://img.shields.io/badge/Fork%20de-OmarSZamzam%2FPixelShuffler-lightgrey)](https://github.com/OmarSZamzam/PixelShuffler)
[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ivrugue/PixelShuffler/blob/main/notebook_didactico.ipynb)

**Autores de este trabajo (Procesamiento de Imágenes Digitales):** Adrián Gutiérrez Roldán, José Luis Rabadán Morejón e Iván Ruiz Guerra.

Este repositorio es una bifurcación (*fork*) ampliada del proyecto oficial [**OmarSZamzam/PixelShuffler**](https://github.com/OmarSZamzam/PixelShuffler), correspondiente al artículo:

> [**PixelShuffler: A Simple Image Translation Through Pixel Rearrangement**](https://ieeexplore.ieee.org/document/11084515)  
> Omar Zamzam — *2025 IEEE International Conference on Image Processing (ICIP)*, pp. 1360–1365.

## Descripción general

**PixelShuffler** aborda la transferencia de estilo artístico reordenando de forma continua los píxeles de la imagen de estilo $S$ para alinearlos con la estructura de la imagen de contenido $C$, sin sintetizar colores nuevos ni requerir preentrenamiento previo. Una red ligera de tipo **U-Net** estima un campo vectorial de desplazamientos que deforma la imagen de estilo guiada principalmente por la maximización de la **Información Mutua Global**.

Sobre la implementación base del autor, este repositorio incorpora un **cuaderno didáctico interactivo**, una versión ampliada del script de consola (`style_transfer_v2.py`), nuevas funciones de coste y regularización, optimizaciones de rendimiento, herramientas de visualización del campo de deformación y un *benchmark* experimental sistemático sobre COCO y WikiArt.

<div align="center">
  <img src="Figures/Demonstration.gif" alt="Demostración de PixelShuffler" width="600"/>
</div>

## Resumen de aportaciones propias

Frente al repositorio original, se han incorporado las siguientes mejoras y extensiones:

- **Entorno interactivo y modular (`notebook_didactico.ipynb`):** Refactorización del flujo monolítico de `style_transfer.py` en funciones independientes, con explicaciones teóricas paso a paso, visualización de la evolución por épocas, mapas de calor, campos vectoriales (*quiver*), curvas de convergencia y animaciones interactivas.
- **Parametrización dinámica de la función de coste:** Desacoplamiento de los cinco pesos de pérdida ($\alpha, \beta, \gamma, \delta, \lambda$), lo que permite activar, combinar o anular selectivamente cada término sin evaluaciones innecesarias.
- **Matrices de Gram optimizadas (`gram_style_loss_rapida`):** Integración en el flujo principal de la pérdida de estilo por correlación de Gram (presente en `utils.py` pero sin enlazar en el script original), precargando y congelando VGG-19 una única vez en GPU para evitar reinstanciar la red en cada época.
- **Regularización espacial del campo de desplazamiento:** Conexión de `GradEnergyLoss` (1.er orden) y `BendingEnergyLoss` (2.º orden) de `networks/deform_losses.py` sobre el mapa `ddf` para suavizar el movimiento de los píxeles.
- **Pérdida de consistencia de luminancia (`luminance_loss`):** Función de coste propia basada en el error $L_1$ sobre el canal de luminancia perceptual, diseñada para corregir las inversiones de brillo provocadas por la invariancia estadística de la Información Mutua.
- **Banco de pruebas reproducible:** *Benchmark* automatizado en tres etapas sobre COCO y WikiArt con registro incremental en CSV y cálculo de FID global.
- **Script CLI y módulo ampliado (`style_transfer_v2.py`):** Reescritura del script principal con la configuración óptima por defecto para ejecución por consola (parejas $1 \times 1$ o matrices $N \times M$) o importación como módulo en Python.

## Estructura del repositorio

```text
PixelShuffler/
├── notebook_didactico.ipynb   # Cuaderno principal: explicación paso a paso, visualización y benchmark
├── style_transfer_v2.py       # Script CLI y módulo ampliado con nuestras aportaciones y soporte de matrices NxM
├── style_transfer.py          # Script CLI original (configuración base del artículo)
├── utils.py                   # Carga/preprocesamiento de imágenes, semilla, DVF->DDF y pérdidas de estilo
├── networks/
│   ├── networks.py            # Definiciones de arquitecturas de registro (RegUNet, LocalNet, GlobalNetRigid)
│   └── deform_losses.py       # Regularización espacial del campo (GradEnergyLoss y BendingEnergyLoss)
├── examples/                  # Imágenes de muestra para pruebas rápidas (contenido y estilo)
├── resultados/
│   ├── resultados_etapa1.csv  # Métricas de la Etapa 1 (cribado One-at-a-Time)
│   ├── resultados_etapa2.csv  # Métricas de la Etapa 2 (cruce factorial dirigido)
│   ├── resultados_etapa3.csv  # Métricas de la Etapa 3 (validación final 512x512)
│   └── cruces_imagenes/       # 36 cruces COCO x WikiArt generados y mosaico cruces_propios.png
├── Figures/                   # Figuras demostrativas heredadas del repositorio original
├── main.tex                   # Memoria del proyecto en LaTeX
├── referencias.bib            # Bibliografía en formato BibTeX
└── requirements.txt           # Dependencias base de Python
```

## Instalación de dependencias

Se recomienda Python 3.10+ y una **GPU compatible con CUDA** (por ejemplo, una Tesla T4 en Google Colab; una ejecución a $512 \times 512$ px y $1000$ épocas tarda $\approx 3{,}3$ min en T4). Si no se dispone de GPU, el código se ejecutará en CPU con tiempos significativamente mayores.

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/ivrugue/PixelShuffler
   cd PixelShuffler
   ```

2. **(Opcional, recomendado) Crear y activar un entorno virtual:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate    # En Windows: .venv\Scripts\activate
   ```

3. **Instalar las dependencias base** (suficientes para `style_transfer.py` y `style_transfer_v2.py`):
   ```bash
   pip install -r requirements.txt
   ```

4. **Instalar las dependencias adicionales del cuaderno didáctico** (necesarias para `torchinfo`, descarga en *streaming* de COCO/WikiArt, registro en CSV y cálculo del FID):
   ```bash
   pip install torchinfo datasets pandas requests pytorch-fid
   ```

## Cómo abrir y usar `notebook_didactico.ipynb`

El cuaderno interactivo es la herramienta principal para estudiar el método paso a paso y reproducir los experimentos. Está organizado en bloques autocontenidos que se ejecutan secuencialmente de arriba abajo (explicación de la arquitectura y funciones de coste, visualización de la evolución y del campo vectorial, *benchmark* experimental en tres etapas y casos de estudio).

### Opción A: Google Colab (recomendada)

1. Abre el cuaderno directamente desde el botón superior (**Abrir en Google Colab**) o mediante el enlace: [https://colab.research.google.com/github/ivrugue/PixelShuffler/blob/main/notebook_didactico.ipynb](https://colab.research.google.com/github/ivrugue/PixelShuffler/blob/main/notebook_didactico.ipynb)  
   *(o sube el archivo `notebook_didactico.ipynb` manualmente a Colab)*.
2. Activa la aceleración por hardware: **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU** (por ejemplo, T4).
3. Ejecuta la primera celda de código (*Configuración del entorno*), que clona el repositorio automáticamente, cambia al directorio `PixelShuffler` e instala todas las dependencias necesarias.
4. Ejecuta las celdas siguientes en orden de arriba abajo. En Colab, el cuaderno monta Google Drive automáticamente para guardar los resultados del *benchmark* de forma persistente y permitir reanudar ejecuciones interrumpidas.

### Opción B: Entorno local (Jupyter / VS Code)

1. Completa los pasos de la sección [Instalación de dependencias](#instalación-de-dependencias) e instala también Jupyter si no lo tienes (`pip install jupyterlab`).
2. Inicia Jupyter desde la raíz del repositorio clonado:
   ```bash
   jupyter lab notebook_didactico.ipynb
   # o bien: jupyter notebook notebook_didactico.ipynb
   ```
   *(También puedes abrir `notebook_didactico.ipynb` directamente en VS Code seleccionando el intérprete Python del entorno virtual).*
3. **Importante:** como ya te encuentras dentro de la carpeta del repositorio con las dependencias instaladas, **omite o comenta la primera celda** (`!git clone ...`, `%cd PixelShuffler` y `%pip install ...`) y comienza la ejecución en la celda de importación de módulos. En local, los CSV del *benchmark* se guardan automáticamente en `resultados/`.

## Ejecución por línea de comandos e importación en Python

### Script mejorado: `style_transfer_v2.py`

`style_transfer_v2.py` traslada a consola toda la arquitectura modular del cuaderno didáctico (matrices de Gram rápidas con VGG-19 precargada, regularización `grad`/`bending`, pérdida de luminancia $L_1$ y semilla reproducible), utilizando por defecto la **configuración óptima obtenida en la Etapa 3** de nuestra experimentación.

Además de procesar una pareja individual ($1 \times 1$), acepta múltiples rutas en `--content` y `--style` para generar automáticamente todas las combinaciones ($N \times M$):

- **Modo guardado (por defecto):** guarda cada resultado como `<contenido>__<estilo>.jpg` en `--output_dir`. Si se procesa más de una pareja, genera también una figura comparativa en `--output_dir/matriz_resultados.jpg`.
- **Modo interactivo (`--show`):** muestra en pantalla la comparativa (*Contenido*, *Estilo*, *Resultado*) o la matriz $N \times M$ mediante Matplotlib sin guardar archivos en disco.
- **Uso como módulo:** también puede importarse directamente en otros scripts (`from style_transfer_v2 import style_transfer, ejecutar_cruces`) para obtener los tensores resultantes en memoria.

#### Argumentos disponibles

| Argumento | Por defecto | Descripción |
| :--- | :--- | :--- |
| `--content` | *(Obligatorio)* | Una o varias rutas a imágenes de contenido $C$ (separadas por espacio). |
| `--style` | *(Obligatorio)* | Una o varias rutas a imágenes de estilo $S$ (separadas por espacio). |
| `--epochs` | `1000` | Número de épocas de optimización. |
| `--size` | `512` | Resolución cuadrada de trabajo en píxeles ($H \times W$). |
| `--lr` | `3e-3` | Tasa de aprendizaje del optimizador Adam. |
| `--alpha_mi` | `1.0` | Peso $\alpha$ de la Información Mutua Global ($\mathcal{L}_{\text{MI}}$). |
| `--beta_lpips` | `10.0` | Peso $\beta$ de la pérdida perceptual estructural LPIPS ($\mathcal{L}_{\text{LPIPS}}$). |
| `--gamma_style` | `2.5` | Peso $\gamma$ de la pérdida de estilo ($\mathcal{L}_{\text{Estilo}}$). |
| `--style_mode` | `gram` | Modo de pérdida de estilo: `gram` o `adain`. |
| `--delta_reg` | `0.002` | Peso $\delta$ de la regularización espacial del campo `ddf` ($\mathcal{L}_{\text{Reg}}$). |
| `--reg_mode` | `grad` | Modo de regularización espacial: `grad` o `bending`. |
| `--lambda_lum` | `5.0` | Peso $\lambda$ de la pérdida de consistencia de luminancia $L_1$ ($\mathcal{L}_{\text{Lum}}$). |
| `--seed` | `42` | Semilla aleatoria para reproducibilidad (se fija antes de cada pareja). |
| `--output_dir` | `.` | Carpeta donde guardar las imágenes resultantes y `matriz_resultados.jpg`. |
| `--show` | `False` | Si se incluye el flag, muestra las imágenes por pantalla sin guardarlas en disco. |

#### Ejemplos de comandos

- **Ejecución estándar con la configuración óptima validada (Etapa 3):**  
  *(Genera `plaza_espana__grito.jpg` en el directorio actual).*
  ```bash
  python style_transfer_v2.py --content examples/plaza_espana.jpg --style examples/grito.jpg
  ```

- **Prueba rápida a resolución media ($256 \times 256$, $500$ épocas) guardando en una carpeta específica:**
  ```bash
  python style_transfer_v2.py \
      --content examples/leon.jpg \
      --style examples/noche_estrellada.jpg \
      --size 256 \
      --epochs 500 \
      --output_dir salidas/
  ```

- **Matriz $N \times M$ con múltiples contenidos y estilos (guarda los cruces y `matriz_resultados.jpg`):**
  ```bash
  python style_transfer_v2.py \
      --content examples/persona_duotono.png examples/leon.jpg examples/catedral_san_basilio.jpg \
      --style examples/grabado.jpg examples/noche_estrellada.jpg examples/comic.jpg \
      --output_dir salidas_matriz/
  ```

- **Visualización directa en pantalla sin escribir archivos en disco:**
  ```bash
  python style_transfer_v2.py \
      --content examples/plaza_espana.jpg \
      --style examples/grito.jpg \
      --show
  ```

- **Reproducir la configuración base del artículo original desde `style_transfer_v2.py`:**
  ```bash
  python style_transfer_v2.py \
      --content examples/plaza_espana.jpg \
      --style examples/grito.jpg \
      --style_mode adain \
      --gamma_style 0.01 \
      --delta_reg 0.0 \
      --lambda_lum 0.0
  ```

### Script original del repositorio: `style_transfer.py`

Para reproducir la ejecución original heredada sin nuestras extensiones (sin matrices de Gram optimizadas, regularización del campo ni pérdida de luminancia), el repositorio conserva `style_transfer.py`, que guarda el resultado en `Stylized.jpg`:

```bash
python style_transfer.py \
    --content examples/plaza_espana.jpg \
    --style examples/grito.jpg \
    --losses MI LPIPS Style \
    --epochs 1000 \
    --size 512
```