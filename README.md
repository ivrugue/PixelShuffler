# PixelShuffler: Transferencia de estilo mediante reordenamiento continuo de píxeles

[![Paper](https://img.shields.io/badge/Paper-ICIP%202025-blue)](https://ieeexplore.ieee.org/document/11084515)
[![Repositorio original](https://img.shields.io/badge/Fork%20de-OmarSZamzam%2FPixelShuffler-lightgrey)](https://github.com/OmarSZamzam/PixelShuffler)

Este repositorio es una bifurcación (*fork*) ampliada del proyecto oficial [**OmarSZamzam/PixelShuffler**](https://github.com/OmarSZamzam/PixelShuffler), correspondiente al artículo:

> **PixelShuffler: A Simple Image Translation Through Pixel Rearrangement**  
> Omar Zamzam — *2025 IEEE International Conference on Image Processing (ICIP)*, pp. 1360–1365.  
> [[Artículo en IEEE Xplore]](https://ieeexplore.ieee.org/document/11084515) · [[Repositorio original]](https://github.com/OmarSZamzam/PixelShuffler)

**Autores de este trabajo (Procesamiento de Imágenes Digitales):** Adrián Gutiérrez Roldán, José Luis Rabadán Morejón e Iván Ruiz Guerra.

<div align="center">
  <img src="Figures/Demonstration.gif" alt="Demostración de PixelShuffler" width="600"/>
</div>

---

## Descripción general

**PixelShuffler** aborda la transferencia de estilo artístico reordenando de forma continua los píxeles de la imagen de estilo $S$ para alinearlos con la estructura de la imagen de contenido $C$, sin sintetizar colores nuevos ni requerir preentrenamiento previo. Una red ligera de tipo **U-Net** ($\approx 1{,}25\text{ M}$ de parámetros) estima un campo vectorial de desplazamientos $D(x, y) = (\Delta x, \Delta y)$ que deforma la imagen de estilo mediante interpolación bilineal diferenciable, guiada principalmente por la maximización de la **Información Mutua Global**.

Sobre la implementación base del autor, este repositorio incorpora un **cuaderno didáctico interactivo**, nuevas funciones de coste y regularización, optimizaciones de rendimiento, herramientas de visualización del campo de deformación y un *benchmark* experimental sistemático sobre COCO y WikiArt.

---

## Resumen de aportaciones propias

Frente al repositorio original, se han incorporado las siguientes mejoras y extensiones:

- **Entorno interactivo y modular (`notebook_didactico.ipynb`):** Refactorización del flujo monolítico de `style_transfer.py` en funciones independientes (`cargar_img`, `crear_unet`, `crear_warp_layer`, `crear_optimizador`, `calcular_total_loss` y `style_transfer` con soporte para *callbacks*), con explicaciones teóricas paso a paso.
- **Parametrización dinámica de la función de coste:** Desacoplamiento de los cinco pesos de pérdida ($\alpha_{\text{MI}}, \beta_{\text{LPIPS}}, \gamma_{\text{Estilo}}, \delta_{\text{Reg}}, \lambda_{\text{Lum}}$), lo que permite activar, combinar o anular selectivamente cada término sin evaluaciones innecesarias.
- **Matrices de Gram optimizadas (`gram_style_loss_rapida`):** Integración en el flujo principal de la pérdida de estilo por correlación de Gram (presente en `utils.py` pero sin enlazar en el script original), precargando y congelando VGG-19 una única vez en GPU para evitar reinstanciar la red en cada época.
- **Regularización espacial del campo de desplazamiento:** Conexión de `GradEnergyLoss` (1.er orden) y `BendingEnergyLoss` (2.º orden) de `networks/deform_losses.py` sobre el mapa `ddf` para suavizar el movimiento de los píxeles y evitar estiramientos o pliegues bruscos.
- **Pérdida de consistencia de luminancia (`luminance_loss`):** Función de coste propia basada en el error $L_1$ sobre el canal de luminancia perceptual ($Y = 0{,}299R + 0{,}587G + 0{,}114B$), diseñada para corregir las inversiones de brillo provocadas por la invariancia estadística de la Información Mutua.
- **Monitorización y visualización del movimiento:** Registro de épocas intermedias mediante observador (`crear_observador_evolucion` y `obtener_etapas_logaritmicas`), visualización conjunta de la imagen deformada, mapa de calor de magnitud y campo vectorial *quiver* (`visualizar_evolucion_y_campo`), así como curvas de convergencia en escala `symlog` (`visualizar_convergencia`).
- **Banco de pruebas reproducible y métricas:** Descarga en *streaming* de subconjuntos filtrados de COCO y WikiArt (`preparar_datasets`), motor de ejecución automatizado con registro incremental en CSV y reanudación (`ejecutar_benchmark`), cálculo exacto de **FID global** mediante SVD (`_features_inception` y `_calcular_fid`) y generación de matrices de cruces (`mostrar_matriz_cruces`).
- **Script CLI ampliado (`style_transfer_v2.py`):** *(Próximamente)* Reescritura de `style_transfer.py` para trasladar a línea de comandos las nuevas funciones de coste y la configuración óptima obtenida en la experimentación.

---

## Estructura del repositorio

```text
PixelShuffler/
├── notebook_didactico.ipynb   # Cuaderno principal: explicación paso a paso, visualización y benchmark
├── style_transfer.py          # Script CLI original (configuración base del artículo)
├── style_transfer_v2.py       # (Planificado) Script CLI reescrito con nuestras aportaciones
├── utils.py                   # Carga/preprocesamiento de imágenes, semilla, DVF->DDF y pérdidas de estilo
├── networks/
│   ├── networks.py            # Definiciones de arquitecturas de registro (RegUNet, LocalNet, GlobalNetRigid)
│   └── deform_losses.py       # Regularización espacial del campo (GradEnergyLoss y BendingEnergyLoss)
├── examples/                  # 10 imágenes de muestra para pruebas rápidas (contenido y estilo)
├── resultados/
│   ├── resultados_etapa1.csv  # Métricas de la Etapa 1 (cribado One-at-a-Time)
│   ├── resultados_etapa2.csv  # Métricas de la Etapa 2 (cruce factorial dirigido)
│   ├── resultados_etapa3.csv  # Métricas de la Etapa 3 (validación final 512x512)
│   └── cruces_imagenes/       # 36 cruces COCO x WikiArt generados y mosaico cruces_propios.png
├── Figures/                   # Figuras demostrativas heredadas del repositorio original
├── main.tex                   # Memoria del proyecto en LaTeX
├── referencias.bib            # Bibliografía en formato BibTeX
├── instrucciones.tex          # Plantilla e indicaciones originales del trabajo
└── requirements.txt           # Dependencias base de Python
```

---

## Instalación de dependencias

Se recomienda Python 3.10+ y una **GPU compatible con CUDA** (por ejemplo, una Tesla T4 en Google Colab; una ejecución a $512 \times 512$ px y $1000$ épocas tarda $\approx 3{,}3$ min en T4). Si no se dispone de GPU, el código se ejecutará en CPU con tiempos significativamente mayores.

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/ivrugue/PixelShuffler.git
   cd PixelShuffler
   ```

2. **(Opcional, recomendado) Crear y activar un entorno virtual:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # En Windows: .venv\Scripts\activate
   ```

3. **Instalar las dependencias base** (suficientes para los scripts de consola):
   ```bash
   pip install -r requirements.txt
   ```

4. **Instalar las dependencias adicionales del cuaderno didáctico** (necesarias para `torchinfo.summary`, descarga en *streaming* de COCO/WikiArt, registro en CSV y cálculo del FID):
   ```bash
   pip install torchinfo datasets pandas requests pytorch-fid
   ```

---

## Cómo abrir y usar `notebook_didactico.ipynb`

El cuaderno interactivo es la forma principal y más completa de utilizar el proyecto.

### Opción A: Google Colab (recomendada)

1. Abre el cuaderno directamente en Colab desde GitHub:  
   `https://colab.research.google.com/github/ivrugue/PixelShuffler/blob/main/notebook_didactico.ipynb`  
   *(o sube el archivo `notebook_didactico.ipynb` manualmente a Colab)*.
2. Activa la aceleración por hardware: **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU** (por ejemplo, T4).
3. Ejecuta la primera celda de código (*Configuración del entorno*), que clona el repositorio automáticamente, cambia al directorio `PixelShuffler` e instala todas las dependencias necesarias.
4. Ejecuta las celdas siguientes en orden de arriba abajo.
   - El cuaderno detecta automáticamente Colab (`EN_COLAB = True`) y monta Google Drive para guardar los resultados del *benchmark* de forma persistente en `MyDrive/PixelShuffler_resultados` (permitiendo reanudar ejecuciones interrumpidas con `reanudar=True`).

### Opción B: Entorno local (Jupyter / VS Code)

1. Completa los pasos de la sección [Instalación de dependencias](#instalación-de-dependencias) e instala también Jupyter si no lo tienes (`pip install jupyterlab`).
2. Inicia Jupyter desde la raíz del repositorio clonado:
   ```bash
   jupyter lab notebook_didactico.ipynb
   # o bien: jupyter notebook notebook_didactico.ipynb
   ```
   *(También puedes abrir `notebook_didactico.ipynb` directamente en VS Code seleccionando el intérprete Python del entorno virtual).*
3. **Importante:** como ya te encuentras dentro de la carpeta del repositorio con las dependencias instaladas, **omite o comenta la primera celda** (`!git clone ...`, `%cd PixelShuffler` y `%pip install ...`) y comienza la ejecución en la celda de importación de módulos. En local, los CSV del *benchmark* se guardan automáticamente en `resultados/`.

### Flujo rápido dentro del cuaderno

- **Probar un par de imágenes propio:** Ejecuta las celdas de definición hasta `style_transfer` y las funciones de visualización; modifica `content_img_path` y `style_img_path` (por ejemplo, apuntando a `examples/`) y lanza `style_transfer(...)` pasando opcionalmente el observador creado con `crear_observador_evolucion`.
- **Inspeccionar resultados:** Usa `visualizar_evolucion_y_campo(hist_checkpoints)` para ver la deformación y el campo vectorial (*quiver*), y `visualizar_convergencia(hist_losses)` para analizar la curva de pérdida.
- **Reproducir experimentos o casos de estudio:** Ejecuta las celdas de `preparar_datasets` y `ejecutar_benchmark` para las Etapas 1–3, o edita `contenidos_propios` y `estilos_propios` al final del cuaderno para generar matrices personalizadas.

---

## Ejecución por línea de comandos

### Script mejorado: `style_transfer_v2.py`

> **Nota:** `style_transfer_v2.py` aún no se encuentra subido al repositorio; será la reescritura en consola de `style_transfer.py` incorporando todas las aportaciones del cuaderno didáctico con la **configuración óptima de la Etapa 3** como valores por defecto.

#### Argumentos disponibles

| Argumento | Por defecto | Descripción |
| :--- | :--- | :--- |
| `--content` | *(Obligatorio)* | Ruta a la imagen de contenido $C$. |
| `--style` | *(Obligatorio)* | Ruta a la imagen de estilo $S$. |
| `--output` | `Stylized.jpg` | Ruta del archivo de imagen resultante. |
| `--size` | `512` | Resolución cuadrada ($H \times W$) de entrada y salida. |
| `--epochs` | `1000` | Número de iteraciones de optimización. |
| `--lr` | `3e-3` | Tasa de aprendizaje del optimizador Adam. |
| `--alpha_MI` | `1.0` | Peso $\alpha$ de la pérdida de Información Mutua Global ($\mathcal{L}_{\text{MI}}$). |
| `--beta_LPIPS` | `10.0` | Peso $\beta$ de la distancia perceptual LPIPS ($\mathcal{L}_{\text{LPIPS}}$). |
| `--gamma_style` | `2.5` | Peso $\gamma$ de la pérdida de estilo ($\mathcal{L}_{\text{Estilo}}$). |
| `--delta_reg` | `0.002` | Peso $\delta$ de la regularización espacial del campo `ddf` ($\mathcal{L}_{\text{Reg}}$). |
| `--lambda_lum` | `5.0` | Peso $\lambda$ de la pérdida de consistencia de luminancia ($\mathcal{L}_{\text{Lum}}$). |
| `--style_mode` | `gram` | Formulación de estilo (`gram` o `adain`). |
| `--reg_mode` | `grad` | Tipo de regularización espacial (`grad` o `bending`). |

#### Ejemplos de comandos

- **Ejecución estándar con la configuración óptima validada (Etapa 3):**
  ```bash
  python style_transfer_v2.py --content examples/plaza_espana.jpg --style examples/grito.jpg
  ```

- **Prueba rápida a resolución media ($256 \times 256$, $500$ épocas) y ruta de salida personalizada:**
  ```bash
  python style_transfer_v2.py \
      --content examples/leon.jpg \
      --style examples/noche_estrellada.jpg \
      --size 256 \
      --epochs 500 \
      --output resultados/leon_noche_estrellada.jpg
  ```

- **Personalización de pesos de pérdida y modo de regularización:**
  ```bash
  python style_transfer_v2.py \
      --content examples/catedral_san_basilio.jpg \
      --style examples/grabado.jpg \
      --style_mode gram \
      --gamma_style 2.5 \
      --reg_mode grad \
      --delta_reg 0.002 \
      --lambda_lum 5.0 \
      --beta_LPIPS 10.0 \
      --lr 3e-3 \
      --output catedral_grabado.jpg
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

Mientras `style_transfer_v2.py` no esté disponible, también puedes ejecutar el script original heredado (sin matrices de Gram optimizadas, regularización del campo ni pérdida de luminancia), que guarda el resultado en `Stylized.jpg`:

```bash
python style_transfer.py \
    --content examples/plaza_espana.jpg \
    --style examples/grito.jpg \
    --losses MI LPIPS Style \
    --epochs 1000 \
    --size 512
```

---

## Cita

Si utilizas este método o parte de la implementación original, cita el artículo de Omar Zamzam:

```bibtex
@inproceedings{zamzam2025pixelshuffler,
  title={PixelShuffler: a simple image translation through pixel rearrangement},
  author={Zamzam, Omar},
  booktitle={2025 IEEE International Conference on Image Processing (ICIP)},
  pages={1360--1365},
  year={2025},
  organization={IEEE}
}
```
