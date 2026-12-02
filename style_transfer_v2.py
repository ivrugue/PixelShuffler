import argparse
import itertools
import os
import warnings

import lpips
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import VGG19_Weights, vgg19
from tqdm import tqdm

from monai.losses import GlobalMutualInformationLoss
from monai.networks.blocks import Warp
from monai.networks.nets import UNet
from networks.deform_losses import BendingEnergyLoss, GradEnergyLoss
from utils import (
    compute_style_loss,
    dvf_to_ddf,
    gram_matrix,
    load_image,
    set_seed,
    tensor_to_numpy,
)

# Silencia el aviso repetitivo de MONAI Warp
warnings.filterwarnings("ignore", message=".*Using PyTorch native grid_sample.*")

# Configuración de semilla y dispositivo
SEED = 42
set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. UTILIDADES DE CARGA, CONVERSIÓN Y VISUALIZACIÓN
# ==============================================================================


def cargar_img(img_path, size=512):
    return load_image(img_path, size).to(device)


def _tensor_a_uint8(t):
    """Convierte un tensor [1, 3, H, W] a array uint8 [H, W, 3]."""
    return (np.clip(tensor_to_numpy(t), 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _id_cruce(content_path, style_path):
    """Genera el identificador único '<contenido>__<estilo>' para nombrar cada resultado."""
    stem = lambda p: os.path.splitext(os.path.basename(str(p)))[0]
    return f"{stem(content_path)}__{stem(style_path)}"


def mostrar_img(lista_imgs, lista_titulos):
    plt.figure(figsize=(12, 4))
    for i in range(len(lista_imgs)):
        plt.subplot(1, len(lista_imgs), i + 1)
        img = tensor_to_numpy(lista_imgs[i])
        plt.imshow(img)
        plt.title(lista_titulos[i])
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 2. ARQUITECTURA Y OPTIMIZADOR
# ==============================================================================


def crear_unet():
    return UNet(
        spatial_dims=2,
        in_channels=6,
        out_channels=2,
        channels=(32, 64, 128, 128),
        strides=(2, 2, 2),
        num_res_units=3,
    ).to(device)


def apilar_canales(img1, img2):
    return torch.cat((img1, img2), dim=1)


def crear_warp_layer():
    return Warp("bilinear", "border").to(device)


def crear_optimizador(reg, lr=3e-3):
    return torch.optim.Adam(reg.parameters(), lr)


# ==============================================================================
# 3. FUNCIONES DE COSTE Y PÉRDIDAS
# ==============================================================================


_vgg_gram = None
def gram_style_loss_rapida(img1, img2):
    global _vgg_gram
    if _vgg_gram is None:
        _vgg_gram = vgg19(weights=VGG19_Weights.DEFAULT).features[:16].to(device).eval()
        for param in _vgg_gram.parameters():
            param.requires_grad = False
    gram1 = gram_matrix(_vgg_gram(img1))
    gram2 = gram_matrix(_vgg_gram(img2))
    return F.mse_loss(gram1, gram2)


def luminance_loss(img1, img2):
    lum1 = 0.299 * img1[:, 0:1] + 0.587 * img1[:, 1:2] + 0.114 * img1[:, 2:3]
    lum2 = 0.299 * img2[:, 0:1] + 0.587 * img2[:, 1:2] + 0.114 * img2[:, 2:3]
    return torch.nn.functional.l1_loss(lum1, lum2)


loss_fn_MI = GlobalMutualInformationLoss()
loss_fn_LPIPS = lpips.LPIPS(net="alex").to(device)
loss_fn_adain = compute_style_loss
loss_fn_gram = gram_style_loss_rapida
loss_fn_grad = GradEnergyLoss()
loss_fn_bending = BendingEnergyLoss()
loss_fn_lum = luminance_loss


def calcular_total_loss(
    fixed_image,
    style_image,
    moved_image,
    ddf,
    w,
    alpha_MI=1.0,
    beta_LPIPS=10.0,
    gamma_style=2.5,
    delta_reg=0.002,
    lambda_lum=5.0,
    style_mode="gram",
    reg_mode="grad",
):
    total_loss = 0

    if alpha_MI > 0:
        img_loss_MI = loss_fn_MI(moved_image, fixed_image)
        total_loss += alpha_MI * img_loss_MI

    if beta_LPIPS > 0:
        img_loss_LPIPS = loss_fn_LPIPS(moved_image, fixed_image).mean()
        total_loss += beta_LPIPS * w * img_loss_LPIPS

    if gamma_style > 0:
        loss_fn_style = loss_fn_gram if style_mode == "gram" else loss_fn_adain
        img_loss_style = loss_fn_style(moved_image, style_image)
        total_loss += gamma_style * w * img_loss_style

    if delta_reg > 0:
        loss_fn_reg = loss_fn_grad if reg_mode == "grad" else loss_fn_bending
        img_loss_reg = loss_fn_reg(ddf)
        total_loss += delta_reg * img_loss_reg

    if lambda_lum > 0:
        img_loss_lum = loss_fn_lum(moved_image, fixed_image)
        total_loss += lambda_lum * img_loss_lum

    return total_loss


# ==============================================================================
# 4. BUCLE PRINCIPAL DE TRANSFERENCIA DE ESTILO
# ==============================================================================


def style_transfer(
    content_img_path,
    style_img_path,
    size=512,
    epochs=1000,
    lr=3e-3,
    alpha_MI=1.0,
    beta_LPIPS=10.0,
    gamma_style=2.5,
    delta_reg=0.002,
    lambda_lum=5.0,
    style_mode="gram",
    reg_mode="grad",
    callback=None,
):
    # 1. Carga imágenes y preparación de tensores fijo (contenido) y móvil (estilo)
    content_image = cargar_img(content_img_path, size=size)
    style_image = cargar_img(style_img_path, size=size)
    moving_image_rigid = style_image.clone()
    fixed_image = content_image

    # 2. Instanciación de arquitectura, capa de deformación y optimizador
    warp_layer = crear_warp_layer()
    reg = crear_unet()
    opt = crear_optimizador(reg, lr=lr)

    # 3. Planificador lineal temporal y barra de progreso
    weight_decay = np.linspace(0, 1, epochs * 10)
    progress_bar = tqdm(range(epochs), leave=False)

    # 4. Bucle iterativo de optimización
    for i in progress_bar:
        opt.zero_grad()
        input_batch = apilar_canales(moving_image_rigid, fixed_image)
        dvf = reg(input_batch)
        ddf = dvf_to_ddf(dvf)
        moved_image = warp_layer(moving_image_rigid, ddf)

        total_loss = calcular_total_loss(
            fixed_image=fixed_image,
            style_image=style_image,
            moved_image=moved_image,
            ddf=ddf,
            w=weight_decay[i],
            alpha_MI=alpha_MI,
            beta_LPIPS=beta_LPIPS,
            gamma_style=gamma_style,
            delta_reg=delta_reg,
            lambda_lum=lambda_lum,
            style_mode=style_mode,
            reg_mode=reg_mode,
        )

        total_loss.backward()
        opt.step()

        if callback is not None:
            callback(i, moved_image, ddf, total_loss)

        progress_bar.set_description(f"Total Loss = {total_loss.item():.6f}")
        moving_image_rigid = moved_image.detach()

    return moved_image


# ==============================================================================
# 5. ORQUESTACIÓN DE LOTES / MATRICES E INTERFAZ DE CONSOLA
# ==============================================================================


def _generar_figura_matriz(contenidos, estilos, resultados_dict, size=512):
    """Construye la figura Matplotlib de la matriz N x M con originales en los bordes."""
    n_cont, n_est = len(contenidos), len(estilos)
    fig = plt.figure(figsize=(2.4 * (n_est + 1.2), 2.4 * (n_cont + 1.2)))
    gs = fig.add_gridspec(
        n_cont + 2,
        n_est + 2,
        width_ratios=[1.0, 0.14] + [1.0] * n_est,
        height_ratios=[1.0, 0.14] + [1.0] * n_cont,
        wspace=0.05,
        hspace=0.05,
    )

    # Fila superior: imágenes originales de estilo
    for j, ruta_s in enumerate(estilos):
        ax = fig.add_subplot(gs[0, j + 2])
        ax.imshow(_tensor_a_uint8(cargar_img(ruta_s, size=size)))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if j == 0:
            ax.set_ylabel("Estilo", fontsize=12, fontweight="bold", labelpad=8)

    # Columna izquierda (contenidos) + bloque interior (resultados)
    for i, ruta_c in enumerate(contenidos):
        ax_c = fig.add_subplot(gs[i + 2, 0])
        ax_c.imshow(_tensor_a_uint8(cargar_img(ruta_c, size=size)))
        ax_c.axis("off")
        if i == 0:
            ax_c.set_title("Contenido", fontsize=12, fontweight="bold", pad=6)

        for j, ruta_s in enumerate(estilos):
            res_tensor = resultados_dict[(ruta_c, ruta_s)]
            ax_res = fig.add_subplot(gs[i + 2, j + 2])
            ax_res.imshow(_tensor_a_uint8(res_tensor))
            ax_res.axis("off")

    return fig


def ejecutar_cruces(
    contenidos,
    estilos,
    size=512,
    epochs=1000,
    lr=3e-3,
    alpha_MI=1.0,
    beta_LPIPS=10.0,
    gamma_style=2.5,
    delta_reg=0.002,
    lambda_lum=5.0,
    style_mode="gram",
    reg_mode="grad",
    output_dir=".",
    show=False,
    seed=SEED,
):
    """
    Ejecuta una pareja (1x1) o una matriz de parejas (NxM).
    - Devuelve el diccionario {(ruta_c, ruta_s): tensor_resultado}.
    - Si show=True, muestra en pantalla sin guardar archivos.
    - Si show=False y output_dir no es None, guarda las imágenes en disco.
    """
    if isinstance(contenidos, (str, os.PathLike)):
        contenidos = [str(contenidos)]
    if isinstance(estilos, (str, os.PathLike)):
        estilos = [str(estilos)]

    parejas = list(itertools.product(contenidos, estilos))
    resultados = {}

    if not show and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    iterador = tqdm(parejas, desc="Procesando imágenes") if len(parejas) > 1 else parejas

    for ruta_c, ruta_s in iterador:
        if seed is not None:
            set_seed(seed)

        res = style_transfer(
            content_img_path=ruta_c,
            style_img_path=ruta_s,
            size=size,
            epochs=epochs,
            lr=lr,
            alpha_MI=alpha_MI,
            beta_LPIPS=beta_LPIPS,
            gamma_style=gamma_style,
            delta_reg=delta_reg,
            lambda_lum=lambda_lum,
            style_mode=style_mode,
            reg_mode=reg_mode,
        )
        resultados[(ruta_c, ruta_s)] = res

        if not show and output_dir is not None:
            nombre_archivo = f"{_id_cruce(ruta_c, ruta_s)}.jpg"
            ruta_salida = os.path.join(output_dir, nombre_archivo)
            Image.fromarray(_tensor_a_uint8(res)).save(
                ruta_salida, format="JPEG", quality=95
            )
            print(f"Imagen guardada en: {ruta_salida}")

    es_uno_a_uno = len(contenidos) == 1 and len(estilos) == 1

    if show:
        if es_uno_a_uno:
            ruta_c, ruta_s = contenidos[0], estilos[0]
            mostrar_img(
                [
                    cargar_img(ruta_c, size=size),
                    cargar_img(ruta_s, size=size),
                    resultados[(ruta_c, ruta_s)],
                ],
                ["Contenido", "Estilo", "Resultado (Stylized)"],
            )
        else:
            _generar_figura_matriz(contenidos, estilos, resultados, size=size)
            plt.show()
    elif not es_uno_a_uno and output_dir is not None:
        fig = _generar_figura_matriz(contenidos, estilos, resultados, size=size)
        ruta_matriz = os.path.join(output_dir, "matriz_resultados.jpg")
        fig.savefig(ruta_matriz, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"Matriz comparativa guardada en: {ruta_matriz}")

    return resultados


def main():
    parser = argparse.ArgumentParser(
        description="PixelShuffler con extensiones de luminancia, Gram y regularización."
    )
    parser.add_argument(
        "--content",
        type=str,
        nargs="+",
        required=True,
        help="Ruta(s) a la(s) imagen(es) de contenido.",
    )
    parser.add_argument(
        "--style",
        type=str,
        nargs="+",
        required=True,
        help="Ruta(s) a la(s) imagen(es) de estilo.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Número de épocas de optimización (por defecto: 1000).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Resolución cuadrada de trabajo en píxeles (por defecto: 512).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-3,
        help="Tasa de aprendizaje de Adam (por defecto: 3e-3).",
    )
    parser.add_argument(
        "--alpha_mi",
        type=float,
        default=1.0,
        help="Peso de Información Mutua Global (por defecto: 1.0).",
    )
    parser.add_argument(
        "--beta_lpips",
        type=float,
        default=10.0,
        help="Peso de pérdida perceptual estructural LPIPS (por defecto: 10.0).",
    )
    parser.add_argument(
        "--gamma_style",
        type=float,
        default=2.5,
        help="Peso de la pérdida de estilo (por defecto: 2.5).",
    )
    parser.add_argument(
        "--style_mode",
        type=str,
        choices=["adain", "gram"],
        default="gram",
        help="Modo de pérdida de estilo: 'gram' o 'adain' (por defecto: gram).",
    )
    parser.add_argument(
        "--delta_reg",
        type=float,
        default=0.002,
        help="Peso de regularización espacial del campo DDF (por defecto: 0.002).",
    )
    parser.add_argument(
        "--reg_mode",
        type=str,
        choices=["grad", "bending"],
        default="grad",
        help="Modo de regularización espacial: 'grad' o 'bending' (por defecto: grad).",
    )
    parser.add_argument(
        "--lambda_lum",
        type=float,
        default=5.0,
        help="Peso de consistencia de luminancia L1 (por defecto: 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Semilla aleatoria para reproducibilidad (por defecto: 42).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Carpeta donde guardar las imágenes resultantes (por defecto: directorio actual).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Muestra las imágenes por pantalla sin guardarlas en disco.",
    )

    args = parser.parse_args()

    ejecutar_cruces(
        contenidos=args.content,
        estilos=args.style,
        size=args.size,
        epochs=args.epochs,
        lr=args.lr,
        alpha_MI=args.alpha_mi,
        beta_LPIPS=args.beta_lpips,
        gamma_style=args.gamma_style,
        delta_reg=args.delta_reg,
        lambda_lum=args.lambda_lum,
        style_mode=args.style_mode,
        reg_mode=args.reg_mode,
        output_dir=args.output_dir,
        show=args.show,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()