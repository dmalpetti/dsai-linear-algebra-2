"""Helpers for the notebooks on image compression with the SVD (Section 4.5 of the Syllabus).

Import them with

    from svd_utils import load_image, svd_per_channel, show_images, plot_singular_values, svd_slider

load_image reads a color image as an array of pixels, svd_per_channel computes the SVD of its three
color channels, and reconstruct_color rebuilds the image from the first k singular values of each
channel. show_images, plot_singular_values and svd_slider draw the figures of the notebook
"4.5 - SVD paintings complexity.ipynb".
"""

import base64
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import seaborn as sns
from PIL import Image, ImageOps
from plotly.subplots import make_subplots

from plot2d_utils import COLORS

# The folder that contains both Code/ and Graphics/: image paths are also searched from here,
# so that the notebooks work whatever the folder they are run from
ROOT = Path(__file__).resolve().parent.parent

# Same look as the plots of the notebook "4.5 - SVD for images.ipynb"
sns.set(rc={"figure.figsize": (8, 4), "axes.titlesize": 12, "axes.titleweight": "bold"})


def load_image(path, max_side=400):
    """
    Reads a color image and returns it as an array of shape (height, width, 3), with one
    matrix of pixel values in [0, 255] per color channel (red, green, blue).

    The image is resized so that its longer side has at most max_side pixels: this keeps the
    SVD fast, and makes images of different sizes comparable.
    """
    path = Path(path)
    if not path.exists() and (ROOT / path).exists():
        path = ROOT / path

    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # respect the camera's rotation info
    img.thumbnail((max_side, max_side))
    return np.array(img.convert("RGB"), dtype=float)


def svd_per_channel(img_array):
    """
    Computes the SVD of a color image by treating each of its R, G, B channels as an
    independent matrix, and returns the three decompositions (U, sigma, Vt).
    """
    return [np.linalg.svd(img_array[:, :, c], full_matrices=False) for c in range(3)]


def reconstruct_color(svd_channels, k):
    """
    Reconstructs a color image using the first k singular values (and associated singular
    vectors) of each of its three color channels.
    """
    channels = []
    for U, sigma, Vt in svd_channels:
        channel_rec = (U[:, :k] * sigma[:k]) @ Vt[:k, :]
        channels.append(channel_rec)

    img_rec = np.stack(channels, axis=-1)
    # pixel values must stay within the valid [0, 255] range
    return np.clip(img_rec, 0, 255).astype(np.uint8)


def compression_ratio(img_array, k):
    """
    Returns the compression ratio achieved by storing only the first k singular values (and
    associated singular vectors) of each color channel, compared to storing the original
    image directly.
    """
    m, n, n_channels = img_array.shape
    original_size = m * n * n_channels
    compressed_size = k * (m + n + 1) * n_channels
    return original_size / compressed_size


def show_images(images, title=None):
    """
    Shows side by side the images of the dictionary images (name of the image -> array of
    pixels), each with its name as a title.
    """
    fig, axes = plt.subplots(1, len(images), figsize=(3 * len(images), 4), squeeze=False)
    for ax, (name, img_array) in zip(axes[0], images.items()):
        ax.imshow(img_array.astype(np.uint8))
        ax.set_title(name)
        ax.axis("off")
    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_singular_values(svds, colors, title="Decay of the singular values"):
    """
    Plots, on the same log-scale axes, one curve of singular values per image.

    svds is a dictionary (name of the image -> its three decompositions, as returned by
    svd_per_channel): the singular values of the three channels are averaged into a single
    curve. colors is a dictionary (name of the image -> a color of the course palette, e.g.
    "blue" or "orange").
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    for name, svd_channels in svds.items():
        sigmas = np.mean([sigma for _, sigma, _ in svd_channels], axis=0)
        ax.plot(range(1, len(sigmas) + 1), sigmas, color=COLORS[colors[name]], linewidth=1.5, label=name)

    ax.set_xlabel("Index $k$")
    ax.set_ylabel("Singular value (averaged over R, G, B)")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    sns.despine()

    plt.show()


def image_data_uri(img_array):
    """
    Encodes an image (as a uint8 array) as a compact base64-encoded JPEG data URI. Passing
    raw pixel arrays straight to Plotly, instead, would make the figure (and the notebook)
    tens of megabytes in size.
    """
    buf = BytesIO()
    Image.fromarray(img_array).save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def svd_slider(images, svds=None, k_values=(1, 2, 5, 10, 15, 25, 50, 100, 200), start_k=10, name=""):
    """
    Builds the interactive figure for one or more color images: the original, its
    reconstruction with the first k singular values of each channel (k is chosen with a
    slider), and the decay of the singular values of the three channels, with a dashed line
    at the current k.

    images is a dictionary (name of the image -> array of pixels): with more than one image,
    a row of buttons with their names lets you choose which one to look at. A single array
    of pixels is accepted too, with its name (optional) in name. svds are the decompositions returned by svd_per_channel, in a
    dictionary with the same names (they are computed here if not given). k_values are the
    values offered by the slider (the full rank of the image is always added at the end),
    and start_k is the value shown when an image is selected.
    Show the figure with svd_slider(...).show().
    """
    if not isinstance(images, dict):
        images = {name: images}
        svds = None if svds is None else {name: svds}
    if svds is None:
        svds = {name: svd_per_channel(img_array) for name, img_array in images.items()}
    names = list(images)

    channel_names = ["Red", "Green", "Blue"]
    channel_colors = [COLORS["red"], COLORS["green"], COLORS["blue"]]

    # Traces of the figure: 0 original image, 1 reconstruction, 2-4 singular values of the
    # three channels, 5 dashed vertical line at the current k
    frames, sliders, buttons, start = [], [], [], {}
    for i, name in enumerate(names):
        img_array, svd_channels = images[name], svds[name]
        h, w, _ = img_array.shape
        ks = [k for k in k_values if k < min(h, w)] + [min(h, w)]
        k0 = start_k if start_k in ks else ks[0]
        sigma_min = min(sigma[sigma > 0].min() for _, sigma, _ in svd_channels)
        sigma_max = max(sigma.max() for _, sigma, _ in svd_channels)
        prefix = f"{name}: " if name else ""

        def title(k):
            return f"{prefix}k = {k}  (compression ratio ≈ {compression_ratio(img_array, k):.1f})"

        def vline(k):
            return go.Scatter(x=[k, k], y=[sigma_min, sigma_max], mode="lines",
                              line=dict(color=COLORS["black"], width=2, dash="dash"),
                              showlegend=False, hoverinfo="skip")

        reconstructions = {k: image_data_uri(reconstruct_color(svd_channels, k)) for k in ks}

        # one frame per value of k: only the reconstruction and the vertical line change
        for k in ks:
            frames.append(go.Frame(data=[go.Image(source=reconstructions[k]), vline(k)], traces=[1, 5],
                                   name=f"{name}|{k}", layout=go.Layout(title=title(k))))

        # one slider per image: only the slider of the selected image is visible
        sliders.append({
            "visible": i == 0,
            "active": ks.index(k0),
            "currentvalue": {"prefix": "Singular values used, k = "},
            "pad": {"t": 40},
            "steps": [
                {
                    "args": [[f"{name}|{k}"], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                    "label": str(k),
                    "method": "animate",
                }
                for k in ks
            ],
        })

        # what the figure shows when this image is selected (at k = start_k)
        original = image_data_uri(img_array.astype(np.uint8))
        index = list(range(1, len(svd_channels[0][1]) + 1))
        start[name] = dict(original=original, reconstruction=reconstructions[k0], index=index,
                           sigmas=[sigma for _, sigma, _ in svd_channels], vline=vline(k0), title=title(k0))

        # the button of this image replaces the content of all the traces, shows its slider
        # and hides the sliders of the other images
        layout_update = {"title.text": title(k0), f"sliders[{i}].active": ks.index(k0)}
        layout_update.update({f"sliders[{j}].visible": j == i for j in range(len(names))})
        buttons.append(dict(
            label=name, method="update",
            args=[{"source": [original, reconstructions[k0], None, None, None, None],
                   "x": [None, None, index, index, index, [k0, k0]],
                   "y": [None, None] + [sigma for _, sigma, _ in svd_channels] + [[sigma_min, sigma_max]]},
                  layout_update, list(range(6))],
        ))

    first = start[names[0]]
    fig = make_subplots(rows=1, cols=3, column_widths=[0.3, 0.3, 0.4],
                        subplot_titles=("Original", "Reconstruction", "Singular value decay"))

    fig.add_trace(go.Image(source=first["original"], hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Image(source=first["reconstruction"], hoverinfo="skip"), row=1, col=2)
    for sigma, channel, color in zip(first["sigmas"], channel_names, channel_colors):
        fig.add_trace(go.Scatter(x=first["index"], y=sigma, mode="lines",
                                 line=dict(color=color, width=1.5), name=channel), row=1, col=3)
    fig.add_trace(first["vline"], row=1, col=3)

    several = len(names) > 1
    fig.update_layout(
        title=dict(text=first["title"], y=0.97, yanchor="top"),
        width=900,
        height=440 if several else 380,
        margin=dict(l=10, r=10, t=120 if several else 60, b=30),
        legend=dict(x=0.99, y=0.95, xanchor="right", yanchor="top",
                    bgcolor="rgba(255,255,255,0.7)", bordercolor="rgba(0,0,0,0.15)", borderwidth=1),
        sliders=sliders,
    )
    if several:
        fig.update_layout(updatemenus=[dict(type="buttons", direction="right", buttons=buttons,
                                            active=0, showactive=True,
                                            x=0, xanchor="left", y=1.28, yanchor="top")])

    # the two images: no axes, and no empty band around an image that is not square
    for col in (1, 2):
        fig.update_xaxes(visible=False, constrain="domain", row=1, col=col)
        fig.update_yaxes(visible=False, constrain="domain", row=1, col=col)
    fig.update_xaxes(title="Index k", row=1, col=3)
    fig.update_yaxes(type="log", row=1, col=3)  # the subplot title already says "singular value"

    fig.frames = frames
    return fig
