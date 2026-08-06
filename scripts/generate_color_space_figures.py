"""Generate publication-quality sRGB and CIE L*a*b* color-space figures.

Outputs are written as SVG, PDF, and 600 dpi PNG files. The default figures are:

1. A 3D sRGB color cube.
2. The sRGB gamut boundary plotted in CIE L*a*b* coordinates.
3. An optional a*-b* plane at fixed L* = 50.
4. A schematic CIE L*a*b* disk with labeled a*, b*, and L* directions.

The sRGB-to-Lab conversion uses the D65 white point. D65 is the native white
point for sRGB, and it is passed explicitly to scikit-image's rgb2lab call.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb
from matplotlib.ticker import MaxNLocator


FIGURE_SIZE_3D = (4.2, 3.8)
FIGURE_SIZE_PLANE = (3.8, 3.6)
FIGURE_SIZE_SCHEMATIC = (4.6, 4.6)
OUTPUT_FORMATS = ("svg", "pdf", "png")
PNG_DPI = 600


def import_rgb2lab():
    """Import scikit-image's sRGB-to-Lab converter with a helpful error."""
    try:
        from skimage.color import rgb2lab
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "This script requires scikit-image for sRGB-to-Lab conversion. "
            "Install project dependencies with: python -m pip install -r requirements.txt"
        ) from exc
    return rgb2lab


def configure_matplotlib() -> None:
    """Set conservative manuscript-friendly matplotlib defaults."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "savefig.transparent": False,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def sample_srgb_surface(samples_per_edge: int) -> np.ndarray:
    """Sample the six boundary faces of the unit sRGB cube."""
    values = np.linspace(0.0, 1.0, samples_per_edge)
    uu, vv = np.meshgrid(values, values, indexing="ij")

    faces = []
    for fixed_channel in range(3):
        variable_channels = [idx for idx in range(3) if idx != fixed_channel]
        for fixed_value in (0.0, 1.0):
            rgb = np.zeros((samples_per_edge, samples_per_edge, 3), dtype=float)
            rgb[..., fixed_channel] = fixed_value
            rgb[..., variable_channels[0]] = uu
            rgb[..., variable_channels[1]] = vv
            faces.append(rgb.reshape(-1, 3))

    # Remove duplicate edge and corner samples shared by adjacent cube faces.
    return np.unique(np.round(np.vstack(faces), decimals=12), axis=0)


def srgb_to_lab(rgb: np.ndarray, rgb2lab) -> np.ndarray:
    """Convert sRGB values in [0, 1] to CIE L*a*b* using D65 white."""
    rgb_image = rgb.reshape(1, -1, 3)
    # D65 is the sRGB reference white; observer="2" is the CIE 1931 2-degree observer.
    return rgb2lab(rgb_image, illuminant="D65", observer="2").reshape(-1, 3)


def set_3d_axis_style(ax) -> None:
    """Keep 3D axes clean and consistent across figures."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor((0.82, 0.82, 0.82, 1.0))
        axis._axinfo["grid"]["color"] = (0.86, 0.86, 0.86, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.45
        axis._axinfo["tick"]["inward_factor"] = 0.0
        axis._axinfo["tick"]["outward_factor"] = 0.25

    ax.tick_params(pad=1.5, width=0.7, length=3)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.zaxis.set_major_locator(MaxNLocator(5))


def add_2d_z_label(ax, label: str, x: float, y: float) -> None:
    """Place a stable z-axis label for exported 3D figures."""
    ax.text2D(
        x,
        y,
        label,
        transform=ax.transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=mpl.rcParams["axes.labelsize"],
    )


def plot_cube_edges(ax, color: str = "#333333", linewidth: float = 0.7) -> None:
    """Draw the twelve edges of the sRGB unit cube."""
    for g, b in product((0.0, 1.0), repeat=2):
        ax.plot([0, 1], [g, g], [b, b], color=color, linewidth=linewidth)
    for r, b in product((0.0, 1.0), repeat=2):
        ax.plot([r, r], [0, 1], [b, b], color=color, linewidth=linewidth)
    for r, g in product((0.0, 1.0), repeat=2):
        ax.plot([r, r], [g, g], [0, 1], color=color, linewidth=linewidth)


def plot_srgb_cube(rgb_surface: np.ndarray):
    """Create a 3D sRGB color cube figure."""
    fig = plt.figure(figsize=FIGURE_SIZE_3D, constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        rgb_surface[:, 0],
        rgb_surface[:, 1],
        rgb_surface[:, 2],
        c=rgb_surface,
        s=8,
        linewidths=0,
        depthshade=False,
    )
    plot_cube_edges(ax)

    ax.set_title("sRGB color space", pad=10)
    ax.set_xlabel("R")
    ax.set_ylabel("G")
    ax.set_zlabel("")
    ax.text(-0.10, 0.0, 1.04, "B", ha="right", va="center", fontsize=mpl.rcParams["axes.labelsize"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=38)
    set_3d_axis_style(ax)
    return fig


def lab_axis_limits(lab_points: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return rounded a* and b* limits with a small margin."""
    ab = lab_points[:, 1:3]
    lower = np.floor((ab.min(axis=0) - 6.0) / 10.0) * 10.0
    upper = np.ceil((ab.max(axis=0) + 6.0) / 10.0) * 10.0
    return (lower[0], upper[0]), (lower[1], upper[1])


def plot_lab_gamut(rgb_surface: np.ndarray, lab_surface: np.ndarray):
    """Create a 3D plot of the sRGB gamut boundary in CIE L*a*b* space."""
    fig = plt.figure(figsize=FIGURE_SIZE_3D, constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        lab_surface[:, 1],
        lab_surface[:, 2],
        lab_surface[:, 0],
        c=rgb_surface,
        s=7,
        linewidths=0,
        depthshade=False,
    )

    a_limits, b_limits = lab_axis_limits(lab_surface)
    ax.set_title("CIE L*a*b* color space", pad=10)
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_zlabel("")
    add_2d_z_label(ax, "L*", 0.94, 0.52)
    ax.set_xlim(*a_limits)
    ax.set_ylim(*b_limits)
    ax.set_zlim(0, 100)
    ax.set_box_aspect((a_limits[1] - a_limits[0], b_limits[1] - b_limits[0], 100))
    ax.view_init(elev=24, azim=-58)
    set_3d_axis_style(ax)
    return fig


def lab_to_srgb_d65(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Lab to sRGB and return both encoded RGB and in-gamut mask.

    This inverse conversion is implemented directly so the fixed-L* plane can
    identify out-of-gamut Lab coordinates before clipping. It uses the D65
    reference white for sRGB with Y normalized to 1.0.
    """
    lab = np.asarray(lab, dtype=float)
    l_star = lab[..., 0]
    a_star = lab[..., 1]
    b_star = lab[..., 2]

    fy = (l_star + 16.0) / 116.0
    fx = fy + (a_star / 500.0)
    fz = fy - (b_star / 200.0)

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f_inverse(t: np.ndarray) -> np.ndarray:
        t3 = t**3
        return np.where(t3 > epsilon, t3, (116.0 * t - 16.0) / kappa)

    white_d65 = np.array([0.95047, 1.00000, 1.08883])
    xyz = np.stack([f_inverse(fx), f_inverse(fy), f_inverse(fz)], axis=-1) * white_d65

    xyz_to_rgb = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ]
    )
    linear_rgb = xyz @ xyz_to_rgb.T
    in_gamut = np.all((linear_rgb >= -1e-9) & (linear_rgb <= 1.0 + 1e-9), axis=-1)
    linear_rgb = np.clip(linear_rgb, 0.0, 1.0)

    srgb = np.where(
        linear_rgb <= 0.0031308,
        12.92 * linear_rgb,
        1.055 * np.power(linear_rgb, 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0), in_gamut


def plot_ab_plane(lightness: float, resolution: int):
    """Create an a*-b* plane at fixed L* showing the in-gamut sRGB region."""
    a_values = np.linspace(-110.0, 110.0, resolution)
    b_values = np.linspace(-110.0, 110.0, resolution)
    aa, bb = np.meshgrid(a_values, b_values, indexing="xy")
    lab_plane = np.stack([np.full_like(aa, lightness), aa, bb], axis=-1)
    srgb_plane, in_gamut = lab_to_srgb_d65(lab_plane)

    rgba = np.ones((*srgb_plane.shape[:2], 4), dtype=float)
    rgba[..., :3] = 1.0
    rgba[..., 3] = 1.0
    rgba[in_gamut, :3] = srgb_plane[in_gamut]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE_PLANE, constrained_layout=True)
    ax.imshow(
        rgba,
        origin="lower",
        extent=(a_values.min(), a_values.max(), b_values.min(), b_values.max()),
        interpolation="nearest",
        aspect="equal",
    )
    ax.contour(aa, bb, in_gamut.astype(float), levels=[0.5], colors="#333333", linewidths=0.65)

    ax.set_title(f"CIE L*a*b* color space (L* = {lightness:g})", pad=8)
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_xlim(a_values.min(), a_values.max())
    ax.set_ylim(b_values.min(), b_values.max())
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(direction="out", width=0.7, length=3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    return fig


def lab_schematic_rgb_disk(resolution: int) -> np.ndarray:
    """Create a circular conceptual Lab chromaticity disk as RGBA pixels."""
    axis = np.linspace(-1.0, 1.0, resolution)
    aa, bb = np.meshgrid(axis, axis, indexing="xy")
    radius = np.sqrt(aa**2 + bb**2)
    angle = (np.degrees(np.arctan2(bb, aa)) + 360.0) % 360.0

    # CIE Lab color-direction convention:
    # +a* reddish, -a* greenish, +b* yellowish, -b* bluish.
    hue_degrees = np.interp(
        angle,
        [0.0, 90.0, 180.0, 270.0, 360.0],
        [0.0, 60.0, 120.0, 240.0, 360.0],
    )
    saturation = np.clip(radius, 0.0, 1.0) ** 0.85
    value = np.ones_like(saturation)
    rgb = hsv_to_rgb(np.stack([hue_degrees / 360.0, saturation, value], axis=-1))

    rgba = np.ones((resolution, resolution, 4), dtype=float)
    rgba[..., :3] = rgb
    rgba[..., 3] = radius <= 1.0
    return rgba


def add_axis_arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw a clean two-ended schematic axis arrow."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "<->",
            "color": "#666666",
            "linewidth": 0.75,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 8,
        },
    )


def plot_lab_schematic_disk(resolution: int):
    """Create a Lab diagram similar to a textbook a*/b*/L* schematic."""
    rgba = lab_schematic_rgb_disk(resolution)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SCHEMATIC, constrained_layout=True)
    ax.imshow(
        rgba,
        origin="lower",
        extent=(-1.0, 1.0, -1.0, 1.0),
        interpolation="bilinear",
        aspect="equal",
    )

    circle = plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#777777", linewidth=0.45)
    ax.add_patch(circle)

    add_axis_arrow(ax, (-1.18, 0.0), (1.18, 0.0))
    add_axis_arrow(ax, (-0.86, 0.86), (0.86, -0.86))
    add_axis_arrow(ax, (0.0, -1.15), (0.0, 1.15))

    label_kwargs = {"fontsize": 10, "fontstyle": "italic"}
    ax.text(1.22, 0.02, "a*", ha="left", va="bottom", color="#333333", **label_kwargs)
    ax.text(-1.20, -0.05, "-a*", ha="right", va="top", color="#333333", **label_kwargs)
    ax.text(-0.91, 0.90, "b*", ha="right", va="bottom", rotation=-45, color="#333333", **label_kwargs)
    ax.text(0.92, -0.90, "-b*", ha="left", va="top", rotation=-45, color="#333333", **label_kwargs)

    ax.text(0.04, 1.14, "L* = 100\nWhite", ha="left", va="bottom", color="#333333", linespacing=1.15)
    ax.text(0.04, -1.14, "L* = 0\nBlack", ha="left", va="top", color="#333333", linespacing=1.15)

    ax.text(-1.18, 0.07, "Greenish", ha="right", va="center", color="#009E73", **label_kwargs)
    ax.text(1.12, -0.10, "Reddish", ha="left", va="center", color="#D62728", **label_kwargs)
    ax.text(-0.72, 0.88, "Yellowish", ha="center", va="center", color="#D99500", **label_kwargs)
    ax.text(0.72, -0.93, "Bluish", ha="center", va="center", color="#1F77B4", **label_kwargs)

    ax.text(
        -1.16,
        -1.06,
        "CIE L*a*b* color space",
        ha="left",
        va="bottom",
        color="#555555",
        fontsize=8.5,
        fontweight="bold",
    )

    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.24, 1.24)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def save_figure(fig, output_dir: Path, stem: str) -> list[Path]:
    """Save one figure as SVG, PDF, and 600 dpi PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for fmt in OUTPUT_FORMATS:
        path = output_dir / f"{stem}.{fmt}"
        dpi = PNG_DPI if fmt == "png" else None
        fig.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
        saved_paths.append(path)
    plt.close(fig)
    return saved_paths


def build_figures(args: argparse.Namespace) -> list[Path]:
    configure_matplotlib()

    output_dir = Path(args.output_dir)
    saved_paths: list[Path] = []

    if args.only_lab_schematic:
        return save_figure(
            plot_lab_schematic_disk(args.schematic_resolution),
            output_dir,
            "cie_lab_schematic_disk",
        )

    rgb2lab = import_rgb2lab()

    rgb_cube_surface = sample_srgb_surface(args.rgb_samples)
    lab_surface_rgb = sample_srgb_surface(args.lab_samples)
    lab_surface = srgb_to_lab(lab_surface_rgb, rgb2lab)

    saved_paths.extend(save_figure(plot_srgb_cube(rgb_cube_surface), output_dir, "srgb_color_cube"))
    saved_paths.extend(save_figure(plot_lab_gamut(lab_surface_rgb, lab_surface), output_dir, "cie_lab_srgb_gamut"))

    if args.ab_plane:
        saved_paths.extend(
            save_figure(
                plot_ab_plane(args.plane_lightness, args.plane_resolution),
                output_dir,
                f"cie_lab_ab_plane_L{args.plane_lightness:g}",
            )
        )

    if args.lab_schematic:
        saved_paths.extend(
            save_figure(
                plot_lab_schematic_disk(args.schematic_resolution),
                output_dir,
                "cie_lab_schematic_disk",
            )
        )

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clean sRGB and CIE L*a*b* color-space figures for manuscripts."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/color_spaces",
        help="Directory where SVG, PDF, and PNG files are written.",
    )
    parser.add_argument(
        "--rgb-samples",
        type=int,
        default=28,
        help="Number of samples per sRGB cube edge for the 3D RGB figure.",
    )
    parser.add_argument(
        "--lab-samples",
        type=int,
        default=32,
        help="Number of samples per sRGB cube edge before Lab conversion.",
    )
    parser.add_argument(
        "--plane-lightness",
        type=float,
        default=50.0,
        help="Fixed L* value for the optional a*-b* plane.",
    )
    parser.add_argument(
        "--plane-resolution",
        type=int,
        default=512,
        help="Pixel resolution along each axis for the optional a*-b* plane.",
    )
    parser.add_argument(
        "--no-ab-plane",
        dest="ab_plane",
        action="store_false",
        help="Skip the fixed-L* a*-b* plane figure.",
    )
    parser.add_argument(
        "--schematic-resolution",
        type=int,
        default=900,
        help="Pixel resolution along each axis for the conceptual Lab disk.",
    )
    parser.add_argument(
        "--no-lab-schematic",
        dest="lab_schematic",
        action="store_false",
        help="Skip the conceptual CIE L*a*b* disk figure.",
    )
    parser.add_argument(
        "--only-lab-schematic",
        action="store_true",
        help="Generate only the conceptual CIE L*a*b* disk figure.",
    )
    parser.set_defaults(ab_plane=True, lab_schematic=True)
    args = parser.parse_args()

    if args.rgb_samples < 2:
        parser.error("--rgb-samples must be at least 2.")
    if args.lab_samples < 2:
        parser.error("--lab-samples must be at least 2.")
    if not (0.0 <= args.plane_lightness <= 100.0):
        parser.error("--plane-lightness must be between 0 and 100.")
    if args.plane_resolution < 16:
        parser.error("--plane-resolution must be at least 16.")
    if args.schematic_resolution < 64:
        parser.error("--schematic-resolution must be at least 64.")

    return args


def main() -> None:
    saved_paths = build_figures(parse_args())
    print("Saved figures:")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
