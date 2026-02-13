import argparse
from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class SimulationConfig:
    wavelength: float
    grid_size: int
    dx: float
    z1: float
    z2: float
    focal_length: float
    n_planes: int
    object_kind: str
    object_text: str
    output: Path
    annotate: bool
    log_boost: float
    scene: bool
    scene_size: tuple[int, int]
    plane_height: int
    plane_scale: float
    object_size_mm: float
    aperture_diameter_mm: float


def fresnel_propagate(field: np.ndarray, z: float, wavelength: float, dx: float) -> np.ndarray:
    if np.isclose(z, 0.0):
        return field
    n = field.shape[0]
    fx = np.fft.fftfreq(n, d=dx)
    fx, fy = np.meshgrid(fx, fx)
    h = np.exp(-1j * np.pi * wavelength * z * (fx**2 + fy**2))
    h *= np.exp(1j * 2 * np.pi * z / wavelength)
    return np.fft.ifft2(np.fft.fft2(field) * h)


def make_object(n: int, dx: float, kind: str, text: str) -> np.ndarray:
    if kind == "slits":
        obj = np.zeros((n, n), dtype=np.float32)
        slit_width = int(max(2, n * 0.015))
        slit_height = int(n * 0.5)
        gap = int(n * 0.06)
        center = n // 2
        y0 = center - slit_height // 2
        y1 = center + slit_height // 2
        x_left = center - gap // 2 - slit_width
        x_right = center + gap // 2
        obj[y0:y1, x_left : x_left + slit_width] = 1.0
        obj[y0:y1, x_right : x_right + slit_width] = 1.0
        return obj

    if kind == "aperture":
        obj = np.zeros((n, n), dtype=np.float32)
        radius = n * 0.12
        yy, xx = np.meshgrid(np.arange(n), np.arange(n))
        rr = np.sqrt((xx - n / 2) ** 2 + (yy - n / 2) ** 2)
        obj[rr <= radius] = 1.0
        return obj

    if kind == "text":
        canvas = Image.new("L", (n, n), 0)
        draw = ImageDraw.Draw(canvas)
        font_size = int(n * 0.22)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        x = (n - text_w) // 2
        y = (n - text_h) // 2
        draw.text((x, y), text, fill=255, font=font)
        obj = np.array(canvas, dtype=np.float32) / 255.0
        return obj

    raise ValueError(f"Unsupported object kind: {kind}")


def lens_phase(n: int, dx: float, wavelength: float, focal_length: float) -> np.ndarray:
    x = (np.arange(n) - n / 2) * dx
    xx, yy = np.meshgrid(x, x)
    k = 2 * np.pi / wavelength
    return np.exp(-1j * k * (xx**2 + yy**2) / (2 * focal_length))


def intensity_to_rgb(intensity: np.ndarray, log_boost: float) -> np.ndarray:
    normalized = intensity / (intensity.max() + 1e-12)
    log_scaled = np.log10(1 + log_boost * normalized)
    log_scaled /= log_scaled.max() + 1e-12
    rgb = (cm.inferno(log_scaled)[..., :3] * 255).astype(np.uint8)
    return rgb


def perspective_coeffs(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> list[float]:
    matrix = []
    for (x_src, y_src), (x_dst, y_dst) in zip(src, dst, strict=False):
        matrix.append([x_src, y_src, 1, 0, 0, 0, -x_dst * x_src, -x_dst * y_src])
        matrix.append([0, 0, 0, x_src, y_src, 1, -y_dst * x_src, -y_dst * y_src])
    a = np.array(matrix, dtype=np.float64)
    b = np.array([coord for point in dst for coord in point], dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return coeffs.tolist()


def project_panel(img: Image.Image, tilt: float = 0.35) -> Image.Image:
    width, height = img.size
    tilt = max(0.0, min(0.75, tilt))
    offset = tilt * height * 0.45
    src = [(0, 0), (width, 0), (width, height), (0, height)]
    dst = [
        (0, offset),
        (width, 0),
        (width, height),
        (0, height - offset),
    ]
    coeffs = perspective_coeffs(src, dst)
    rgba = img.convert("RGBA")
    projected = rgba.transform((width, height), Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC)
    return projected


def draw_biconvex_lens(draw: ImageDraw.ImageDraw, lens_x: int, axis_y: int, height: int, width: int) -> None:
    y_vals = np.linspace(-height / 2, height / 2, 140)
    half_thickness = width * 0.25
    curvature = (2 * half_thickness) / (height**2 / 4)
    left_points = []
    right_points = []
    for y in y_vals:
        x_offset = min(curvature * (y**2) / 2, half_thickness)
        left_points.append((lens_x - half_thickness + x_offset, axis_y + y))
        right_points.append((lens_x + half_thickness - x_offset, axis_y + y))
    draw.line(left_points, fill=(120, 200, 255), width=3)
    draw.line(right_points, fill=(120, 200, 255), width=3)
    draw.line([left_points[0], right_points[0]], fill=(120, 200, 255), width=2)
    draw.line([left_points[-1], right_points[-1]], fill=(120, 200, 255), width=2)


def build_frames(config: SimulationConfig) -> tuple[list[np.ndarray], np.ndarray]:
    obj = make_object(config.grid_size, config.dx, config.object_kind, config.object_text)
    field0 = obj.astype(np.complex128)

    field_at_lens = fresnel_propagate(field0, config.z1, config.wavelength, config.dx)
    phase = lens_phase(config.grid_size, config.dx, config.wavelength, config.focal_length)
    field_after_lens = field_at_lens * phase

    z_total = config.z1 + config.z2
    planes = np.linspace(0.0, z_total, config.n_planes)
    frames: list[np.ndarray] = []

    for z in planes:
        if z < config.z1:
            field = fresnel_propagate(field0, z, config.wavelength, config.dx)
        else:
            field = fresnel_propagate(field_after_lens, z - config.z1, config.wavelength, config.dx)

        intensity = np.abs(field) ** 2
        rgb = intensity_to_rgb(intensity, config.log_boost)

        if config.annotate:
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img)
            label = f"z = {z*1e3:.1f} mm"
            draw.rectangle([10, 10, 180, 40], fill=(0, 0, 0, 180))
            draw.text((16, 14), label, fill=(255, 255, 255))
            rgb = np.array(img)

        frames.append(rgb)

    return frames, planes


def render_scene(frames: list[np.ndarray], planes: np.ndarray, config: SimulationConfig) -> list[np.ndarray]:
    width, height = config.scene_size
    margin = int(width * 0.12)
    axis_y = height // 2
    z_total = planes[-1]
    mm_per_px = config.object_size_mm / config.plane_height
    plane_panel_height = int(config.plane_height * config.plane_scale)
    plane_width = plane_panel_height

    obj = make_object(config.grid_size, config.dx, config.object_kind, config.object_text)
    obj_rgb = intensity_to_rgb(obj, config.log_boost)
    obj_img = Image.fromarray(obj_rgb).resize((config.plane_height, config.plane_height))
    obj_img = project_panel(obj_img, tilt=0.55)

    axis_start = margin + max(obj_img.size[0], plane_width) // 2 + 10
    axis_end = width - margin
    lens_x = int(axis_start + (config.z1 / z_total) * (axis_end - axis_start))

    font_size = max(16, int(config.plane_height * 0.13))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    scene_frames: list[np.ndarray] = []
    for frame, z in zip(frames, planes, strict=False):
        canvas = Image.new("RGB", (width, height), (10, 14, 25))
        draw = ImageDraw.Draw(canvas)
        draw.line((axis_start, axis_y, axis_end, axis_y), fill=(160, 175, 200), width=3)

        lens_height = int(config.aperture_diameter_mm / mm_per_px)
        lens_width = int(config.plane_height * 0.28)
        draw_biconvex_lens(draw, lens_x, axis_y, lens_height, lens_width)

        obj_x = axis_start - plane_width // 2
        obj_y = axis_y - config.plane_height // 2
        canvas.paste(obj_img, (obj_x, obj_y), obj_img if obj_img.mode == "RGBA" else None)
        draw.rectangle(
            (obj_x - 4, obj_y - 4, obj_x + obj_img.size[0] + 4, obj_y + obj_img.size[1] + 4),
            outline=(240, 240, 240),
            width=2,
        )

        plane_x = int(axis_start + (z / z_total) * (axis_end - axis_start))
        plane_y = axis_y - plane_panel_height // 2
        plane_img = Image.fromarray(frame).resize((plane_width, plane_panel_height), Image.BICUBIC)
        plane_draw = ImageDraw.Draw(plane_img)
        plane_img = project_panel(plane_img, tilt=0.5)
        canvas.paste(plane_img, (plane_x - plane_img.size[0] // 2, plane_y), plane_img if plane_img.mode == "RGBA" else None)
        draw.rectangle(
            (
                plane_x - plane_img.size[0] // 2 - 4,
                plane_y - 4,
                plane_x + plane_img.size[0] // 2 + 4,
                plane_y + plane_img.size[1] + 4,
            ),
            outline=(255, 200, 120),
            width=2,
        )

        draw.rectangle((plane_x - 70, plane_y + plane_img.size[1] + 10, plane_x + 70, plane_y + plane_img.size[1] + 40), fill=(0, 0, 0))
        draw.text((plane_x - 60, plane_y + plane_img.size[1] + 14), "Plane", fill=(255, 255, 255), font=font)

        object_label_y = obj_y + obj_img.size[1] + 28
        draw.rectangle((obj_x + 10, object_label_y - 6, obj_x + 140, object_label_y + 24), fill=(0, 0, 0))
        draw.text((obj_x + 16, object_label_y), "Object", fill=(230, 230, 230), font=font)

        lens_label_y = axis_y + lens_height // 2 + 48
        draw.rectangle((lens_x - 40, lens_label_y - 6, lens_x + 40, lens_label_y + 24), fill=(0, 0, 0))
        draw.text((lens_x - 22, lens_label_y), "Lens", fill=(120, 200, 255), font=font)

        image_label_y = axis_y + config.plane_height // 2 + 38
        draw.rectangle((axis_end - 70, image_label_y - 6, axis_end + 40, image_label_y + 24), fill=(0, 0, 0))
        draw.text((axis_end - 58, image_label_y), "Image", fill=(230, 230, 230), font=font)

        scene_frames.append(np.array(canvas))

    return scene_frames


def parse_args() -> SimulationConfig:
    parser = argparse.ArgumentParser(description="Fresnel diffraction through a single lens.")
    parser.add_argument("--wavelength", type=float, default=632e-9, help="Wavelength in meters.")
    parser.add_argument("--grid-size", type=int, default=512, help="Simulation grid size (pixels).")
    parser.add_argument("--dx", type=float, default=8e-6, help="Pixel pitch in meters.")
    parser.add_argument("--z1", type=float, default=0.2, help="Object-to-lens distance in meters.")
    parser.add_argument("--focal-length", type=float, default=0.1, help="Lens focal length in meters.")
    parser.add_argument("--z2", type=float, default=0.2, help="Lens-to-image distance in meters.")
    parser.add_argument("--planes", type=int, default=60, help="Number of planes to render.")
    parser.add_argument("--object-kind", type=str, default="text", choices=["text", "slits", "aperture"], help="Object pattern.")
    parser.add_argument("--object-text", type=str, default="MONASH", help="Text to render when using text object.")
    parser.add_argument("--output", type=Path, default=Path("diffraction.gif"), help="Output GIF path.")
    parser.add_argument("--annotate", action="store_true", help="Overlay z label on frames.")
    parser.add_argument("--log-boost", type=float, default=1000.0, help="Boost factor for log intensity scaling.")
    parser.add_argument("--scene", action="store_true", help="Render a virtual optical bench background.")
    parser.add_argument("--scene-size", type=str, default="1280x720", help="Scene size as WIDTHxHEIGHT.")
    parser.add_argument("--plane-height", type=int, default=220, help="Height of plane panels in scene.")
    parser.add_argument("--plane-scale", type=float, default=1.3, help="Scale factor for imaging plane panels.")
    parser.add_argument("--object-size-mm", type=float, default=12.7, help="Object panel height in millimeters.")
    parser.add_argument("--aperture-diameter-mm", type=float, default=25.4, help="Lens aperture diameter in millimeters.")

    args = parser.parse_args()
    z2 = args.z2
    if z2 is None:
        if np.isclose(args.z1, args.focal_length):
            raise ValueError("z1 equals focal length; imaging plane is at infinity. Provide --z2.")
        z2 = 1 / (1 / args.focal_length - 1 / args.z1)

    return SimulationConfig(
        wavelength=args.wavelength,
        grid_size=args.grid_size,
        dx=args.dx,
        z1=args.z1,
        z2=z2,
        focal_length=args.focal_length,
        n_planes=args.planes,
        object_kind=args.object_kind,
        object_text=args.object_text,
        output=args.output,
        annotate=args.annotate,
        log_boost=args.log_boost,
        scene=args.scene,
        scene_size=parse_scene_size(args.scene_size),
        plane_height=args.plane_height,
        plane_scale=args.plane_scale,
        object_size_mm=args.object_size_mm,
        aperture_diameter_mm=args.aperture_diameter_mm,
    )


def parse_scene_size(size: str) -> tuple[int, int]:
    if "x" not in size.lower():
        raise ValueError("Scene size must be formatted as WIDTHxHEIGHT, e.g. 1280x720")
    width_str, height_str = size.lower().split("x", maxsplit=1)
    return int(width_str), int(height_str)


def main() -> None:
    config = parse_args()
    frames, planes = build_frames(config)
    if config.scene:
        frames = render_scene(frames, planes, config)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(config.output, frames, loop=0, duration=0.08)
    print(f"Saved {len(frames)} frames to {config.output}")


if __name__ == "__main__":
    main()
