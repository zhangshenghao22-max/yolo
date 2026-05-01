from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
from .paths import ASSETS_DIR, RAW_ASSET_PHOTOS_DIR
RAW_DIR = RAW_ASSET_PHOTOS_DIR
ASSET_ROOT = ASSETS_DIR / "meters"
INSTRUMENT_SIZE = (960, 960)
SCENE_SIZE = (1200, 1600)


@dataclass(frozen=True)
class MeterArtSpec:
    meter_id: str
    raw_photo: str
    title: str
    unit: str
    min_value: float
    max_value: float
    slider_resolution: float
    angle_min: float
    angle_max: float
    pivot: tuple[int, int]
    pointer_length: int
    face_label: str
    model_label: str
    standard_label: str
    primary_labels: tuple[tuple[float, str], ...]
    tick_step: float
    medium_step: float
    major_step: float
    bottom_right_precision: str
    bottom_right_grade: str
    center_symbol_sub: str = ""


ART_SPECS = (
    MeterArtSpec(
        meter_id="voltage",
        raw_photo="393e6b01d80e249db8f79de7ac103290.jpg",
        title="Voltage Meter",
        unit="V",
        min_value=0.0,
        max_value=450.0,
        slider_resolution=1.0,
        angle_min=145.0,
        angle_max=35.0,
        pivot=(480, 802),
        pointer_length=405,
        face_label="CNKNICK",
        model_label="85L1-V",
        standard_label="GB/T7676-2017",
        primary_labels=((0.0, "0"), (150.0, "150"), (300.0, "300"), (450.0, "450")),
        tick_step=15.0,
        medium_step=75.0,
        major_step=150.0,
        bottom_right_precision="2.5",
        bottom_right_grade="B",
    ),
    MeterArtSpec(
        meter_id="current",
        raw_photo="3de7de95f45062053d31f8760cb9df82.jpg",
        title="Current Meter",
        unit="A",
        min_value=0.0,
        max_value=1.0,
        slider_resolution=0.01,
        angle_min=145.0,
        angle_max=35.0,
        pivot=(480, 802),
        pointer_length=405,
        face_label="",
        model_label="85L1",
        standard_label="GB/T 7676-2017",
        primary_labels=((0.0, "0"), (0.2, "0.2"), (0.4, "0.4"), (0.6, "0.6"), (0.8, "0.8"), (1.0, "1")),
        tick_step=0.02,
        medium_step=0.10,
        major_step=0.20,
        bottom_right_precision="0.25",
        bottom_right_grade="B",
        center_symbol_sub="~",
    ),
)


def font_candidates(bold: bool) -> list[str]:
    windows = Path(r"C:\Windows\Fonts")
    if bold:
        return [
            str(windows / "arialbd.ttf"),
            str(windows / "bahnschrift.ttf"),
            str(windows / "segoeuib.ttf"),
            str(windows / "msyhbd.ttc"),
        ]
    return [
        str(windows / "arial.ttf"),
        str(windows / "bahnschrift.ttf"),
        str(windows / "segoeui.ttf"),
        str(windows / "msyh.ttc"),
    ]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in font_candidates(bold):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def meter_ratio(value: float, spec: MeterArtSpec) -> float:
    return (value - spec.min_value) / (spec.max_value - spec.min_value)


def value_to_angle(value: float, spec: MeterArtSpec) -> float:
    ratio = meter_ratio(value, spec)
    return spec.angle_min + ratio * (spec.angle_max - spec.angle_min)


def point_on_ray(origin: tuple[float, float], radius: float, angle_deg: float) -> tuple[float, float]:
    angle_rad = math.radians(angle_deg)
    return (
        origin[0] + radius * math.cos(angle_rad),
        origin[1] - radius * math.sin(angle_rad),
    )


def draw_centered_text(
    image: Image.Image,
    text: str,
    center_xy: tuple[float, float],
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int] | str,
) -> None:
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    draw.text((center_xy[0] - width / 2, center_xy[1] - height / 2), text, font=font, fill=fill)


def paste_rotated_text(
    image: Image.Image,
    text: str,
    center_xy: tuple[float, float],
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    angle_deg: float,
) -> None:
    scratch = Image.new("RGBA", (420, 180), (0, 0, 0, 0))
    draw = ImageDraw.Draw(scratch)
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    draw.text(((scratch.width - width) / 2, (scratch.height - height) / 2), text, font=font, fill=fill)
    rotated = scratch.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    image.alpha_composite(rotated, dest=(int(center_xy[0] - rotated.width / 2), int(center_xy[1] - rotated.height / 2)))


def draw_symbol_zone(image: Image.Image, precision: str, grade: str, origin_xy: tuple[int, int]) -> None:
    draw = ImageDraw.Draw(image)
    body_font = load_font(36, bold=False)
    small_font = load_font(22, bold=True)
    draw.text(origin_xy, "~", font=load_font(42, bold=False), fill=(10, 10, 10, 255))
    bell_x = origin_xy[0] + 34
    bell_y = origin_xy[1] + 8
    draw.arc((bell_x, bell_y, bell_x + 24, bell_y + 20), start=180, end=360, fill=(20, 20, 20, 255), width=2)
    draw.line((bell_x + 2, bell_y + 10, bell_x + 2, bell_y + 19), fill=(20, 20, 20, 255), width=2)
    draw.line((bell_x + 22, bell_y + 10, bell_x + 22, bell_y + 19), fill=(20, 20, 20, 255), width=2)
    draw.ellipse((bell_x + 9, bell_y + 19, bell_x + 15, bell_y + 25), fill=(20, 20, 20, 255))
    draw.text((origin_xy[0] + 64, origin_xy[1] + 2), precision, font=body_font, fill=(10, 10, 10, 255))
    draw.text((origin_xy[0] + 148, origin_xy[1] + 1), "I", font=load_font(46, bold=False), fill=(20, 20, 20, 255))

    cx = origin_xy[0] + 194
    cy = origin_xy[1] + 22
    radius_outer = 18
    radius_inner = 7
    points = []
    for index in range(10):
        angle = math.radians(-90 + index * 36)
        radius = radius_outer if index % 2 == 0 else radius_inner
        points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    draw.line(points + [points[0]], fill=(20, 20, 20, 255), width=2)
    draw_centered_text(image, "2", (cx, cy + 1), small_font, (20, 20, 20, 255))
    draw.text((origin_xy[0] + 218, origin_xy[1] + 2), grade, font=load_font(38, bold=False), fill=(10, 10, 10, 255))


def draw_screw(draw: ImageDraw.ImageDraw, center_xy: tuple[int, int], radius: int) -> None:
    x, y = center_xy
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(116, 84, 53, 235), outline=(63, 41, 20, 255), width=3)
    draw.line((x - radius * 0.45, y - radius * 0.45, x + radius * 0.45, y + radius * 0.45), fill=(25, 20, 18, 255), width=3)
    draw.line((x + radius * 0.45, y - radius * 0.45, x - radius * 0.45, y + radius * 0.45), fill=(25, 20, 18, 255), width=3)
    draw.ellipse((x - radius * 0.70, y - radius * 0.70, x + radius * 0.70, y + radius * 0.70), outline=(160, 130, 84, 180), width=2)


def draw_grid_texture(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    cell_w = 24
    cell_h = 18
    for y in range(y1 + 10, y2 - 8, cell_h):
        for x in range(x1 + 10, x2 - 8, cell_w):
            draw.rounded_rectangle(
                (x, y, x + cell_w - 8, y + cell_h - 7),
                radius=3,
                outline=(255, 255, 255, 90),
                width=1,
            )
            draw.line((x + 1, y + 1, x + cell_w - 10, y + 1), fill=(255, 255, 255, 55), width=1)
            draw.line((x + 1, y + 1, x + 1, y + cell_h - 9), fill=(255, 255, 255, 35), width=1)


def build_face(spec: MeterArtSpec) -> Image.Image:
    image = Image.new("RGBA", INSTRUMENT_SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    body_box = (42, 40, 918, 920)
    draw.rounded_rectangle(body_box, radius=22, fill=(236, 241, 246, 255))
    draw.rounded_rectangle((58, 56, 902, 904), radius=20, fill=(241, 245, 248, 255))

    panel_box = (78, 60, 882, 684)
    draw.rounded_rectangle(panel_box, radius=18, fill=(241, 245, 248, 255), outline=(219, 225, 229, 255), width=3)
    draw.rounded_rectangle((96, 78, 864, 666), radius=14, outline=(255, 255, 255, 160), width=2)

    center = (480, 766)
    arc_radius = 395
    arc_points = []
    for step in range(241):
        angle = spec.angle_min + (spec.angle_max - spec.angle_min) * step / 240
        arc_points.append(point_on_ray(center, arc_radius, angle))
    draw.line(arc_points, fill=(12, 12, 12, 255), width=8, joint="curve")

    value = spec.min_value
    while value <= spec.max_value + spec.tick_step * 0.5:
        angle = value_to_angle(value, spec)
        is_major = abs((value - spec.min_value) % spec.major_step) < 1e-8 or abs(spec.major_step - ((value - spec.min_value) % spec.major_step)) < 1e-8
        is_medium = abs((value - spec.min_value) % spec.medium_step) < 1e-8 or abs(spec.medium_step - ((value - spec.min_value) % spec.medium_step)) < 1e-8
        inner_radius = arc_radius - (100 if is_major else 74 if is_medium else 56)
        outer = point_on_ray(center, arc_radius + 2, angle)
        inner = point_on_ray(center, inner_radius, angle)
        draw.line((outer[0], outer[1], inner[0], inner[1]), fill=(10, 10, 10, 255), width=8 if is_major else 5 if is_medium else 3)
        value += spec.tick_step

    label_font = load_font(74, bold=False)
    for label_value, label in spec.primary_labels:
        angle = value_to_angle(label_value, spec)
        label_center = point_on_ray(center, arc_radius + 82, angle)
        paste_rotated_text(image, label, label_center, label_font, (12, 12, 12, 255), 90 - angle)

    if spec.meter_id == "voltage":
        draw_centered_text(image, spec.unit, (480, 448), load_font(180, bold=True), (10, 10, 10, 255))
        face_label_y = 558
        model_y = 620
        standard_y = 664
        symbol_origin = (628, 630)
        model_font = load_font(82, bold=False)
        standard_font = load_font(50, bold=False)
    else:
        draw_centered_text(image, spec.unit, (480, 430), load_font(168, bold=True), (10, 10, 10, 255))
        if spec.center_symbol_sub:
            draw_centered_text(image, spec.center_symbol_sub, (480, 544), load_font(110, bold=False), (10, 10, 10, 255))
        face_label_y = 558
        model_y = 636
        standard_y = 686
        symbol_origin = (628, 630)
        model_font = load_font(72, bold=False)
        standard_font = load_font(46, bold=False)

    if spec.meter_id == "voltage" and spec.center_symbol_sub:
        draw_centered_text(image, spec.center_symbol_sub, (480, 552), load_font(118, bold=False), (10, 10, 10, 255))

    if spec.face_label:
        draw_centered_text(image, spec.face_label, (480, face_label_y), load_font(56, bold=True), (12, 12, 12, 255))

    draw_centered_text(image, spec.model_label, (480, model_y), model_font, (10, 10, 10, 255))
    draw_centered_text(image, spec.standard_label, (480, standard_y), standard_font, (12, 12, 12, 255))
    draw_symbol_zone(image, spec.bottom_right_precision, spec.bottom_right_grade, symbol_origin)

    return image


def build_cover(_spec: MeterArtSpec) -> Image.Image:
    image = Image.new("RGBA", INSTRUMENT_SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    outer_box = (42, 40, 918, 920)
    inner_box = (66, 64, 894, 896)
    draw.rounded_rectangle(outer_box, radius=22, outline=(185, 194, 202, 255), width=3)
    draw.rounded_rectangle(inner_box, radius=18, outline=(250, 250, 250, 210), width=3)
    draw.rounded_rectangle((60, 58, 900, 902), radius=20, outline=(176, 184, 190, 155), width=2)
    draw.line((84, 72, 862, 72), fill=(255, 255, 255, 170), width=5)
    draw.line((96, 92, 834, 108), fill=(255, 255, 255, 88), width=3)
    draw.line((118, 112, 334, 172), fill=(255, 255, 255, 60), width=2)
    draw.line((606, 92, 744, 100), fill=(255, 255, 255, 86), width=3)

    plastic_fill = Image.new("RGBA", INSTRUMENT_SIZE, (0, 0, 0, 0))
    plastic_draw = ImageDraw.Draw(plastic_fill)
    plastic_draw.rectangle((74, 726, 886, 910), fill=(230, 236, 242, 220))
    draw_grid_texture(plastic_draw, (74, 726, 886, 910))
    plastic_fill = plastic_fill.filter(ImageFilter.GaussianBlur(radius=0.2))
    image.alpha_composite(plastic_fill)

    draw.rounded_rectangle((88, 700, 872, 730), radius=15, fill=(15, 15, 15, 215))
    draw.ellipse((398, 692, 562, 774), fill=(13, 13, 13, 240))

    draw.ellipse((406, 760, 554, 908), fill=(120, 125, 132, 225), outline=(235, 237, 240, 200), width=2)
    draw.ellipse((426, 780, 534, 888), fill=(12, 12, 12, 255))
    draw.line((485, 812, 510, 786), fill=(70, 70, 70, 220), width=4)

    for point in ((106, 104), (854, 104), (106, 846), (854, 846)):
        draw_screw(draw, point, 19)

    return image


def build_pointer(spec: MeterArtSpec) -> Image.Image:
    image = Image.new("RGBA", INSTRUMENT_SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    px, py = spec.pivot
    tail = 28
    tip_x = px + spec.pointer_length
    shaft_y = py
    draw.line((px - tail, shaft_y + 2, tip_x, shaft_y + 2), fill=(252, 252, 252, 230), width=7)
    draw.line((px - tail, shaft_y - 2, tip_x, shaft_y - 2), fill=(255, 78, 78, 245), width=3)
    draw.polygon(
        [
            (tip_x, shaft_y),
            (tip_x - 28, shaft_y - 7),
            (tip_x - 22, shaft_y + 1),
            (tip_x - 28, shaft_y + 8),
        ],
        fill=(255, 88, 88, 245),
    )
    draw.ellipse((px - 12, py - 12, px + 12, py + 12), fill=(235, 235, 235, 230))
    return image


def build_scene(spec: MeterArtSpec) -> Image.Image:
    raw_path = RAW_DIR / spec.raw_photo
    image = Image.open(raw_path).convert("RGBA")
    image = image.resize(SCENE_SIZE, Image.Resampling.LANCZOS)
    image = ImageEnhance.Sharpness(image).enhance(1.12)
    image = ImageEnhance.Contrast(image).enhance(1.04)
    return image


def save_image(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def build_assets_for_spec(spec: MeterArtSpec) -> None:
    meter_dir = ASSET_ROOT / spec.meter_id
    save_image(meter_dir / "face.png", build_face(spec))
    save_image(meter_dir / "cover.png", build_cover(spec))
    save_image(meter_dir / "pointer.png", build_pointer(spec))
    save_image(meter_dir / "scene.png", build_scene(spec))


def main() -> None:
    for spec in ART_SPECS:
        build_assets_for_spec(spec)
        print(f"Built assets for {spec.meter_id}")


if __name__ == "__main__":
    main()
