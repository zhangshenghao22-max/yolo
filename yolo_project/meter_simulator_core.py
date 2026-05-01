from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parent
from .paths import PROJECT_ROOT, SIMULATOR_CONFIGS_DIR
DEFAULT_SPECS_PATH = SIMULATOR_CONFIGS_DIR / "meter_specs.yaml"


@dataclass(frozen=True)
class MeterSpec:
    id: str
    title: str
    unit: str
    min_value: float
    max_value: float
    slider_resolution: float
    pointer_angle_min_deg: float
    pointer_angle_max_deg: float
    pivot_xy: tuple[int, int]
    pointer_length_px: int
    instrument_canvas_size: tuple[int, int]
    scene_canvas_size: tuple[int, int]
    scene_meter_origin_xy: tuple[int, int]
    asset_paths: dict[str, Path]


def _pair(value) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected a pair, got: {value!r}")
    return int(value[0]), int(value[1])


def load_specs(path: Path = DEFAULT_SPECS_PATH) -> dict[str, MeterSpec]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    meters = payload.get("meters", {})
    result: dict[str, MeterSpec] = {}
    for meter_id, item in meters.items():
        asset_paths = {name: (PROJECT_ROOT / rel_path).resolve() for name, rel_path in (item.get("asset_paths") or {}).items()}
        result[meter_id] = MeterSpec(
            id=item["id"],
            title=item["title"],
            unit=item["unit"],
            min_value=float(item["min_value"]),
            max_value=float(item["max_value"]),
            slider_resolution=float(item["slider_resolution"]),
            pointer_angle_min_deg=float(item["pointer_angle_min_deg"]),
            pointer_angle_max_deg=float(item["pointer_angle_max_deg"]),
            pivot_xy=_pair(item["pivot_xy"]),
            pointer_length_px=int(item["pointer_length_px"]),
            instrument_canvas_size=_pair(item["instrument_canvas_size"]),
            scene_canvas_size=_pair(item["scene_canvas_size"]),
            scene_meter_origin_xy=_pair(item["scene_meter_origin_xy"]),
            asset_paths=asset_paths,
        )
    return result


def quantize_value(value: float, resolution: float) -> float:
    if resolution <= 0:
        return value
    return round(value / resolution) * resolution


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


class MeterRenderer:
    def __init__(self, spec: MeterSpec) -> None:
        self.spec = spec
        self.face = Image.open(spec.asset_paths["face"]).convert("RGBA")
        self.cover = Image.open(spec.asset_paths["cover"]).convert("RGBA")
        self.pointer = Image.open(spec.asset_paths["pointer"]).convert("RGBA")
        self.scene = Image.open(spec.asset_paths["scene"]).convert("RGBA")

    def value_to_angle(self, value: float) -> float:
        ratio = (value - self.spec.min_value) / (self.spec.max_value - self.spec.min_value)
        return self.spec.pointer_angle_min_deg + ratio * (self.spec.pointer_angle_max_deg - self.spec.pointer_angle_min_deg)

    def render_instrument(self, value: float) -> Image.Image:
        value = clamp(quantize_value(value, self.spec.slider_resolution), self.spec.min_value, self.spec.max_value)
        angle = self.value_to_angle(value)
        rotated_pointer = self.pointer.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            center=self.spec.pivot_xy,
        )
        composed = self.face.copy()
        composed.alpha_composite(rotated_pointer)
        composed.alpha_composite(self.cover)
        return composed

    def render_scene(self, value: float) -> Image.Image:
        composed = self.scene.copy()
        instrument = self.render_instrument(value)
        composed.alpha_composite(instrument, dest=self.spec.scene_meter_origin_xy)
        return composed

    def render_mode(self, value: float, mode: str) -> Image.Image:
        if mode == "scene":
            return self.render_scene(value)
        return self.render_instrument(value)

    def render_preview(self, value: float, mode: str, max_size: tuple[int, int]) -> Image.Image:
        image = self.render_mode(value, mode)
        preview = image.copy()
        preview.thumbnail(max_size, Image.Resampling.LANCZOS)
        return preview
