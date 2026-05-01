from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import ImageTk

from .build_meter_assets import main as build_assets_main
from .meter_simulator_core import DEFAULT_SPECS_PATH, MeterRenderer, clamp, load_specs, quantize_value


APP_TITLE = "High-Fidelity Meter Simulator"
ROOT_DIR = Path(__file__).resolve().parent


def ensure_assets() -> None:
    specs = load_specs(DEFAULT_SPECS_PATH)
    missing = []
    for spec in specs.values():
        for asset_path in spec.asset_paths.values():
            if not asset_path.exists():
                missing.append(asset_path)
    if missing:
        build_assets_main()


def format_value(value: float, resolution: float, unit: str) -> str:
    if resolution >= 1:
        return f"{int(round(value))} {unit}"
    decimals = 0
    if resolution < 1:
        decimals = max(1, min(4, len(str(resolution).split(".")[-1].rstrip("0"))))
    return f"{value:.{decimals}f} {unit}"


class MeterPage(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, renderer: MeterRenderer) -> None:
        super().__init__(parent, padding=16)
        self.renderer = renderer
        self.spec = renderer.spec

        self.mode_var = tk.StringVar(value="instrument")
        self.value_var = tk.DoubleVar(value=self.spec.min_value)
        self.value_text_var = tk.StringVar()
        self.detail_text_var = tk.StringVar()
        self.preview_photo: ImageTk.PhotoImage | None = None
        self._building = False

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        preview_card = ttk.LabelFrame(self, text=f"{self.spec.title} Preview", padding=14)
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        preview_card.columnconfigure(0, weight=1)
        preview_card.rowconfigure(0, weight=1)

        self.preview_label = tk.Label(
            preview_card,
            bg="#d8d2c8",
            fg="#202428",
            text="Rendering preview...",
            font=("Segoe UI", 11),
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        control_card = ttk.LabelFrame(self, text="Controls", padding=14)
        control_card.grid(row=0, column=1, sticky="nsew")
        control_card.columnconfigure(0, weight=1)

        ttk.Label(control_card, text=self.spec.title, font=("Segoe UI", 16, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(
            control_card,
            text="Instrument mode shows the reconstructed meter only.\nScene mode composites it back into the photographed wall scene.",
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(8, 14))

        mode_row = ttk.Frame(control_card)
        mode_row.grid(row=2, column=0, sticky="ew")
        mode_row.columnconfigure(0, weight=1)
        mode_row.columnconfigure(1, weight=1)
        ttk.Radiobutton(mode_row, text="Instrument", value="instrument", variable=self.mode_var, command=self.refresh_preview).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(mode_row, text="Scene", value="scene", variable=self.mode_var, command=self.refresh_preview).grid(row=0, column=1, sticky="w")

        ttk.Label(control_card, text="Value").grid(row=3, column=0, sticky="w", pady=(18, 4))
        ttk.Label(control_card, textvariable=self.value_text_var, font=("Segoe UI", 24, "bold")).grid(row=4, column=0, sticky="w")
        ttk.Label(control_card, textvariable=self.detail_text_var).grid(row=5, column=0, sticky="w", pady=(4, 10))

        slider_frame = ttk.Frame(control_card)
        slider_frame.grid(row=6, column=0, sticky="ew", pady=(8, 10))
        slider_frame.columnconfigure(0, weight=1)
        self.scale = ttk.Scale(
            slider_frame,
            from_=self.spec.min_value,
            to=self.spec.max_value,
            command=self.on_scale,
            orient="horizontal",
        )
        self.scale.grid(row=0, column=0, sticky="ew")
        ttk.Label(
            slider_frame,
            text=f"{self.spec.min_value:g} {self.spec.unit}",
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Label(
            slider_frame,
            text=f"{self.spec.max_value:g} {self.spec.unit}",
        ).grid(row=1, column=0, sticky="e", pady=(6, 0))

        action_row = ttk.Frame(control_card)
        action_row.grid(row=7, column=0, sticky="ew", pady=(12, 0))
        action_row.columnconfigure((0, 1, 2), weight=1)
        ttk.Button(action_row, text="Min", command=lambda: self.set_value(self.spec.min_value)).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(action_row, text="Zero", command=self.set_zero).grid(row=0, column=1, sticky="ew", padx=3)
        ttk.Button(action_row, text="Max", command=lambda: self.set_value(self.spec.max_value)).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        ttk.Label(
            control_card,
            text="Separate meter pages are modeled independently.\nNo shared tick template is used between voltage and current.",
            justify="left",
        ).grid(row=8, column=0, sticky="w", pady=(16, 0))

        self.set_value(self.spec.min_value)

    def set_zero(self) -> None:
        zero_value = clamp(0.0, self.spec.min_value, self.spec.max_value)
        self.set_value(zero_value)

    def set_value(self, value: float) -> None:
        value = clamp(quantize_value(value, self.spec.slider_resolution), self.spec.min_value, self.spec.max_value)
        self._building = True
        self.value_var.set(value)
        self.scale.set(value)
        self._building = False
        self.refresh_preview()

    def on_scale(self, raw_value: str) -> None:
        if self._building:
            return
        value = clamp(quantize_value(float(raw_value), self.spec.slider_resolution), self.spec.min_value, self.spec.max_value)
        self._building = True
        self.value_var.set(value)
        self.scale.set(value)
        self._building = False
        self.refresh_preview()

    def refresh_preview(self) -> None:
        value = clamp(self.value_var.get(), self.spec.min_value, self.spec.max_value)
        mode = self.mode_var.get()
        preview_size = (820, 820) if mode == "instrument" else (820, 980)
        preview = self.renderer.render_preview(value, mode, preview_size)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_photo, text="")
        self.value_text_var.set(format_value(value, self.spec.slider_resolution, self.spec.unit))
        self.detail_text_var.set(
            f"Mode: {'Instrument' if mode == 'instrument' else 'Scene'} | "
            f"Range: {self.spec.min_value:g}-{self.spec.max_value:g} {self.spec.unit} | "
            f"Step: {self.spec.slider_resolution:g}"
        )


class MeterSimulatorApp:
    def __init__(self, root: tk.Tk) -> None:
        ensure_assets()
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1580x1020")
        self.root.minsize(1380, 900)
        self.root.configure(bg="#ebe6dc")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("TFrame", background="#ebe6dc")
        self.style.configure("TLabelframe", background="#f7f4ee", borderwidth=1, relief="solid")
        self.style.configure("TLabelframe.Label", background="#f7f4ee", font=("Segoe UI", 11, "bold"))
        self.style.configure("TLabel", background="#ebe6dc", foreground="#1b1f23", font=("Segoe UI", 10))
        self.style.configure("TLabelframe.TLabel", background="#f7f4ee")
        self.style.configure("TButton", font=("Segoe UI", 10))
        self.style.configure("TNotebook", background="#ebe6dc", tabmargins=(8, 6, 8, 0))
        self.style.configure("TNotebook.Tab", padding=(14, 8), font=("Segoe UI", 10, "bold"))

        container = ttk.Frame(root, padding=14)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        ttk.Label(
            container,
            text="High-Fidelity Analog Meter Simulator",
            font=("Segoe UI", 20, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 12))

        notebook = ttk.Notebook(container)
        notebook.grid(row=1, column=0, sticky="nsew")

        specs = load_specs(DEFAULT_SPECS_PATH)
        self.pages = []
        for meter_id in ("voltage", "current"):
            if meter_id not in specs:
                raise KeyError(f"Missing meter spec: {meter_id}")
            renderer = MeterRenderer(specs[meter_id])
            page = MeterPage(notebook, renderer)
            self.pages.append(page)
            notebook.add(page, text=specs[meter_id].title)

        self.status_var = tk.StringVar(
            value="Use the left preview to compare the reconstructed meter with the original style. Drag the slider to move the pointer in real time."
        )
        ttk.Label(container, textvariable=self.status_var).grid(row=2, column=0, sticky="ew", pady=(12, 0))


def main() -> None:
    try:
        root = tk.Tk()
        MeterSimulatorApp(root)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror(APP_TITLE, f"Failed to start the simulator:\n{exc}")
        raise


if __name__ == "__main__":
    main()
