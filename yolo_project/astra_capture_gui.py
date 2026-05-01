from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from .extract_frames import (
    DEFAULT_OUTPUT_DIR as DEFAULT_FRAME_OUTPUT_DIR,
    ExtractionConfig,
    ensure_unique_output_dirs,
    extract_video,
    resolve_videos,
)
from .record_astra_video import (
    DEFAULT_OUTPUT_DIR as DEFAULT_VIDEO_OUTPUT_DIR,
    create_writer,
    make_output_path,
    open_camera,
    probe_cameras,
    sanitize_output_name,
)


ROOT = Path(__file__).resolve().parent
APP_TITLE = "ASTRA Pro YOLO Capture Studio"
PREVIEW_FALLBACK_SIZE = (1400, 900)


class CaptureStudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1680x980")
        self.root.minsize(1400, 860)
        self.root.configure(bg="#f4efe7")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("App.TFrame", background="#f4efe7")
        self.style.configure("Card.TLabelframe", background="#fbf8f2", borderwidth=1, relief="solid")
        self.style.configure("Card.TLabelframe.Label", background="#fbf8f2", foreground="#1f2933", font=("Microsoft YaHei UI", 11, "bold"))
        self.style.configure("App.TLabel", background="#f4efe7", foreground="#1f2933", font=("Microsoft YaHei UI", 10))
        self.style.configure("Card.TLabel", background="#fbf8f2", foreground="#1f2933", font=("Microsoft YaHei UI", 10))
        self.style.configure("App.TButton", font=("Microsoft YaHei UI", 10))
        self.style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))
        self.style.map("Accent.TButton", background=[("active", "#d7a73b"), ("!disabled", "#e0b24a")])
        self.style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 10, "bold"))

        self.camera_index_var = tk.StringVar()
        self.width_var = tk.StringVar(value="1280")
        self.height_var = tk.StringVar(value="720")
        self.fps_var = tk.StringVar(value="30")
        self.codec_var = tk.StringVar(value="mp4v")
        self.output_name_var = tk.StringVar(value="session")
        self.video_output_dir_var = tk.StringVar(value=str(DEFAULT_VIDEO_OUTPUT_DIR))
        self.capture_status_var = tk.StringVar(value="Idle")
        self.capture_target_var = tk.StringVar(value=str(DEFAULT_VIDEO_OUTPUT_DIR))

        self.source_path_var = tk.StringVar(value=str(DEFAULT_VIDEO_OUTPUT_DIR))
        self.frame_output_dir_var = tk.StringVar(value=str(DEFAULT_FRAME_OUTPUT_DIR))
        self.sample_mode_var = tk.StringVar(value="fps")
        self.sample_fps_var = tk.StringVar(value="2.0")
        self.every_n_var = tk.StringVar(value="15")
        self.jpg_quality_var = tk.StringVar(value="95")
        self.start_sec_var = tk.StringVar(value="0")
        self.end_sec_var = tk.StringVar(value="")
        self.limit_var = tk.StringVar(value="")
        self.extract_status_var = tk.StringVar(value="Ready")

        self.preview_cap: cv2.VideoCapture | None = None
        self.preview_backend = ""
        self.preview_frame = None
        self.preview_camera_index: int | None = None
        self.preview_after_id: str | None = None
        self.preview_photo: tk.PhotoImage | None = None
        self.preview_fps = 0.0
        self.preview_counter = 0
        self.preview_started_at = time.perf_counter()

        self.video_writer: cv2.VideoWriter | None = None
        self.recording_path: Path | None = None
        self.is_recording = False

        self.worker_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.extract_thread: threading.Thread | None = None
        self.is_closing = False

        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(150, self.poll_worker_queue)
        self.root.after(250, self.refresh_cameras)

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=7)
        self.root.columnconfigure(1, weight=4)
        self.root.rowconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=0)

        left = ttk.Frame(self.root, style="App.TFrame", padding=14)
        right = ttk.Frame(self.root, style="App.TFrame", padding=(0, 14, 14, 14))
        bottom = ttk.Frame(self.root, style="App.TFrame", padding=(14, 0, 14, 14))
        left.grid(row=0, column=0, sticky="nsew")
        right.grid(row=0, column=1, sticky="nsew")
        bottom.grid(row=1, column=0, columnspan=2, sticky="nsew")

        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        header = ttk.Frame(left, style="App.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.columnconfigure(0, weight=1)
        ttk.Label(
            header,
            text="ASTRA Pro YOLO Capture Studio",
            style="App.TLabel",
            font=("Microsoft YaHei UI", 18, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="采集 RGB 视频并拆分为 YOLO 标注图片",
            style="App.TLabel",
            font=("Microsoft YaHei UI", 10),
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        preview_card = ttk.LabelFrame(left, text="Camera Preview", style="Card.TLabelframe", padding=12)
        preview_card.grid(row=1, column=0, sticky="nsew")
        preview_card.columnconfigure(0, weight=1)
        preview_card.rowconfigure(0, weight=1)

        self.preview_label = tk.Label(
            preview_card,
            text="点击“刷新相机”后选择 ASTRA Pro，再点“启动预览”",
            bg="#111827",
            fg="#f9fafb",
            font=("Microsoft YaHei UI", 14, "bold"),
            relief="flat",
            justify="center",
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        capture_card = ttk.LabelFrame(right, text="Camera Controls", style="Card.TLabelframe", padding=12)
        capture_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        capture_card.columnconfigure(0, weight=1)
        self._build_capture_controls(capture_card)

        extract_card = ttk.LabelFrame(right, text="Frame Extraction", style="Card.TLabelframe", padding=12)
        extract_card.grid(row=1, column=0, sticky="nsew")
        extract_card.columnconfigure(0, weight=1)
        self._build_extract_controls(extract_card)

        log_card = ttk.LabelFrame(bottom, text="Log", style="Card.TLabelframe", padding=8)
        log_card.grid(row=0, column=0, sticky="nsew")
        log_card.columnconfigure(0, weight=1)
        log_card.rowconfigure(0, weight=1)
        self.log_text = tk.Text(
            log_card,
            height=5,
            wrap="word",
            bg="#fffdf8",
            fg="#1f2933",
            insertbackground="#1f2933",
            font=("Consolas", 10),
            relief="flat",
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_card, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log("GUI ready. Refresh cameras to detect the ASTRA Pro.")

    def _build_capture_controls(self, parent: ttk.LabelFrame) -> None:
        controls = ttk.Frame(parent, style="App.TFrame")
        controls.grid(row=0, column=0, sticky="ew")
        for column in range(6):
            controls.columnconfigure(column, weight=1 if column in {1, 3, 5} else 0)

        ttk.Label(controls, text="Width", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.width_var, width=10).grid(row=0, column=1, sticky="ew", padx=(6, 14))
        ttk.Label(controls, text="Height", style="Card.TLabel").grid(row=0, column=2, sticky="w")
        ttk.Entry(controls, textvariable=self.height_var, width=10).grid(row=0, column=3, sticky="ew", padx=(6, 14))
        ttk.Label(controls, text="FPS", style="Card.TLabel").grid(row=0, column=4, sticky="w")
        ttk.Entry(controls, textvariable=self.fps_var, width=10).grid(row=0, column=5, sticky="ew", padx=(6, 0))

        ttk.Label(controls, text="Codec", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(controls, textvariable=self.codec_var, width=10).grid(row=1, column=1, sticky="ew", padx=(6, 14), pady=(10, 0))
        ttk.Label(controls, text="Output Name", style="Card.TLabel").grid(row=1, column=2, sticky="w", pady=(10, 0))
        ttk.Entry(controls, textvariable=self.output_name_var, width=18).grid(row=1, column=3, columnspan=3, sticky="ew", padx=(6, 0), pady=(10, 0))

        ttk.Label(controls, text="Video Folder", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(controls, textvariable=self.video_output_dir_var).grid(row=2, column=1, columnspan=4, sticky="ew", padx=(6, 8), pady=(10, 0))
        ttk.Button(controls, text="Browse", style="App.TButton", command=self.choose_video_output_dir).grid(row=2, column=5, sticky="ew", pady=(10, 0))

        self.camera_tree = ttk.Treeview(
            controls,
            columns=("index", "backend", "size", "status", "note"),
            show="headings",
            height=3,
        )
        self.camera_tree.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(12, 0))
        self.camera_tree.heading("index", text="Index")
        self.camera_tree.heading("backend", text="Backend")
        self.camera_tree.heading("size", text="Size")
        self.camera_tree.heading("status", text="Readable")
        self.camera_tree.heading("note", text="Note")
        self.camera_tree.column("index", width=70, anchor="center")
        self.camera_tree.column("backend", width=110, anchor="center")
        self.camera_tree.column("size", width=110, anchor="center")
        self.camera_tree.column("status", width=90, anchor="center")
        self.camera_tree.column("note", width=320, anchor="w")
        self.camera_tree.bind("<<TreeviewSelect>>", self.on_camera_selected)

        button_row = ttk.Frame(controls, style="App.TFrame")
        button_row.grid(row=4, column=0, columnspan=6, sticky="ew", pady=(12, 0))
        for column in range(6):
            button_row.columnconfigure(column, weight=1)

        ttk.Button(button_row, text="刷新相机", style="App.TButton", command=self.refresh_cameras).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(button_row, text="启动预览", style="Accent.TButton", command=self.start_preview).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(button_row, text="停止预览", style="App.TButton", command=self.stop_preview).grid(row=0, column=2, sticky="ew", padx=6)
        ttk.Button(button_row, text="开始录制", style="Accent.TButton", command=self.start_recording).grid(row=0, column=3, sticky="ew", padx=6)
        ttk.Button(button_row, text="停止录制", style="App.TButton", command=self.stop_recording).grid(row=0, column=4, sticky="ew", padx=6)
        ttk.Button(button_row, text="打开视频目录", style="App.TButton", command=self.open_video_folder).grid(row=0, column=5, sticky="ew", padx=(6, 0))

        status_frame = ttk.Frame(controls, style="App.TFrame")
        status_frame.grid(row=5, column=0, columnspan=6, sticky="ew", pady=(12, 0))
        status_frame.columnconfigure(1, weight=1)
        ttk.Label(status_frame, text="Capture Status", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.capture_status_var, style="Card.TLabel", font=("Microsoft YaHei UI", 10, "bold")).grid(row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Label(status_frame, text="Current Output", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Label(status_frame, textvariable=self.capture_target_var, style="Card.TLabel").grid(row=1, column=1, sticky="w", padx=(10, 0), pady=(4, 0))

    def _build_extract_controls(self, parent: ttk.LabelFrame) -> None:
        body = ttk.Frame(parent, style="App.TFrame")
        body.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)
        body.columnconfigure(2, weight=0)
        body.columnconfigure(3, weight=0)

        ttk.Label(body, text="Video File / Folder", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(body, textvariable=self.source_path_var).grid(row=0, column=1, columnspan=3, sticky="ew", padx=(8, 0))
        ttk.Button(body, text="选视频", style="App.TButton", command=self.choose_source_file).grid(row=1, column=2, sticky="ew", padx=(8, 6), pady=(8, 0))
        ttk.Button(body, text="选目录", style="App.TButton", command=self.choose_source_dir).grid(row=1, column=3, sticky="ew", pady=(8, 0))

        ttk.Label(body, text="Frame Output Folder", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(body, textvariable=self.frame_output_dir_var).grid(row=2, column=1, columnspan=2, sticky="ew", padx=(8, 8), pady=(12, 0))
        ttk.Button(body, text="Browse", style="App.TButton", command=self.choose_frame_output_dir).grid(row=2, column=3, sticky="ew", pady=(12, 0))

        mode_box = ttk.Frame(body, style="App.TFrame")
        mode_box.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(14, 0))
        ttk.Radiobutton(mode_box, text="按采样 FPS", value="fps", variable=self.sample_mode_var, command=self.update_sample_mode).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(mode_box, text="按每 N 帧", value="every_n", variable=self.sample_mode_var, command=self.update_sample_mode).grid(row=0, column=1, sticky="w", padx=(18, 0))

        ttk.Label(body, text="Sample FPS", style="Card.TLabel").grid(row=4, column=0, sticky="w", pady=(10, 0))
        self.sample_fps_entry = ttk.Entry(body, textvariable=self.sample_fps_var)
        self.sample_fps_entry.grid(row=4, column=1, sticky="ew", padx=(8, 8), pady=(10, 0))
        ttk.Label(body, text="Every N Frames", style="Card.TLabel").grid(row=4, column=2, sticky="w", pady=(10, 0))
        self.every_n_entry = ttk.Entry(body, textvariable=self.every_n_var, width=10)
        self.every_n_entry.grid(row=4, column=3, sticky="ew", pady=(10, 0))

        ttk.Label(body, text="Start Sec", style="Card.TLabel").grid(row=5, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(body, textvariable=self.start_sec_var).grid(row=5, column=1, sticky="ew", padx=(8, 8), pady=(10, 0))
        ttk.Label(body, text="End Sec", style="Card.TLabel").grid(row=5, column=2, sticky="w", pady=(10, 0))
        ttk.Entry(body, textvariable=self.end_sec_var).grid(row=5, column=3, sticky="ew", pady=(10, 0))

        ttk.Label(body, text="JPG Quality", style="Card.TLabel").grid(row=6, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(body, textvariable=self.jpg_quality_var).grid(row=6, column=1, sticky="ew", padx=(8, 8), pady=(10, 0))
        ttk.Label(body, text="Limit", style="Card.TLabel").grid(row=6, column=2, sticky="w", pady=(10, 0))
        ttk.Entry(body, textvariable=self.limit_var).grid(row=6, column=3, sticky="ew", pady=(10, 0))

        action_row = ttk.Frame(body, style="App.TFrame")
        action_row.grid(row=7, column=0, columnspan=4, sticky="ew", pady=(16, 0))
        action_row.columnconfigure(0, weight=1)
        action_row.columnconfigure(1, weight=1)
        action_row.columnconfigure(2, weight=1)
        self.extract_button = ttk.Button(action_row, text="开始拆图", style="Accent.TButton", command=self.start_extraction)
        self.extract_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(action_row, text="打开图片目录", style="App.TButton", command=self.open_frame_folder).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(action_row, text="填入最新视频目录", style="App.TButton", command=self.use_default_video_folder).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        ttk.Label(body, text="Extraction Status", style="Card.TLabel").grid(row=8, column=0, sticky="w", pady=(14, 0))
        ttk.Label(body, textvariable=self.extract_status_var, style="Card.TLabel", font=("Microsoft YaHei UI", 10, "bold")).grid(row=8, column=1, columnspan=3, sticky="w", padx=(8, 0), pady=(14, 0))

        note = (
            "流程建议：\n"
            "1. 刷新相机并启动预览\n"
            "2. 点击“开始录制”采集视频\n"
            "3. 录完后在右侧选择视频或视频目录\n"
            "4. 点击“开始拆图”生成 JPG 和 frames.csv"
        )
        ttk.Label(body, text=note, style="Card.TLabel", justify="left").grid(row=9, column=0, columnspan=4, sticky="w", pady=(18, 0))
        self.update_sample_mode()

    def log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{timestamp}] {message}\n")
        self.log_text.see("end")

    def on_camera_selected(self, _event=None) -> None:
        selected = self.camera_tree.selection()
        if not selected:
            return
        camera_index = self.camera_tree.item(selected[0], "values")[0]
        self.camera_index_var.set(str(camera_index))

    def choose_video_output_dir(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.video_output_dir_var.get() or str(ROOT))
        if chosen:
            self.video_output_dir_var.set(chosen)
            self.capture_target_var.set(chosen)

    def choose_frame_output_dir(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.frame_output_dir_var.get() or str(ROOT))
        if chosen:
            self.frame_output_dir_var.set(chosen)

    def choose_source_file(self) -> None:
        chosen = filedialog.askopenfilename(
            initialdir=self.source_path_var.get() or str(DEFAULT_VIDEO_OUTPUT_DIR),
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")],
        )
        if chosen:
            self.source_path_var.set(chosen)

    def choose_source_dir(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.source_path_var.get() or str(DEFAULT_VIDEO_OUTPUT_DIR))
        if chosen:
            self.source_path_var.set(chosen)

    def use_default_video_folder(self) -> None:
        self.source_path_var.set(self.video_output_dir_var.get() or str(DEFAULT_VIDEO_OUTPUT_DIR))

    def open_video_folder(self) -> None:
        self.open_folder(Path(self.video_output_dir_var.get()))

    def open_frame_folder(self) -> None:
        self.open_folder(Path(self.frame_output_dir_var.get()))

    def open_folder(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))
        except OSError as exc:
            messagebox.showerror("Open Folder Failed", str(exc), parent=self.root)

    def get_capture_settings(self) -> tuple[int, int, float, str, Path, str]:
        try:
            width = int(self.width_var.get().strip())
            height = int(self.height_var.get().strip())
            fps = float(self.fps_var.get().strip())
        except ValueError as exc:
            raise ValueError("Width, height, and FPS must be numeric.") from exc

        codec = self.codec_var.get().strip()
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be greater than 0.")
        if fps <= 0:
            raise ValueError("FPS must be greater than 0.")
        if len(codec) != 4:
            raise ValueError("Codec must be four characters, for example mp4v.")

        output_dir = Path(self.video_output_dir_var.get().strip() or DEFAULT_VIDEO_OUTPUT_DIR)
        output_name = sanitize_output_name(self.output_name_var.get())
        return width, height, fps, codec, output_dir, output_name

    def refresh_cameras(self) -> None:
        try:
            width, height, fps, _codec, _output_dir, _output_name = self.get_capture_settings()
        except ValueError as exc:
            messagebox.showerror("Invalid Capture Settings", str(exc), parent=self.root)
            return

        self.log("Probing camera indices 0..5...")
        probes = probe_cameras(width, height, fps)
        previous = self.camera_index_var.get()

        for item_id in self.camera_tree.get_children():
            self.camera_tree.delete(item_id)

        readable_items: list[tuple[str, str]] = []
        selected_item_id: str | None = None
        for probe in probes:
            item_id = self.camera_tree.insert(
                "",
                "end",
                values=(
                    probe.index,
                    probe.backend,
                    f"{probe.width}x{probe.height}" if probe.readable else "-",
                    "Yes" if probe.readable else "No",
                    probe.note or "-",
                ),
            )
            if probe.readable:
                readable_items.append((item_id, str(probe.index)))
            if previous and previous == str(probe.index):
                selected_item_id = item_id

        if selected_item_id is not None:
            self.camera_tree.selection_set(selected_item_id)
            self.camera_tree.focus(selected_item_id)
            self.camera_index_var.set(previous)
        elif len(readable_items) == 1:
            item_id, camera_index = readable_items[0]
            self.camera_tree.selection_set(item_id)
            self.camera_tree.focus(item_id)
            self.camera_index_var.set(camera_index)
        else:
            self.camera_index_var.set("")

        readable_count = len(readable_items)
        if readable_count == 0:
            self.capture_status_var.set("No readable cameras")
            self.log("No readable cameras found.")
        else:
            self.capture_status_var.set(f"{readable_count} readable camera(s)")
            self.log(f"Found {readable_count} readable camera(s).")

    def get_selected_camera_index(self) -> int:
        selected = self.camera_tree.selection()
        if not selected:
            raise ValueError("Select the ASTRA Pro camera from the camera list first.")
        value = self.camera_tree.item(selected[0], "values")[0]
        return int(value)

    def start_preview(self) -> None:
        try:
            width, height, fps, _codec, _output_dir, _output_name = self.get_capture_settings()
            camera_index = self.get_selected_camera_index()
        except ValueError as exc:
            messagebox.showerror("Cannot Start Preview", str(exc), parent=self.root)
            return

        self.stop_preview(clear_message=False)

        try:
            cap, frame, backend = open_camera(camera_index, width, height, fps)
        except RuntimeError as exc:
            messagebox.showerror("Camera Open Failed", str(exc), parent=self.root)
            self.log(str(exc))
            return

        self.preview_cap = cap
        self.preview_frame = frame
        self.preview_backend = backend
        self.preview_camera_index = camera_index
        self.preview_fps = 0.0
        self.preview_counter = 0
        self.preview_started_at = time.perf_counter()
        self.capture_status_var.set(f"Previewing camera {camera_index} ({backend})")
        self.capture_target_var.set(str(Path(self.video_output_dir_var.get())))
        self.log(f"Preview started for camera {camera_index} using {backend}.")
        self.schedule_preview_tick()

    def schedule_preview_tick(self) -> None:
        if self.preview_after_id is not None:
            self.root.after_cancel(self.preview_after_id)
        self.preview_after_id = self.root.after(15, self.update_preview)

    def update_preview(self) -> None:
        if self.preview_cap is None or self.preview_frame is None:
            return

        frame = self.preview_frame
        if self.is_recording and self.video_writer is not None:
            self.video_writer.write(frame)

        self.preview_counter += 1
        now = time.perf_counter()
        elapsed = now - self.preview_started_at
        if elapsed >= 1.0:
            self.preview_fps = self.preview_counter / elapsed
            self.preview_counter = 0
            self.preview_started_at = now

        overlay = frame.copy()
        overlay_lines = [
            f"Camera: {self.preview_camera_index}",
            f"Backend: {self.preview_backend}",
            f"Resolution: {frame.shape[1]}x{frame.shape[0]}",
            f"Preview FPS: {self.preview_fps:.1f}",
            f"Status: {'RECORDING' if self.is_recording else 'PREVIEW'}",
        ]
        if self.recording_path is not None:
            overlay_lines.append(f"File: {self.recording_path.name}")
        self.render_preview(self.draw_preview_overlay(overlay, overlay_lines, self.is_recording))

        ok, next_frame = self.preview_cap.read()
        if not ok or next_frame is None:
            self.stop_preview(clear_message=False)
            messagebox.showerror("Preview Ended", "Camera stream ended unexpectedly.", parent=self.root)
            self.log("Camera stream ended unexpectedly.")
            return

        self.preview_frame = next_frame
        self.schedule_preview_tick()

    def draw_preview_overlay(self, frame, lines: list[str], recording: bool) -> object:
        panel = frame.copy()
        panel_height = min(frame.shape[0] - 10, 24 + len(lines) * 28)
        cv2.rectangle(panel, (10, 10), (frame.shape[1] - 10, panel_height), (10, 17, 31), -1)
        cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)

        y = 36
        for index, line in enumerate(lines):
            color = (86, 211, 100) if recording and index == 4 else (245, 247, 250)
            cv2.putText(
                frame,
                line,
                (24, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                color,
                2,
                cv2.LINE_AA,
            )
            y += 28
        return frame

    def render_preview(self, frame) -> None:
        preview = self.fit_frame(frame, self.get_preview_bounds())
        ok, buffer = cv2.imencode(".ppm", preview)
        if not ok:
            raise RuntimeError("Failed to encode preview frame for Tkinter.")
        self.preview_photo = tk.PhotoImage(data=buffer.tobytes(), format="PPM")
        self.preview_label.configure(image=self.preview_photo, text="")

    def get_preview_bounds(self) -> tuple[int, int]:
        width = max(self.preview_label.winfo_width() - 12, 1)
        height = max(self.preview_label.winfo_height() - 12, 1)
        if width < 200 or height < 200:
            return PREVIEW_FALLBACK_SIZE
        return width, height

    def fit_frame(self, frame, bounds: tuple[int, int]) -> object:
        max_width, max_height = bounds
        height, width = frame.shape[:2]
        scale = min(max_width / width, max_height / height)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def start_recording(self) -> None:
        if self.preview_cap is None or self.preview_frame is None:
            messagebox.showwarning("Preview Required", "Start the camera preview before recording.", parent=self.root)
            return
        if self.is_recording:
            return

        try:
            _width, _height, fps, codec, output_dir, output_name = self.get_capture_settings()
        except ValueError as exc:
            messagebox.showerror("Invalid Recording Settings", str(exc), parent=self.root)
            return

        output_path = make_output_path(output_dir, output_name)
        try:
            self.video_writer = create_writer(
                output_path,
                codec,
                fps,
                frame_width=self.preview_frame.shape[1],
                frame_height=self.preview_frame.shape[0],
            )
        except RuntimeError as exc:
            messagebox.showerror("Recording Failed", str(exc), parent=self.root)
            self.log(str(exc))
            return

        self.recording_path = output_path
        self.is_recording = True
        self.capture_status_var.set(f"Recording camera {self.preview_camera_index}")
        self.capture_target_var.set(str(output_path))
        self.log(f"Recording started: {output_path}")

    def stop_recording(self) -> None:
        if self.video_writer is not None:
            self.video_writer.release()
        if self.is_recording and self.recording_path is not None:
            self.log(f"Recording saved: {self.recording_path}")

        self.video_writer = None
        self.is_recording = False
        self.recording_path = None

        if self.preview_cap is not None and self.preview_camera_index is not None:
            self.capture_status_var.set(f"Previewing camera {self.preview_camera_index} ({self.preview_backend})")
        else:
            self.capture_status_var.set("Idle")
        self.capture_target_var.set(str(Path(self.video_output_dir_var.get())))

    def stop_preview(self, clear_message: bool = True) -> None:
        if self.preview_after_id is not None:
            self.root.after_cancel(self.preview_after_id)
            self.preview_after_id = None

        self.stop_recording()

        if self.preview_cap is not None:
            self.preview_cap.release()

        self.preview_cap = None
        self.preview_frame = None
        self.preview_backend = ""
        self.preview_camera_index = None
        self.preview_photo = None
        self.preview_label.configure(image="", text="点击“刷新相机”后选择 ASTRA Pro，再点“启动预览”")
        if clear_message:
            self.capture_status_var.set("Idle")
            self.log("Preview stopped.")

    def update_sample_mode(self) -> None:
        if self.sample_mode_var.get() == "fps":
            self.sample_fps_entry.configure(state="normal")
            self.every_n_entry.configure(state="disabled")
        else:
            self.sample_fps_entry.configure(state="disabled")
            self.every_n_entry.configure(state="normal")

    def build_extraction_config(self) -> tuple[Path, ExtractionConfig]:
        source_text = self.source_path_var.get().strip()
        if not source_text:
            raise ValueError("Choose a video file or folder first.")
        source = Path(source_text)

        output_dir = Path(self.frame_output_dir_var.get().strip() or DEFAULT_FRAME_OUTPUT_DIR)

        try:
            jpg_quality = int(self.jpg_quality_var.get().strip())
            start_sec = float(self.start_sec_var.get().strip() or "0")
        except ValueError as exc:
            raise ValueError("JPG quality and start time must be numeric.") from exc

        end_text = self.end_sec_var.get().strip()
        limit_text = self.limit_var.get().strip()
        try:
            end_sec = None if not end_text else float(end_text)
        except ValueError as exc:
            raise ValueError("End time must be numeric.") from exc
        try:
            limit = None if not limit_text else int(limit_text)
        except ValueError as exc:
            raise ValueError("Limit must be an integer.") from exc

        if not 0 <= jpg_quality <= 100:
            raise ValueError("JPG quality must be between 0 and 100.")
        if start_sec < 0:
            raise ValueError("Start time must be greater than or equal to 0.")
        if end_sec is not None and end_sec <= start_sec:
            raise ValueError("End time must be greater than start time.")
        if limit is not None and limit <= 0:
            raise ValueError("Limit must be a positive integer.")

        sample_fps: float | None
        every_n: int | None
        if self.sample_mode_var.get() == "fps":
            try:
                sample_fps = float(self.sample_fps_var.get().strip())
            except ValueError as exc:
                raise ValueError("Sample FPS must be numeric.") from exc
            if sample_fps <= 0:
                raise ValueError("Sample FPS must be greater than 0.")
            every_n = None
        else:
            try:
                every_n = int(self.every_n_var.get().strip())
            except ValueError as exc:
                raise ValueError("Every N Frames must be an integer.") from exc
            if every_n <= 0:
                raise ValueError("Every N Frames must be greater than 0.")
            sample_fps = None

        config = ExtractionConfig(
            output_dir=output_dir.resolve(),
            sample_fps=sample_fps,
            every_n=every_n,
            jpg_quality=jpg_quality,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
        )
        return source, config

    def start_extraction(self) -> None:
        if self.extract_thread is not None and self.extract_thread.is_alive():
            messagebox.showinfo("Extraction Running", "A frame extraction task is already running.", parent=self.root)
            return

        try:
            source, config = self.build_extraction_config()
        except ValueError as exc:
            messagebox.showerror("Invalid Extraction Settings", str(exc), parent=self.root)
            return

        self.extract_status_var.set("Extracting...")
        self.extract_button.configure(state="disabled")
        self.log(f"Starting frame extraction from {source}")

        self.extract_thread = threading.Thread(
            target=self.run_extraction_worker,
            args=(source, config),
            daemon=True,
        )
        self.extract_thread.start()

    def run_extraction_worker(self, source: Path, config: ExtractionConfig) -> None:
        try:
            videos = resolve_videos(source)
            ensure_unique_output_dirs(videos, config.output_dir)
            total_frames = 0
            for video in videos:
                self.worker_queue.put(("log", f"Extracting frames from {video.name}"))
                saved_count, output_dir = extract_video(video, config)
                total_frames += saved_count
                self.worker_queue.put(("log", f"{video.name}: saved {saved_count} frames -> {output_dir}"))
            self.worker_queue.put(("done", f"Done. Extracted {total_frames} frames from {len(videos)} video(s)."))
        except Exception as exc:
            self.worker_queue.put(("error", str(exc)))

    def poll_worker_queue(self) -> None:
        while True:
            try:
                event, payload = self.worker_queue.get_nowait()
            except queue.Empty:
                break

            if event == "log":
                self.log(payload)
            elif event == "done":
                self.log(payload)
                self.extract_status_var.set("Completed")
                self.extract_button.configure(state="normal")
                messagebox.showinfo("Extraction Complete", payload, parent=self.root)
            elif event == "error":
                self.log(f"Extraction failed: {payload}")
                self.extract_status_var.set("Failed")
                self.extract_button.configure(state="normal")
                messagebox.showerror("Extraction Failed", payload, parent=self.root)

        if not self.is_closing:
            self.root.after(150, self.poll_worker_queue)

    def on_close(self) -> None:
        self.is_closing = True
        self.stop_preview(clear_message=False)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CaptureStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
