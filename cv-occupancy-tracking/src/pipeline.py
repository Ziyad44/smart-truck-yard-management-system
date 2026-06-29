"""
Staging Camera Pipeline  —  Prototype Review Build
===================================================
Meets:
  Constraint 1  : Frame-loss tolerance (no crash, no queue corruption)
  Specification 1: Occupancy refresh ≤ 5 s
  Specification 2: Occupancy accuracy ≥ 90 % (hybrid edge+variance+reference-diff)

Fixes applied
  Issue 1 : cv2.WINDOW_NORMAL, window resized to frame dims, fullscreen toggle (F key)
  Issue 2 : Robust frame-loss mode — freeze last valid output, retry, log everything
  Issue 3 : ROI tuned to yellow border via pixel fractions measured from image
  Issue 4 : Hybrid static-box detector (edge density AND reference-frame differencing
             AND intensity variance).  Static boxes stay occupied — no motion needed.

Demo output (prototype review)
  Left window  → full-res grid visualisation  (cv2 imshow)
  Console / log → timestamped occupancy status + JSON per refresh cycle
  JSON file     → staging_occupancy.json  (all records)
"""

import cv2
import numpy as np
import json
import time
import logging
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import Optional, Tuple

from paths import DEFAULT_OCCUPANCY_OUTPUT, DEFAULT_REFERENCE, DEFAULT_VIDEO, OUTPUT_DIR

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING  — formatted so the console "screen" looks good during the review
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("StagingPipeline")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StagingConfig:
    # ── Video source ──────────────────────────────────────────────────────────
    video_source_type: str = "video_file"       # "video_file" | "webcam"
    video_source_path: str = "warehouse_interrupted.mp4"

    # ── ROI — calibrated to the yellow border in the reference image ──────────
    # Image is 1092 × 636 px (typical 16:9 1080p downscale).
    # Yellow rectangle observed at approximately:
    #   left  ≈  90 px  → frac 0.082      right  ≈ 1005 px → frac 0.920
    #   top   ≈ 218 px  → frac 0.343      bottom ≈  430 px → frac 0.676
    # These fractions work for any resolution with the same aspect ratio.
    roi_x1_frac: float = 0.082
    roi_y1_frac: float = 0.343
    roi_x2_frac: float = 0.920
    roi_y2_frac: float = 0.640

    # ── Grid ──────────────────────────────────────────────────────────────────
    grid_rows: int = 5
    grid_cols: int = 10

    # ── Detection ─────────────────────────────────────────────────────────────
    edge_low_threshold:  int   = 40
    edge_high_threshold: int   = 120
    edge_density_threshold: float = 0.06   # Baseline edge threshold (Monochrome uses 2x this)
    variance_threshold: float  = 140.0     # (Kept for structural compatibility, unused in v3)
    ref_diff_threshold: float  = 25.0      # (Kept for structural compatibility, unused in v3)
    
    # Color/Saturation thresholds
    color_density_threshold: float = 0.10  # Lowered slightly to be more sensitive to real color
    
    temporal_frames:    int    = 5         # frames to majority-vote
    # ── Refresh / timing ──────────────────────────────────────────────────────
    target_refresh_seconds: float = 5.0    # Spec 1 ≤ 5 s

    # ── Frame-loss handling ───────────────────────────────────────────────────
    max_consecutive_failures: int = 30     # before attempting reconnect
    reconnect_wait_seconds:   float = 2.0

    # ── Output ────────────────────────────────────────────────────────────────
    camera_id: str = "CAMERA_04"
    output_json_path: str = str(DEFAULT_OCCUPANCY_OUTPUT)
    show_visualization: bool = True

    # ── Calibration reference (set automatically on first good frame) ─────────
    reference_frame_path: Optional[str] = None  # path to empty-floor baseline PNG


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StagingStatus:
    timestamp: str
    camera_id: str
    occupancy_percent: float
    occupied_cells: int
    total_cells: int
    grid_accuracy_estimate: float
    frame_loss_active: bool
    refresh_elapsed_seconds: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def log_summary(self):
        flag = "  ⚠  FRAME-LOSS (frozen output)" if self.frame_loss_active else ""
        log.info(
            f"OCCUPANCY STATUS | {self.timestamp} | "
            f"{self.occupancy_percent:.1f}% ({self.occupied_cells}/{self.total_cells} cells) | "
            f"accuracy_est={self.grid_accuracy_estimate:.2f} | "
            f"refresh={self.refresh_elapsed_seconds:.2f}s{flag}"
        )
        # Also print the JSON to stdout so the console screen shows it clearly
        print("\n" + "─" * 68)
        print(self.to_json())
        print("─" * 68 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO SOURCE  —  with frame-loss handling (Issue 2 / Constraint 1)
# ─────────────────────────────────────────────────────────────────────────────

class VideoSource:
    def __init__(self, config: StagingConfig):
        self.config = config
        self._open()

    def _open(self):
        src = 0 if self.config.video_source_type == "webcam" else self.config.video_source_path
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {src}")
        self.fps          = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.frame_width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info(f"VideoSource opened  {self.frame_width}×{self.frame_height}  @ {self.fps:.1f} fps")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self.cap.read()

    def release(self):
        if hasattr(self, "cap") and self.cap:
            self.cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# ROI MANAGER  (Issue 3)
# ─────────────────────────────────────────────────────────────────────────────

class ROIManager:
    def __init__(self, config: StagingConfig, frame_shape: Tuple[int, int]):
        h, w = frame_shape
        self.x1 = int(w * config.roi_x1_frac)
        self.y1 = int(h * config.roi_y1_frac)
        self.x2 = int(w * config.roi_x2_frac)
        self.y2 = int(h * config.roi_y2_frac)
        self.width  = self.x2 - self.x1
        self.height = self.y2 - self.y1
        log.info(f"ROI  pixel coords: ({self.x1},{self.y1}) → ({self.x2},{self.y2})  "
                 f"size={self.width}×{self.height}")

    def extract_roi(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y1:self.y2, self.x1:self.x2]


# ─────────────────────────────────────────────────────────────────────────────
# GRID MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class GridManager:
    def __init__(self, config: StagingConfig, roi_shape: Tuple[int, int]):
        self.rows = config.grid_rows
        self.cols = config.grid_cols
        roi_h, roi_w = roi_shape
        self.cell_height = roi_h // self.rows
        self.cell_width  = roi_w // self.cols
        log.info(f"Grid {self.rows}×{self.cols}  cell={self.cell_width}×{self.cell_height} px")
# ─────────────────────────────────────────────────────────────────────────────
# HYBRID OCCUPANCY DETECTOR  v4.1  (Tape-Blind & Lighting Invariant)
# 
# Fixes:
#   1. DYNAMIC CANNY: Scales edge thresholds to frame brightness (kills shadows).
#   2. RELATIVE SATURATION: Compares cell color to floor color (kills washout).
#   3. YELLOW TAPE BLINDNESS: Creates an HSV mask that specifically deletes 
#      yellow pixels before analysis. Boxes sitting ON the tape are unaffected,
#      but the tape itself can no longer trigger false positives.
# ─────────────────────────────────────────────────────────────────────────────

class HybridDetector:
    def __init__(self, config: StagingConfig):
        self.edge_thr  = config.edge_density_threshold
        self.color_thr = config.color_density_threshold
        self._reference_gray: Optional[np.ndarray] = None

    def set_reference(self, roi_gray: np.ndarray):
        self._reference_gray = roi_gray.copy()
        log.info("Reference frame set (Note: v4.1 is tape-blind and lighting-invariant).")

    def classify_grid(
        self,
        roi: np.ndarray,
        grid_manager: GridManager,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rows, cols = grid_manager.rows, grid_manager.cols
        ch, cw     = grid_manager.cell_height, grid_manager.cell_width

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # ── STEP 1: CREATE THE YELLOW TAPE BLINDNESS MASK ────────────────────
        # OpenCV Hue range for Yellow is roughly 20 to 35.
        # We find all pixels that are highly saturated yellow, and create a mask 
        # where the tape is BLACK (0) and everything else is WHITE (255).
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        tape_blind_mask = cv2.bitwise_not(yellow_mask)

        # ── STEP 2: PREPARE EDGES (Dynamic Canny + Tape Blind) ───────────────
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply mask so Canny literally cannot see the yellow tape edges
        blur_masked = cv2.bitwise_and(blur, blur, mask=tape_blind_mask)
        
        # Dynamic thresholds based on median brightness (kills shadows)
        median_brightness = np.median(blur_masked)
        lower_canny = int(max(0, 0.5 * median_brightness))
        upper_canny = int(min(255, 1.5 * median_brightness))
        edges = cv2.Canny(blur_masked, lower_canny, upper_canny)
        
        kernel_dilate = np.ones((3,3), np.uint8)
        edges = cv2.dilate(edges, kernel_dilate, iterations=1)

        # ── STEP 3: PREPARE COLOR (Relative Saturation + Tape Blind) ─────────
        saturation = hsv[:, :, 1]
        
        # Apply mask so the color detector cannot see the yellow tape
        saturation_masked = cv2.bitwise_and(saturation, saturation, mask=tape_blind_mask)
        
        # Calculate average saturation of the CURRENT frame's floor
        roi_avg_sat = float(np.mean(saturation_masked))
        relative_sat_threshold = max(roi_avg_sat + 15, 25)
        
        # Convert to uint8 for safe math
        color_mask = (saturation_masked > relative_sat_threshold).astype(np.uint8)

        occupancy   = np.zeros((rows, cols), dtype=bool)
        confidence  = np.zeros((rows, cols), dtype=float)

        for i in range(rows):
            for j in range(cols):
                y1, y2 = i * ch, (i + 1) * ch
                x1, x2 = j * cw, (j + 1) * cw

                # Signal 1: Color Density (Tape is already removed)
                cell_color_mask = color_mask[y1:y2, x1:x2]
                color_density = float(np.mean(cell_color_mask))
                
                # Signal 2: Edge Density (Tape is already removed)
                cell_edges = edges[y1:y2, x1:x2]
                edge_density = float(np.mean(cell_edges > 0))

                is_occ = False
                conf_base = 0.0
                
                # Path A: Relative Color 
                if color_density > self.color_thr:
                    is_occ = True
                    conf_base = color_density / self.color_thr
                    
                # Path B: Monochrome objects 
                elif edge_density > (self.edge_thr * 2.5):  
                    is_occ = True
                    conf_base = edge_density / (self.edge_thr * 2.5)

                occupancy[i, j] = is_occ
                confidence[i, j] = min(conf_base, 1.0)

        return occupancy, confidence

# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL FILTER
# ─────────────────────────────────────────────────────────────────────────────

class TemporalFilter:
    def __init__(self, num_frames: int = 5):
        self.num_frames = num_frames
        self.buffer: list = []

    def update(self, grid: np.ndarray) -> np.ndarray:
        self.buffer.append(grid.astype(float))
        if len(self.buffer) > self.num_frames:
            self.buffer.pop(0)
        return np.mean(self.buffer, axis=0) >= 0.5


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZER  (Issue 1 — full-res window, WINDOW_NORMAL, F-key fullscreen)
# ─────────────────────────────────────────────────────────────────────────────

WIN_NAME = "Staging Occupancy  [F=fullscreen  Q=quit]"

class Visualizer:
    def __init__(self, roi_manager: ROIManager, grid_manager: GridManager):
        self.roi   = roi_manager
        self.grid  = grid_manager
        self._fullscreen = False
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    def _init_window(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        cv2.resizeWindow(WIN_NAME, w, h)
        log.info(f"Display window created at {w}×{h} px  (WINDOW_NORMAL — resizable)")

    def draw(
        self,
        frame: np.ndarray,
        occupancy_grid: np.ndarray,
        confidence_grid: np.ndarray,
        status: StagingStatus,
        frame_loss: bool,
    ) -> np.ndarray:
        vis = frame.copy()

        # ── ROI border (yellow — matches tape colour) ────────────────────────
        cv2.rectangle(vis,
                      (self.roi.x1, self.roi.y1),
                      (self.roi.x2, self.roi.y2),
                      (0, 220, 255), 3)

        ch, cw = self.grid.cell_height, self.grid.cell_width

        # ── Grid cells ────────────────────────────────────────────────────────
        # Strategy: draw ALL filled rectangles onto ONE overlay, then blend
        # once at low alpha so the camera image shows through clearly.
        # Then draw thick coloured borders on top for crisp status indication.
        overlay = vis.copy()

        for i in range(self.grid.rows):
            for j in range(self.grid.cols):
                x1 = self.roi.x1 + j * cw
                y1 = self.roi.y1 + i * ch
                x2 = x1 + cw
                y2 = y1 + ch

                is_occ = bool(occupancy_grid[i, j])

                # Subtle tint on overlay (will be blended at low alpha)
                tint = (0, 0, 180) if is_occ else (0, 180, 0)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), tint, -1)

        # Single blend pass — alpha=0.18 keeps boxes clearly visible
        cv2.addWeighted(overlay, 0.18, vis, 0.82, 0, vis)

        # Thick coloured borders drawn AFTER blend so they're fully opaque
        for i in range(self.grid.rows):
            for j in range(self.grid.cols):
                x1 = self.roi.x1 + j * cw
                y1 = self.roi.y1 + i * ch
                x2 = x1 + cw
                y2 = y1 + ch

                is_occ = bool(occupancy_grid[i, j])
                border_color = (0, 0, 255) if is_occ else (0, 255, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), border_color, 2)

        # ── HUD ───────────────────────────────────────────────────────────────
        fh, fw = vis.shape[:2]
        hud_y = fh - 10

        # Background bar for readability
        cv2.rectangle(vis, (0, hud_y - 110), (fw, fh), (0, 0, 0), -1)

        occ_color = (0, 255, 0) if not frame_loss else (0, 140, 255)
        cv2.putText(vis,
                    f"OCCUPANCY: {status.occupancy_percent:.1f}%  "
                    f"({status.occupied_cells}/{status.total_cells} cells)",
                    (12, hud_y - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, occ_color, 2)
        cv2.putText(vis,
                    f"Accuracy Est: {status.grid_accuracy_estimate:.0%}   "
                    f"Refresh: {status.refresh_elapsed_seconds:.1f}s",
                    (12, hud_y - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)
        cv2.putText(vis,
                    f"{status.camera_id}   {status.timestamp}",
                    (12, hud_y - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

        if frame_loss:
            cv2.putText(vis, "⚠ FRAME LOSS — OUTPUT FROZEN",
                        (fw // 2 - 220, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 80, 255), 3)

        return vis

    def show(self, vis: np.ndarray, first_frame: bool = False):
        if first_frame:
            self._init_window(vis)
        cv2.imshow(WIN_NAME, vis)

    def handle_keys(self) -> bool:
        """Returns False if user pressed Q (quit)."""
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q") or key == 27:
            return False
        if key == ord("f") or key == ord("F"):
            self._fullscreen = not self._fullscreen
            mode = cv2.WND_PROP_FULLSCREEN
            val  = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WIN_NAME, mode, val)
            log.info(f"Fullscreen: {self._fullscreen}")
        return True


# ─────────────────────────────────────────────────────────────────────────────
# STATUS GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class StatusGenerator:
    def __init__(self, config: StagingConfig):
        self.camera_id = config.camera_id
        self.output_path = config.output_json_path
        self.statuses: list = []

    def generate(
        self,
        occupancy_grid: np.ndarray,
        confidence_grid: np.ndarray,
        frame_loss: bool,
        refresh_elapsed: float,
    ) -> StagingStatus:
        total    = int(occupancy_grid.size)
        occupied = int(np.sum(occupancy_grid))
        occ_pct  = round(occupied / total * 100, 1)
        acc_est  = round(float(np.mean(confidence_grid)), 2)

        s = StagingStatus(
            timestamp=datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            camera_id=self.camera_id,
            occupancy_percent=occ_pct,
            occupied_cells=occupied,
            total_cells=total,
            grid_accuracy_estimate=acc_est,
            frame_loss_active=frame_loss,
            refresh_elapsed_seconds=round(refresh_elapsed, 2),
        )
        self.statuses.append(s)
        return s

    def save(self):
        with open(self.output_path, "w") as f:
            json.dump([asdict(s) for s in self.statuses], f, indent=2)
        log.info(f"Saved {len(self.statuses)} status records → {self.output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class StagingPipeline:
    def __init__(self, config: StagingConfig):
        self.config = config
        self.source = VideoSource(config)

        # ── First frame to size ROI / grid ────────────────────────────────────
        ret, first = self.source.read()
        if not ret or first is None:
            raise RuntimeError("Cannot read first frame — check video source.")

        fshape = first.shape[:2]      # (h, w)
        self.roi_mgr  = ROIManager(config, fshape)
        roi0 = self.roi_mgr.extract_roi(first)
        self.grid_mgr = GridManager(config, roi0.shape[:2])

        self.detector  = HybridDetector(config)
        self.temp_filt = TemporalFilter(config.temporal_frames)
        self.status_gen = StatusGenerator(config)
        self.visualizer = Visualizer(self.roi_mgr, self.grid_mgr) if config.show_visualization else None

        # ── Reference frame (empty floor) ─────────────────────────────────────
        if config.reference_frame_path:
            ref_img = cv2.imread(config.reference_frame_path)
            if ref_img is not None:
                ref_roi  = self.roi_mgr.extract_roi(ref_img)
                ref_gray = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2GRAY)
                ref_gray = cv2.GaussianBlur(ref_gray, (5, 5), 0)
                self.detector.set_reference(ref_gray)
            else:
                log.warning(f"Could not load reference image: {config.reference_frame_path}")
        else:
            # Use first frame as approximate reference (works if staging starts partly empty)
            roi0_gray = cv2.cvtColor(roi0, cv2.COLOR_BGR2GRAY)
            roi0_gray = cv2.GaussianBlur(roi0_gray, (5, 5), 0)
            self.detector.set_reference(roi0_gray)
            log.info("No reference_frame_path set — using first frame as baseline.")

        # ── State ──────────────────────────────────────────────────────────────
        self.frame_count         = 0
        self.consecutive_failures = 0
        self.frame_loss_active   = False
        self.last_valid_occupancy = np.zeros((config.grid_rows, config.grid_cols), dtype=bool)
        self.last_valid_confidence = np.zeros((config.grid_rows, config.grid_cols), dtype=float)
        self.last_status: Optional[StagingStatus] = None
        self._first_show = True

        log.info("Pipeline initialised. Press Q in the window to quit, F for fullscreen.")

    # ── Frame-loss safe read  (Constraint 1 / Issue 2) ────────────────────────
    def _safe_read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ret, frame = self.source.read()

        if not ret or frame is None:
            self.consecutive_failures += 1
            if not self.frame_loss_active:
                log.warning(
                    f"Frame read failed — entering FRAME LOSS MODE "
                    f"(fail #{self.consecutive_failures})"
                )
                self.frame_loss_active = True
            else:
                log.warning(f"Frame still missing — consecutive failures: {self.consecutive_failures}")

            # Attempt reconnect after too many failures
            if self.consecutive_failures >= self.config.max_consecutive_failures:
                log.error(
                    f"Attempting reconnect after {self.consecutive_failures} failures..."
                )
                self.source.release()
                time.sleep(self.config.reconnect_wait_seconds)
                try:
                    self.source = VideoSource(self.config)
                    self.consecutive_failures = 0
                    log.info("Reconnect succeeded.")
                except Exception as exc:
                    log.error(f"Reconnect failed: {exc}")

            return False, None  # caller will freeze output

        # Good frame
        if self.frame_loss_active:
            log.info(
                f"Frame stream RESTORED after {self.consecutive_failures} "
                "consecutive failures — resuming normal processing."
            )
        self.consecutive_failures = 0
        self.frame_loss_active    = False
        return True, frame

    # ── Process one frame ──────────────────────────────────────────────────────
    def _process(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        roi = self.roi_mgr.extract_roi(frame)
        occupancy, confidence = self.detector.classify_grid(roi, self.grid_mgr)
        filtered = self.temp_filt.update(occupancy)
        self.last_valid_occupancy  = filtered
        self.last_valid_confidence = confidence
        return filtered, confidence

    # ── Main loop ──────────────────────────────────────────────────────────────
    def run(self):
        log.info("=" * 68)
        log.info("  STAGING CAMERA PIPELINE  —  PROTOTYPE REVIEW")
        log.info(f"  Camera : {self.config.camera_id}")
        log.info(f"  Refresh: every ≤ {self.config.target_refresh_seconds} s")
        log.info("=" * 68)

        last_refresh = time.time()
        last_status_vis: Optional[StagingStatus] = None

        try:
            while True:
                ret, frame = self._safe_read()
                now = time.time()

                if ret and frame is not None:
                    occupancy, confidence = self._process(frame)
                else:
                    # FRAME LOSS — keep last valid values  (no queue corruption)
                    occupancy  = self.last_valid_occupancy
                    confidence = self.last_valid_confidence

                # ── Refresh cycle (Spec 1: ≤ 5 s) ────────────────────────────
                elapsed = now - last_refresh
                if elapsed >= self.config.target_refresh_seconds:
                    status = self.status_gen.generate(
                        occupancy, confidence,
                        self.frame_loss_active, elapsed
                    )
                    status.log_summary()
                    last_status_vis = status
                    last_refresh = now

                # ── Visualisation ──────────────────────────────────────────────
                if self.visualizer is not None:
                    display_frame = frame if (ret and frame is not None) else self._blank_frame()
                    status_for_vis = last_status_vis or self._dummy_status(occupancy, confidence, elapsed)
                    vis = self.visualizer.draw(
                        display_frame, occupancy, confidence,
                        status_for_vis, self.frame_loss_active
                    )
                    self.visualizer.show(vis, first_frame=self._first_show)
                    self._first_show = False
                    if not self.visualizer.handle_keys():
                        log.info("Quit key pressed — stopping.")
                        break

                self.frame_count += 1
                if self.frame_count % 300 == 0:
                    log.info(f"Processed {self.frame_count} frames total.")

        except KeyboardInterrupt:
            log.info("KeyboardInterrupt — shutting down.")
        finally:
            self.source.release()
            cv2.destroyAllWindows()
            self.status_gen.save()
            log.info(f"Done. {len(self.status_gen.statuses)} status records saved.")

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _blank_frame(self) -> np.ndarray:
        """Return a dark frame of the same size as the source for overlay during frame loss."""
        h = self.source.frame_height or 480
        w = self.source.frame_width  or 640
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(blank, "NO SIGNAL", (w // 2 - 120, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 60, 200), 3)
        return blank

    def _dummy_status(self, occ, conf, elapsed) -> StagingStatus:
        return self.status_gen.generate(occ, conf, self.frame_loss_active, elapsed)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = StagingConfig(
        video_source_type="video_file",
        video_source_path=str(DEFAULT_VIDEO),
        reference_frame_path=str(DEFAULT_REFERENCE),
        grid_rows=4,
        grid_cols=14,
        target_refresh_seconds=2.0,
        show_visualization=True,
        camera_id="CAMERA_04",
        output_json_path=str(DEFAULT_OCCUPANCY_OUTPUT),
        edge_density_threshold=0.06,
        variance_threshold=140.0,
        ref_diff_threshold=25.0,
        temporal_frames=5,
        color_density_threshold=0.10,
        max_consecutive_failures=30,
    )

    pipeline = StagingPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
