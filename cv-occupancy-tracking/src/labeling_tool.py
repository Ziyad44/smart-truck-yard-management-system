"""
Ground Truth Labeling Tool
==========================
Controls:
  SPACE       → Pause / Resume
  LEFT/RIGHT  → Step 1 frame backward/forward (when paused)
  Mouse Click → Toggle cell occupied (red) / empty (green)
  S           → Save current frame as ground truth
  Z           → Undo last saved annotation
  Q / ESC     → Quit and save everything to ground_truth.json

The grid uses the SAME ROI and cell sizes as your main pipeline.
"""

import cv2
import numpy as np
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional

from paths import DEFAULT_GROUND_TRUTH, DEFAULT_VIDEO

VIDEO_PATH = str(DEFAULT_VIDEO)

ROI_X1_FRAC = 0.082
ROI_Y1_FRAC = 0.343
ROI_X2_FRAC = 0.920
ROI_Y2_FRAC = 0.640

GRID_ROWS = 4
GRID_COLS = 14
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_JSON = str(DEFAULT_GROUND_TRUTH)
WIN_NAME = "Labeling Tool  [SPACE=pause  CLICK=toggle  S=save  Q=quit]"

# Colors
COLOR_OCCUPIED_FILL = (0, 0, 180)      # Blue tint
COLOR_EMPTY_FILL    = (0, 180, 0)       # Green tint
COLOR_OCCUPIED_BORDER = (0, 0, 255)     # Red border
COLOR_EMPTY_BORDER    = (0, 255, 0)     # Green border
COLOR_ROI_BORDER      = (0, 220, 255)   # Yellow
COLOR_HUD_BG         = (0, 0, 0)
COLOR_HUD_TEXT        = (220, 220, 220)
COLOR_HUD_HIGHLIGHT   = (0, 255, 255)


@dataclass
class GroundTruthRecord:
    frame_number: int
    timestamp_sec: float
    grid: List[List[int]]   # 1 = occupied, 0 = empty


class LabelingTool:
    def __init__(self):
        # Open video
        self.cap = cv2.VideoCapture(VIDEO_PATH)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open: {VIDEO_PATH}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate ROI in pixels (same formula as your pipeline)
        self.roi_x1 = int(self.frame_w * ROI_X1_FRAC)
        self.roi_y1 = int(self.frame_h * ROI_Y1_FRAC)
        self.roi_x2 = int(self.frame_w * ROI_X2_FRAC)
        self.roi_y2 = int(self.frame_h * ROI_Y2_FRAC)
        self.roi_w = self.roi_x2 - self.roi_x1
        self.roi_h = self.roi_y2 - self.roi_y1

        # Cell sizes (same formula as your pipeline)
        self.cell_w = self.roi_w // GRID_COLS
        self.cell_h = self.roi_h // GRID_ROWS

        # State
        self.current_frame_num = 0
        self.paused = False
        self.current_grid = [[0] * GRID_COLS for _ in range(GRID_ROWS)]
        self.annotations: List[GroundTruthRecord] = []

        # Read first frame
        ret, self.frame = self.cap.read()
        if not ret:
            raise RuntimeError("Cannot read first frame")

        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_NAME, self.frame_w, self.frame_h)

        print("=" * 60)
        print("  LABELING TOOL")
        print(f"  Video: {VIDEO_PATH}")
        print(f"  Frames: {self.total_frames}  FPS: {self.fps:.1f}")
        print(f"  Grid: {GRID_ROWS}x{GRID_COLS}  Cell: {self.cell_w}x{self.cell_h}px")
        print(f"  ROI: ({self.roi_x1},{self.roi_y1}) → ({self.roi_x2},{self.roi_y2})")
        print("=" * 60)
        print("  SPACE=Pause  Click=Toggle  S=Save  Z=Undo  Q=Quit")
        print("=" * 60)

    def _get_cell_from_click(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        """Convert mouse click to (row, col) or None if outside grid."""
        if not (self.roi_x1 <= x < self.roi_x2 and self.roi_y1 <= y < self.roi_y2):
            return None
        col = (x - self.roi_x1) // self.cell_w
        row = (y - self.roi_y1) // self.cell_h
        if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
            return row, col
        return None

    def _draw(self):
        vis = self.frame.copy()

        # Draw filled cells with tinted overlay
        overlay = vis.copy()
        for i in range(GRID_ROWS):
            for j in range(GRID_COLS):
                x1 = self.roi_x1 + j * self.cell_w
                y1 = self.roi_y1 + i * self.cell_h
                x2 = x1 + self.cell_w
                y2 = y1 + self.cell_h
                is_occ = self.current_grid[i][j] == 1
                tint = COLOR_OCCUPIED_FILL if is_occ else COLOR_EMPTY_FILL
                cv2.rectangle(overlay, (x1, y1), (x2, y2), tint, -1)
        cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

        # Draw cell borders (opaque)
        for i in range(GRID_ROWS):
            for j in range(GRID_COLS):
                x1 = self.roi_x1 + j * self.cell_w
                y1 = self.roi_y1 + i * self.cell_h
                x2 = x1 + self.cell_w
                y2 = y1 + self.cell_h
                is_occ = self.current_grid[i][j] == 1
                border = COLOR_OCCUPIED_BORDER if is_occ else COLOR_EMPTY_BORDER
                cv2.rectangle(vis, (x1, y1), (x2, y2), border, 2)

        # Draw cell labels (row,col) small in corner
        for i in range(GRID_ROWS):
            for j in range(GRID_COLS):
                x1 = self.roi_x1 + j * self.cell_w + 3
                y1 = self.roi_y1 + i * self.cell_h + 14
                cv2.putText(vis, f"{i},{j}", (x1, y1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

        # ROI outer border
        cv2.rectangle(vis, (self.roi_x1, self.roi_y1),
                      (self.roi_x2, self.roi_y2), COLOR_ROI_BORDER, 3)

        # HUD bar at bottom
        hud_h = 90
        cv2.rectangle(vis, (0, self.frame_h - hud_h),
                      (self.frame_w, self.frame_h), COLOR_HUD_BG, -1)

        timestamp = self.current_frame_num / self.fps
        minutes = int(timestamp) // 60
        seconds = timestamp % 60

        occupied_count = sum(sum(row) for row in self.current_grid)
        total_cells = GRID_ROWS * GRID_COLS

        pause_text = "⏸ PAUSED" if self.paused else "▶ PLAYING"
        pause_color = (0, 140, 255) if self.paused else (0, 255, 0)

        cv2.putText(vis, f"{pause_text}   Frame: {self.current_frame_num}/{self.total_frames}   "
                        f"Time: {minutes:02d}:{seconds:05.2f}",
                    (20, self.frame_h - 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, pause_color, 2, cv2.LINE_AA)

        cv2.putText(vis, f"Marked: {occupied_count}/{total_cells} cells   "
                        f"Saved annotations: {len(self.annotations)}",
                    (20, self.frame_h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 2, cv2.LINE_AA)

        cv2.putText(vis, "SPACE=Pause  Click=Toggle  S=Save  Z=Undo  Q=Quit",
                    (20, self.frame_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

        cv2.imshow(WIN_NAME, vis)

    def _save_annotation(self):
        timestamp = self.current_frame_num / self.fps
        # Copy current grid
        grid_copy = [row[:] for row in self.current_grid]
        record = GroundTruthRecord(
            frame_number=self.current_frame_num,
            timestamp_sec=round(timestamp, 2),
            grid=grid_copy
        )
        self.annotations.append(record)
        occ = sum(sum(row) for row in grid_copy)
        print(f"  ✓ Saved annotation #{len(self.annotations)}  "
              f"frame={self.current_frame_num}  time={timestamp:.2f}s  "
              f"occupied={occ}/{GRID_ROWS * GRID_COLS}")

    def _undo_annotation(self):
        if self.annotations:
            removed = self.annotations.pop()
            print(f"  ↩ Undid annotation at frame {removed.frame_number}")
            # Reload that frame's grid state to the previous saved one
            if self.annotations:
                self.current_grid = [row[:] for row in self.annotations[-1].grid]
            else:
                self.current_grid = [[0] * GRID_COLS for _ in range(GRID_ROWS)]
        else:
            print("  Nothing to undo")

    def _seek_to_frame(self, frame_num: int):
        frame_num = max(0, min(frame_num, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        if ret:
            self.frame = frame
            self.current_frame_num = frame_num
        # After seeking, cap position might be off by 1
        actual = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        self.current_frame_num = actual

    def _save_to_json(self):
        data = [asdict(a) for a in self.annotations]
        with open(OUTPUT_JSON, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n{'=' * 60}")
        print(f"  Saved {len(self.annotations)} annotations → {OUTPUT_JSON}")
        print(f"{'=' * 60}\n")

    def run(self):
        try:
            while True:
                if not self.paused:
                    ret, frame = self.cap.read()
                    if ret:
                        self.frame = frame
                        self.current_frame_num = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                    else:
                        # End of video — loop
                        self._seek_to_frame(0)
                        self.paused = True

                self._draw()

                key = cv2.waitKey(1 if not self.paused else 50) & 0xFF

                if key == ord("q") or key == ord("Q") or key == 27:
                    break

                elif key == ord(" "):
                    self.paused = not self.paused

                elif key == ord("s") or key == ord("S"):
                    self._save_annotation()

                elif key == ord("z") or key == ord("Z"):
                    self._undo_annotation()

                elif key == 83:  # RIGHT arrow
                    if self.paused:
                        self._seek_to_frame(self.current_frame_num + 1)

                elif key == 81:  # LEFT arrow
                    if self.paused:
                        self._seek_to_frame(self.current_frame_num - 1)

                # Mouse callback handled separately below

        finally:
            self._save_to_json()
            self.cap.release()
            cv2.destroyAllWindows()


# ─── Mouse callback (needs to be a function, not method, for cv2.setMouseCallback) ──
_tool_instance: Optional[LabelingTool] = None

def _mouse_callback(event, x, y, flags, param):
    global _tool_instance
    if _tool_instance is None:
        return
    if event == cv2.EVENT_LBUTTONDOWN and _tool_instance.paused:
        cell = _tool_instance._get_cell_from_click(x, y)
        if cell is not None:
            row, col = cell
            # Toggle
            _tool_instance.current_grid[row][col] = 1 - _tool_instance.current_grid[row][col]


def main():
    global _tool_instance
    _tool_instance = LabelingTool()
    cv2.setMouseCallback(WIN_NAME, _mouse_callback)
    _tool_instance.run()


if __name__ == "__main__":
    main()