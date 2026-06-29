"""
Proof Video Generator for Specification 2 (≥90% Accuracy)
==========================================================
Reads ground_truth.json, runs the hybrid detector, compares them frame-by-frame,
and outputs a video with ✅/❌ overlays and a running accuracy score.

Output: proof_video_spec2.mp4  (Rank 7 Evidence)
"""

import cv2
import numpy as np
import json
import logging

from pipeline import StagingConfig, VideoSource, ROIManager, GridManager, HybridDetector
from paths import (
    DEFAULT_GROUND_TRUTH,
    DEFAULT_PROOF_VIDEO,
    DEFAULT_REFERENCE,
    DEFAULT_VIDEO,
    OUTPUT_DIR,
)

GROUND_TRUTH_PATH = str(DEFAULT_GROUND_TRUTH)
OUTPUT_VIDEO_PATH = str(DEFAULT_PROOF_VIDEO)

CONFIG = StagingConfig(
    video_source_type="video_file",
    video_source_path=str(DEFAULT_VIDEO),
    grid_rows=4,
    grid_cols=14,
    edge_density_threshold=0.06,
    variance_threshold=140.0,
    ref_diff_threshold=25.0,
    reference_frame_path=str(DEFAULT_REFERENCE),
    color_density_threshold=0.12,
)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("ProofGenerator")

# ─── HELPER FUNCTIONS ────────────────────────────────────────────────────────

def load_ground_truth(path: str) -> list:
    with open(path, "r") as f:
        return json.load(f)

def get_closest_gt(frame_num: int, gt_data: list) -> dict:
    """Find the ground truth record closest to the current frame number."""
    if not gt_data:
        return None
    
    # Optimization: if frame is past the last GT, just use the last GT
    if frame_num >= gt_data[-1]["frame_number"]:
        return gt_data[-1]
    
    closest = gt_data[0]
    min_diff = abs(frame_num - closest["frame_number"])
    
    for record in gt_data:
        diff = abs(frame_num - record["frame_number"])
        if diff < min_diff:
            min_diff = diff
            closest = record
            
    return closest

def draw_checkmark(img, center, size, color):
    """Draw a simple checkmark using lines."""
    pt1 = (center[0] - size//2, center[1])
    pt2 = (center[0] - size//6, center[1] + size//2)
    pt3 = (center[0] + size//2, center[1] - size//2)
    cv2.line(img, pt1, pt2, color, 3, cv2.LINE_AA)
    cv2.line(img, pt2, pt3, color, 3, cv2.LINE_AA)

def draw_x_mark(img, center, size, color):
    """Draw a simple X using lines."""
    pt1 = (center[0] - size//2, center[1] - size//2)
    pt2 = (center[0] + size//2, center[1] + size//2)
    pt3 = (center[0] + size//2, center[1] - size//2)
    pt4 = (center[0] - size//2, center[1] + size//2)
    cv2.line(img, pt1, pt2, color, 3, cv2.LINE_AA)
    cv2.line(img, pt3, pt4, color, 3, cv2.LINE_AA)


# ─── MAIN PROOF GENERATION PIPELINE ─────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading Ground Truth...")
    gt_data = load_ground_truth(GROUND_TRUTH_PATH)
    if not gt_data:
        log.error("No ground truth data found! Exiting.")
        return

    log.info("Initializing Pipeline Components...")
    source = VideoSource(CONFIG)
    ret, first_frame = source.read()
    
    roi_mgr = ROIManager(CONFIG, first_frame.shape[:2])
    roi0 = roi_mgr.extract_roi(first_frame)
    grid_mgr = GridManager(CONFIG, roi0.shape[:2])
    detector = HybridDetector(CONFIG)

    # Set reference frame if available
    if CONFIG.reference_frame_path:
        ref_img = cv2.imread(CONFIG.reference_frame_path)
        if ref_img is not None:
            ref_roi = roi_mgr.extract_roi(ref_img)
            ref_gray = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2GRAY)
            detector.set_reference(cv2.GaussianBlur(ref_gray, (5, 5), 0))
    else:
        roi0_gray = cv2.cvtColor(roi0, cv2.COLOR_BGR2GRAY)
        detector.set_reference(cv2.GaussianBlur(roi0_gray, (5, 5), 0))

    # Setup Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, source.fps, (source.frame_width, source.frame_height))

    total_cells = CONFIG.grid_rows * CONFIG.grid_cols
    total_correct_cells = 0
    total_evaluated_cells = 0

    log.info("Generating Proof Video... (Press Q to preview, or just wait)")

    frame_num = 0
    while True:
        ret, frame = source.read()
        if not ret:
            break
            
        frame_num = int(source.cap.get(cv2.CAP_PROP_POS_FRAMES))
        
        # 1. Run Algorithm
        roi = roi_mgr.extract_roi(frame)
        pred_occupancy, _ = detector.classify_grid(roi, grid_mgr)
        
        # 2. Get Ground Truth for this moment
        current_gt = get_closest_gt(frame_num, gt_data)
        
        vis = frame.copy()
        ch, cw = grid_mgr.cell_height, grid_mgr.cell_width
        frame_correct = 0
        
        # 3. Draw Comparison
        overlay = vis.copy()
        for i in range(grid_mgr.rows):
            for j in range(grid_mgr.cols):
                x1 = roi_mgr.x1 + j * cw
                y1 = roi_mgr.y1 + i * ch
                x2 = x1 + cw
                y2 = y1 + ch
                
                pred_is_occ = bool(pred_occupancy[i, j])
                gt_is_occ = bool(current_gt["grid"][i][j])
                
                is_correct = (pred_is_occ == gt_is_occ)
                if is_correct:
                    frame_correct += 1
                
                # Background tint
                tint = (0, 120, 0) if is_correct else (0, 0, 160)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), tint, -1)
                
                # Border
                border_color = (0, 255, 0) if is_correct else (0, 0, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), border_color, 2)
                
                # Draw OK or X in center of cell
                center = (x1 + cw//2, y1 + ch//2)
                if is_correct:
                    draw_checkmark(vis, center, min(cw, ch)//2, (0, 255, 0))
                else:
                    draw_x_mark(vis, center, min(cw, ch)//2, (0, 0, 255))
                    
        cv2.addWeighted(overlay, 0.3, vis, 0.7, 0, vis)
        
        # Outer ROI
        cv2.rectangle(vis, (roi_mgr.x1, roi_mgr.y1), (roi_mgr.x2, roi_mgr.y2), (0, 220, 255), 3)
        
        # 4. Math for HUD
        frame_accuracy = (frame_correct / total_cells) * 100
        total_correct_cells += frame_correct
        total_evaluated_cells += total_cells
        running_accuracy = (total_correct_cells / total_evaluated_cells) * 100
        
        # 5. Draw Top HUD Bar
        cv2.rectangle(vis, (0, 0), (source.frame_width, 80), (0, 0, 0), -1)
        
        # Giant Accuracy Text
        acc_color = (0, 255, 0) if frame_accuracy >= 90.0 else (0, 0, 255)
        cv2.putText(vis, f"SPEC 2 PROOF: {frame_accuracy:.1f}%", (20, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, acc_color, 4)
        
        # Stats on right
        cv2.putText(vis, f"Running Avg: {running_accuracy:.1f}%", (source.frame_width - 400, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
        cv2.putText(vis, f"Cells: {frame_correct}/{total_cells} Correct", (source.frame_width - 400, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1)

        # Write frame
        out_video.write(vis)
        
        # Show preview (optional, press Q to skip preview and speed up writing)
        preview = cv2.resize(vis, (1600, 900))
        cv2.imshow("Generating Proof...", preview)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    source.release()
    out_video.release()
    cv2.destroyAllWindows()
    
    # Final Summary for Console (Also Rank 6 Evidence)
    final_accuracy = (total_correct_cells / total_evaluated_cells) * 100
    print("\n" + "="*60)
    print("  PROOF GENERATION COMPLETE")
    print("="*60)
    print(f"  Total Frames Evaluated : {frame_num}")
    print(f"  Total Cells Checked    : {total_evaluated_cells}")
    print(f"  Total Correct Detections: {total_correct_cells}")
    print(f"  FINAL ACCURACY         : {final_accuracy:.2f}%")
    print(f"  SPEC 2 STATUS          : {'PASS (>=90%)' if final_accuracy >= 90 else 'FAIL (<90%)'}")
    print(f"  Video Saved To         : {OUTPUT_VIDEO_PATH}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()