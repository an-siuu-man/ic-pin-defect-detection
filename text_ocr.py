
import os
import json
import cv2
import numpy as np

# -------------------- image helpers -------------------- #

def _enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE for contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(gray)

def _denoise(gray: np.ndarray) -> np.ndarray:
    """Remove noise while preserving edges."""
    return cv2.bilateralFilter(gray, 9, 75, 75)

def _sharpen(gray: np.ndarray) -> np.ndarray:
    """Unsharp mask for sharper text edges."""
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    return cv2.addWeighted(gray, 1.8, blur, -0.8, 0)

def _binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive thresholding for clear text separation."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 21, 10
    )

def _invert_if_needed(gray: np.ndarray) -> np.ndarray:
    """Ensure text is dark on light background (better for OCR)."""
    # Check if image is mostly dark (white text on black)
    mean_val = np.mean(gray)
    if mean_val < 127:
        return cv2.bitwise_not(gray)
    return gray

def _rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    """Rotate image by 0, 90, 180, or 270 degrees."""
    if angle == 0:
        return img
    elif angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img

def _pre(gray: np.ndarray) -> np.ndarray:
    """Full preprocessing pipeline for OCR."""
    # Step 1: Enhance contrast
    enhanced = _enhance_contrast(gray)
    # Step 2: Denoise
    denoised = _denoise(enhanced)
    # Step 3: Sharpen
    sharp = _sharpen(denoised)
    return sharp

def _pre_binary(gray: np.ndarray) -> np.ndarray:
    """Alternative preprocessing with binarization."""
    enhanced = _enhance_contrast(gray)
    denoised = cv2.medianBlur(enhanced, 3)
    binary = _binarize(denoised)
    return _invert_if_needed(binary)

def _crop_body(img_bgr: np.ndarray):
    """Find the IC body and crop to it to reduce background noise."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Use Otsu's thresholding for better body detection
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return gray, (0, 0, w, h)

    # Find the largest contour (IC body)
    c = max(cnts, key=cv2.contourArea)
    x, y, ww, hh = cv2.boundingRect(c)

    # Crop with smaller padding to focus on text area
    pad = int(0.08 * max(ww, hh))
    x0, y0 = max(0, x + pad), max(0, y + pad)
    x1, y1 = min(w, x + ww - pad), min(h, y + hh - pad)

    cropped = gray[y0:y1, x0:x1]
    if cropped.size == 0:
        return gray, (0, 0, w, h)
    return cropped, (x0, y0, x1, y1)

def _resize_for_ocr(img: np.ndarray, target_height: int = 800) -> np.ndarray:
    """Resize image to optimal size for OCR."""
    h, w = img.shape[:2]
    if h < target_height:
        scale = target_height / h
        new_w = int(w * scale)
        return cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_CUBIC)
    return img

# -------------------- OCR pipeline -------------------- #

_easyocr_reader = None

def _get_reader():
    """Get or create EasyOCR reader (singleton for efficiency)."""
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        _easyocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _easyocr_reader

def _run_easyocr(img: np.ndarray, detail: bool = True) -> list:
    """Run EasyOCR on image and return results."""
    reader = _get_reader()
    if detail:
        # Returns list of (bbox, text, confidence)
        return reader.readtext(img, detail=1, paragraph=False)
    else:
        # Returns list of strings
        return reader.readtext(img, detail=0, paragraph=True)

def _filter_ocr_results(results: list, min_confidence: float = 0.2) -> list:
    """Filter OCR results by confidence and clean up text."""
    filtered = []
    for item in results:
        if len(item) >= 3:
            bbox, text, conf = item[0], item[1], item[2]
            if conf >= min_confidence and len(text.strip()) > 0:
                cleaned = text.strip()
                if len(cleaned) == 1 and not cleaned.isalnum():
                    continue
                filtered.append((bbox, cleaned, conf))
    return filtered

def _sort_text_lines(results: list) -> list:
    """Sort OCR results by Y position (top to bottom) then X (left to right)."""
    if not results:
        return []
    
    line_height = 30 
    lines = []
    current_line = []
    sorted_by_y = sorted(results, key=lambda x: min(p[1] for p in x[0]))
    
    last_y = None
    for item in sorted_by_y:
        bbox = item[0]
        y = min(p[1] for p in bbox)
        
        if last_y is None or abs(y - last_y) < line_height:
            current_line.append(item)
        else:
            if current_line:
                # Sort current line by X position
                current_line.sort(key=lambda x: min(p[0] for p in x[0]))
                lines.append(current_line)
            current_line = [item]
        last_y = y
    
    if current_line:
        current_line.sort(key=lambda x: min(p[0] for p in x[0]))
        lines.append(current_line)
    
    return lines

def run_ocr(image_path: str, out_json: str, dbg_dir: str):
    """Main OCR function to process image and save results."""
    os.makedirs(dbg_dir, exist_ok=True)

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        res = {
            "image": os.path.basename(image_path),
            "ocr_ok": False,
            "engine": None,
            "text": f"[Could not read image: {image_path}]",
            "details": []
        }
        with open(out_json, "w") as f:
            f.write(json.dumps(res, indent=2))
        return res

    # Crop to IC body
    crop, bbox = _crop_body(img)
    cv2.imwrite(os.path.join(dbg_dir, "01_crop.png"), crop)
    
    resized = _resize_for_ocr(crop)
    cv2.imwrite(os.path.join(dbg_dir, "02_resized.png"), resized)

    best_results = []
    best_method = None
    best_rotation = 0
    best_confidence = 0
    all_attempts = []
    
    for rotation in [0, 180, 90, 270]:
        rotated = _rotate_image(resized, rotation)
        
        cv2.imwrite(os.path.join(dbg_dir, f"03_rotated_{rotation}.png"), rotated)
        
        preprocessed_images = []
        
        prep1 = _pre(rotated)
        preprocessed_images.append((f"standard_r{rotation}", prep1))
        
        prep2 = _pre_binary(rotated)
        preprocessed_images.append((f"binary_r{rotation}", prep2))
        
        # Method 3: Inverted (for light text on dark background)
        prep3 = cv2.bitwise_not(prep1)
        preprocessed_images.append((f"inverted_r{rotation}", prep3))
        
        # Method 4: Just enhanced contrast
        prep4 = _enhance_contrast(rotated)
        preprocessed_images.append((f"clahe_r{rotation}", prep4))

        # Run OCR on all preprocessed versions
        for method_name, prep_img in preprocessed_images:
            try:
                results = _run_easyocr(prep_img, detail=True)
                filtered = _filter_ocr_results(results, min_confidence=0.2)
                
                if filtered:
                    avg_conf = sum(r[2] for r in filtered) / len(filtered)
                    total_chars = sum(len(r[1]) for r in filtered)
                    # Score: higher confidence and more characters = better
                    # Also penalize results with too many special chars
                    text_combined = "".join(r[1] for r in filtered)
                    alpha_ratio = sum(c.isalnum() for c in text_combined) / max(len(text_combined), 1)
                    score = avg_conf * total_chars * alpha_ratio
                    
                    all_attempts.append({
                        "method": method_name,
                        "rotation": rotation,
                        "score": score,
                        "avg_conf": avg_conf,
                        "text": " ".join(r[1] for r in filtered)
                    })
                    
                    if score > best_confidence:
                        best_confidence = score
                        best_results = filtered
                        best_method = method_name
                        best_rotation = rotation
            except Exception as e:
                print(f"OCR failed for {method_name}: {e}")
                continue
    
    # Save the best rotation preprocessed image for debugging
    if best_rotation != 0:
        best_rotated = _rotate_image(resized, best_rotation)
        cv2.imwrite(os.path.join(dbg_dir, "04_best_rotation.png"), best_rotated)
    
    # Save all attempts to debug file
    with open(os.path.join(dbg_dir, "attempts.json"), "w") as f:
        json.dump(sorted(all_attempts, key=lambda x: -x["score"])[:10], f, indent=2)

    # Extract and format text
    text_lines = []
    details = []
    
    if best_results:
        sorted_lines = _sort_text_lines(best_results)
        for line_items in sorted_lines:
            line_text = " ".join(item[1] for item in line_items)
            text_lines.append(line_text)
            for item in line_items:
                details.append({
                    "text": item[1],
                    "confidence": round(item[2], 3),
                    "bbox": [[int(p[0]), int(p[1])] for p in item[0]]
                })
    
    text = "\n".join(text_lines).strip()
    ok = bool(text)

    # Create annotated debug image
    if best_results:
        debug_img = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        for item in best_results:
            bbox_pts = np.array(item[0], dtype=np.int32)
            cv2.polylines(debug_img, [bbox_pts], True, (0, 255, 0), 2)
            # Add text label
            x, y = int(bbox_pts[0][0]), int(bbox_pts[0][1]) - 5
            cv2.putText(debug_img, item[1], (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(dbg_dir, "07_annotated.png"), debug_img)

    res = {
        "image": os.path.basename(image_path),
        "ocr_ok": ok,
        "engine": "easyocr",
        "method": best_method,
        "rotation": best_rotation,
        "text": text if ok else "[No text detected]",
        "details": details
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        f.write(json.dumps(res, indent=2, ensure_ascii=False))
    
    return res

# -------------------- CLI -------------------- #
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="OCR for IC top markings (EasyOCR -> Tesseract fallback)")
    ap.add_argument("image", help="Path to image")
    ap.add_argument("-o", "--out", default="ocr.json", help="Output JSON file")
    ap.add_argument("-d", "--debug_dir", default="ocr_dbg", help="Folder to save debug images")
    args = ap.parse_args()

    result = run_ocr(args.image, args.out, args.debug_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))