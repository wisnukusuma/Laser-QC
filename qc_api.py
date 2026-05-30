from harvesters.core import Harvester
import cv2
import os
import time
import re
import numpy as np
import mtm
import natsort


# ============================================================
# DEFAULT CAMERA SETTINGS
# ============================================================

DEFAULT_SDK_PATH = r"D:\WISNU\personal project\LaserProject\iCentral\Runtime\x64"
DEFAULT_CTI_PATH = r"D:\WISNU\personal project\LaserProject\iCentral\Runtime\x64\MVProducerU3V.cti"

DEFAULT_EXPOSURE_TIME = 3000.0
DEFAULT_GAIN_RAW = 1.0
DEFAULT_PIXEL_FORMAT = "Mono8"


# ============================================================
# DEFAULT MASKING SETTINGS
# Must match masking_api.py
# ============================================================

DEFAULT_MASKING_CONFIG = {
    "fixed_threshold": 42,
    "clahe_clip": 2.0,
    "clahe_grid": (8, 8),
    "tophat_kernel_size": (9, 9),
    "blur_kernel": (3, 3),
    "min_component_area": 3,
    "use_close": False,
    "close_kernel_size": (2, 2),

    "use_dilate": False,
    "dilate_kernel_size": (2, 2),
    "dilate_iterations": 1,
}


# ============================================================
# DEFAULT QC SETTINGS
# ============================================================

DEFAULT_QC_CONFIG = {
    "mtm_method": cv2.TM_CCOEFF_NORMED,
    "mtm_n_object": float("inf"),
    "mtm_score_threshold": 0.6,
    "mtm_max_overlap": 0.25,
    "search_box": None,

    "tolerance_kernel_size": (3, 3),
    "tolerance_iterations": 1,

    "max_extra_pixels": 20,
    "max_missing_pixels": 20,

    # Removes tiny isolated defect pixels before decision.
    "min_defect_area": 8,

    # Optional mask alignment against master.
    "enable_fine_alignment": False,
    "max_align_shift_x": 3,
    "max_align_shift_y": 3,

    "save_debug_images": True,
    "show_window": True,
    "display_width": 1280,
}


# ============================================================
# BASIC HELPERS
# ============================================================

def ensure_dir(folder):
    os.makedirs(folder, exist_ok=True)


def clear_folder(folder, extensions=(".bmp", ".png", ".jpg", ".jpeg")):
    ensure_dir(folder)

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        if not os.path.isfile(path):
            continue

        if filename.lower().endswith(extensions):
            os.remove(path)


def to_gray(image):
    if image is None:
        raise ValueError("Image is None")

    if len(image.shape) == 2:
        return image.copy()

    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_bgr(image):
    if image is None:
        raise ValueError("Image is None")

    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return image.copy()


def resize_with_aspect_ratio(image, width=None, height=None, inter=cv2.INTER_AREA):
    h, w = image.shape[:2]

    if width is None and height is None:
        return image

    if width is None:
        ratio = height / float(h)
        dim = (int(w * ratio), height)
    else:
        ratio = width / float(w)
        dim = (width, int(h * ratio))

    return cv2.resize(image, dim, interpolation=inter)


# ============================================================
# PRODUCT PATH HELPERS
# ============================================================

def normalize_product_paths(product_paths):
    required = [
        "base",
        "roi",
        "master_masks",
        "master_capture",
        "qc_result",
    ]

    for key in required:
        if key not in product_paths:
            raise KeyError(f"product_paths missing key: {key}")

    return product_paths


def prepare_qc_folder(product_paths, clear_qc_result=True):
    product_paths = normalize_product_paths(product_paths)

    ensure_dir(product_paths["base"])
    ensure_dir(product_paths["roi"])
    ensure_dir(product_paths["master_masks"])
    ensure_dir(product_paths["master_capture"])
    ensure_dir(product_paths["qc_result"])

    if clear_qc_result:
        clear_folder(product_paths["qc_result"])


# ============================================================
# MASKING FUNCTIONS
# ============================================================

def remove_small_components(binary, min_area=3):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    output = np.zeros_like(binary)

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area >= min_area:
            output[labels == label_id] = 255

    return output


def create_laser_mask(crop, config=None):
    if config is None:
        config = DEFAULT_MASKING_CONFIG

    gray = to_gray(crop)

    clahe = cv2.createCLAHE(
        clipLimit=config["clahe_clip"],
        tileGridSize=config["clahe_grid"]
    )

    img_clahe = clahe.apply(gray)

    tophat_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        config["tophat_kernel_size"]
    )

    img_tophat = cv2.morphologyEx(
        img_clahe,
        cv2.MORPH_TOPHAT,
        tophat_kernel
    )

    img_blur = cv2.GaussianBlur(
        img_tophat,
        config["blur_kernel"],
        0
    )

    _, img_thresh = cv2.threshold(
        img_blur,
        config["fixed_threshold"],
        255,
        cv2.THRESH_BINARY
    )

    if config["use_close"]:
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            config["close_kernel_size"]
        )

        img_thresh = cv2.morphologyEx(
            img_thresh,
            cv2.MORPH_CLOSE,
            close_kernel,
            iterations=1
        )

    if config.get("use_dilate", False):
        dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            config.get("dilate_kernel_size", (2, 2))
        )

        img_thresh = cv2.dilate(
            img_thresh,
            dilate_kernel,
            iterations=config.get("dilate_iterations", 1)
        )

    mask = remove_small_components(
        img_thresh,
        min_area=config["min_component_area"]
    )

    return mask


# ============================================================
# CAMERA FUNCTIONS
# ============================================================

def configure_camera(
    ia,
    exposure_time=DEFAULT_EXPOSURE_TIME,
    gain_raw=DEFAULT_GAIN_RAW,
    pixel_format=DEFAULT_PIXEL_FORMAT
):
    node_map = ia.remote_device.node_map

    node_map.ExposureAuto.value = "Off"
    node_map.GainAuto.value = "Off"

    node_map.ExposureTime.value = exposure_time
    node_map.GainRaw.value = gain_raw

    node_map.PixelFormat.value = pixel_format


def capture_frame_from_camera(
    sdk_path=DEFAULT_SDK_PATH,
    cti_path=DEFAULT_CTI_PATH,
    exposure_time=DEFAULT_EXPOSURE_TIME,
    gain_raw=DEFAULT_GAIN_RAW,
    pixel_format=DEFAULT_PIXEL_FORMAT,
    preview=True,
    save_path=None,
):
    os.add_dll_directory(sdk_path)
    os.environ["PATH"] = sdk_path + ";" + os.environ["PATH"]

    h = Harvester()
    ia = None

    try:
        h.add_file(cti_path)
        h.update()

        print("Detected Cameras:")
        print(h.device_info_list)

        if len(h.device_info_list) == 0:
            raise RuntimeError("No camera detected.")

        ia = h.create(0)

        configure_camera(
            ia,
            exposure_time=exposure_time,
            gain_raw=gain_raw,
            pixel_format=pixel_format
        )

        ia.start()

        captured_frame = None

        if preview:
            print("Camera preview")
            print("SPACE or S = capture QC image")
            print("Q or ESC   = cancel")

            cv2.namedWindow("LaserQC Camera Preview", cv2.WINDOW_NORMAL)

            while True:
                with ia.fetch(timeout=1) as buffer:
                    component = buffer.payload.components[0]

                    image = component.data.reshape(
                        component.height,
                        component.width
                    )

                    frame_gray = image.astype(np.uint8).copy()

                    display = resize_with_aspect_ratio(
                        frame_gray,
                        width=1280
                    )

                    cv2.imshow("LaserQC Camera Preview", display)

                    key = cv2.waitKey(10) & 0xFF

                    if key in [ord("q"), ord("Q"), 27]:
                        raise RuntimeError("Camera capture cancelled.")

                    if key in [ord("s"), ord("S"), 32]:
                        captured_frame = frame_gray.copy()
                        break

            cv2.destroyWindow("LaserQC Camera Preview")

        else:
            with ia.fetch(timeout=3) as buffer:
                component = buffer.payload.components[0]

                image = component.data.reshape(
                    component.height,
                    component.width
                )

                captured_frame = image.astype(np.uint8).copy()

        if captured_frame is None:
            raise RuntimeError("Failed to capture frame.")

        if save_path:
            ensure_dir(os.path.dirname(save_path))

            ok = cv2.imwrite(
                save_path,
                captured_frame
            )

            if not ok:
                raise RuntimeError(f"Failed to save captured frame: {save_path}")

            print("Captured frame saved:", os.path.abspath(save_path))

        return captured_frame

    finally:
        try:
            if ia is not None:
                ia.stop()
        except Exception:
            pass

        try:
            if ia is not None:
                ia.destroy()
        except Exception:
            pass

        try:
            h.reset()
        except Exception:
            pass

        cv2.destroyAllWindows()


# ============================================================
# LOAD TEMPLATES AND MASTER MASKS
# ============================================================

def load_roi_templates(roi_folder):
    templates = []

    filenames = natsort.natsorted(os.listdir(roi_folder))

    for filename in filenames:
        if not filename.lower().endswith((".bmp", ".png", ".jpg", ".jpeg")):
            continue

        path = os.path.join(roi_folder, filename)

        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if image is None:
            print("WARNING: cannot read ROI template:", path)
            continue

        name = os.path.splitext(filename)[0]

        templates.append(
            (name, to_gray(image))
        )

    return templates


def extract_object_name_from_mask_filename(filename):
    """
    Expected:
        masking_00_object1.bmp
        masking_01_object2.bmp

    Returns:
        object1
        object2
    """

    name = os.path.splitext(filename)[0]

    match = re.search(r"(object\d+)", name)

    if match:
        return match.group(1)

    return name


def load_master_masks_by_name(master_mask_folder):
    masks = {}

    filenames = natsort.natsorted(os.listdir(master_mask_folder))

    for filename in filenames:
        if not filename.lower().endswith((".bmp", ".png")):
            continue

        path = os.path.join(master_mask_folder, filename)

        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print("WARNING: cannot read master mask:", path)
            continue

        _, mask = cv2.threshold(
            mask,
            127,
            255,
            cv2.THRESH_BINARY
        )

        object_name = extract_object_name_from_mask_filename(filename)

        masks[object_name] = {
            "filename": filename,
            "path": path,
            "mask": mask,
        }

    return masks


# ============================================================
# DEFECT FILTERING AND COMPARISON
# ============================================================

def filter_defect_components(defect_mask, min_area=8):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        defect_mask,
        connectivity=8
    )

    filtered = np.zeros_like(defect_mask)

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area >= min_area:
            filtered[labels == label_id] = 255

    return filtered


def shift_mask(mask, dx, dy):
    h, w = mask.shape[:2]

    matrix = np.float32([
        [1, 0, dx],
        [0, 1, dy],
    ])

    shifted = cv2.warpAffine(
        mask,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return shifted


def compare_masks_raw(
    master_mask,
    sample_mask,
    tolerance_kernel_size=(3, 3),
    tolerance_iterations=1,
    min_defect_area=8,
    max_extra_pixels=10,
    max_missing_pixels=10
):
    tolerance_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        tolerance_kernel_size
    )

    if tolerance_iterations > 0:
        master_tolerance = cv2.dilate(
            master_mask,
            tolerance_kernel,
            iterations=tolerance_iterations
        )

        sample_tolerance = cv2.dilate(
            sample_mask,
            tolerance_kernel,
            iterations=tolerance_iterations
        )
    else:
        master_tolerance = master_mask.copy()
        sample_tolerance = sample_mask.copy()

    extra_raw = cv2.bitwise_and(
        sample_mask,
        cv2.bitwise_not(master_tolerance)
    )

    missing_raw = cv2.bitwise_and(
        master_mask,
        cv2.bitwise_not(sample_tolerance)
    )

    extra = filter_defect_components(
        extra_raw,
        min_area=min_defect_area
    )

    missing = filter_defect_components(
        missing_raw,
        min_area=min_defect_area
    )

    extra_count_raw = int(cv2.countNonZero(extra_raw))
    missing_count_raw = int(cv2.countNonZero(missing_raw))

    extra_count = int(cv2.countNonZero(extra))
    missing_count = int(cv2.countNonZero(missing))

    extra_good = extra_count <= max_extra_pixels
    missing_good = missing_count <= max_missing_pixels

    result = "PASS" if extra_good and missing_good else "FAIL"

    return {
        "result": result,
        "extra": extra,
        "missing": missing,
        "extra_raw": extra_raw,
        "missing_raw": missing_raw,
        "extra_count": extra_count,
        "missing_count": missing_count,
        "extra_count_raw": extra_count_raw,
        "missing_count_raw": missing_count_raw,
        "extra_good": extra_good,
        "missing_good": missing_good,
        "total_error": extra_count + missing_count,
    }


def fine_align_sample_mask(
    master_mask,
    sample_mask,
    max_shift_x=3,
    max_shift_y=3
):
    """
    Finds best small XY shift of sample mask.
    Used to reduce false FAIL from small crop shift.
    """

    best = None

    for dy in range(-max_shift_y, max_shift_y + 1):
        for dx in range(-max_shift_x, max_shift_x + 1):
            shifted = shift_mask(sample_mask, dx, dy)

            diff = cv2.bitwise_xor(master_mask, shifted)
            score = int(cv2.countNonZero(diff))

            if best is None or score < best["score"]:
                best = {
                    "dx": dx,
                    "dy": dy,
                    "score": score,
                    "sample_mask": shifted,
                }

    return best


def compare_masks(master_mask, sample_mask, qc_config):
    aligned_dx = 0
    aligned_dy = 0
    used_sample_mask = sample_mask

    if qc_config["enable_fine_alignment"]:
        align = fine_align_sample_mask(
            master_mask,
            sample_mask,
            max_shift_x=qc_config["max_align_shift_x"],
            max_shift_y=qc_config["max_align_shift_y"]
        )

        used_sample_mask = align["sample_mask"]
        aligned_dx = align["dx"]
        aligned_dy = align["dy"]

    result = compare_masks_raw(
        master_mask=master_mask,
        sample_mask=used_sample_mask,
        tolerance_kernel_size=qc_config["tolerance_kernel_size"],
        tolerance_iterations=qc_config["tolerance_iterations"],
        min_defect_area=qc_config["min_defect_area"],
        max_extra_pixels=qc_config["max_extra_pixels"],
        max_missing_pixels=qc_config["max_missing_pixels"]
    )

    result["aligned_sample_mask"] = used_sample_mask
    result["align_dx"] = aligned_dx
    result["align_dy"] = aligned_dy

    return result


# ============================================================
# OVERLAY
# ============================================================

def make_roi_result_overlay(crop_gray, sample_mask, extra, missing):
    roi_overlay = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)

    roi_overlay = cv2.convertScaleAbs(
        roi_overlay,
        alpha=0.75,
        beta=0
    )

    # Green = detected sample mask
    roi_overlay[sample_mask > 0] = (0, 180, 0)

    # Blue = extra pixels
    roi_overlay[extra > 0] = (255, 0, 0)

    # Red = missing pixels
    roi_overlay[missing > 0] = (0, 0, 255)

    return roi_overlay


# ============================================================
# MAIN QC API
# ============================================================

def run_qc_for_product(
    product_paths,
    use_camera=True,
    static_sample_image_path=None,
    masking_config=None,
    qc_config=None,
    camera_config=None,
    clear_qc_result=True
):
    """
    Main API called by Modbus/controller.

    product_paths example:
        {
            "base": "products/PRODUCT_A",
            "roi": "products/PRODUCT_A/ROI",
            "master_masks": "products/PRODUCT_A/master_masks",
            "master_capture": "products/PRODUCT_A/master_capture",
            "qc_result": "products/PRODUCT_A/qc_result",
        }

    Returns:
        dict result
    """

    if masking_config is None:
        masking_config = DEFAULT_MASKING_CONFIG.copy()

    if qc_config is None:
        qc_config = DEFAULT_QC_CONFIG.copy()

    if camera_config is None:
        camera_config = {}

    product_paths = product_paths.copy()

    for key in ["base", "roi", "master_masks", "master_capture", "qc_result"]:
        if key not in product_paths:
            raise KeyError(f"product_paths missing key: {key}")

    prepare_qc_folder(
        product_paths,
        clear_qc_result=clear_qc_result
    )

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    live_capture_path = os.path.join(
        product_paths["qc_result"],
        f"live_capture_{timestamp}.bmp"
    )

    output_overlay_path = os.path.join(
        product_paths["qc_result"],
        "qc_overlay.bmp"
    )

    if use_camera:
        frame_gray = capture_frame_from_camera(
            sdk_path=camera_config.get("sdk_path", DEFAULT_SDK_PATH),
            cti_path=camera_config.get("cti_path", DEFAULT_CTI_PATH),
            exposure_time=camera_config.get("exposure_time", DEFAULT_EXPOSURE_TIME),
            gain_raw=camera_config.get("gain_raw", DEFAULT_GAIN_RAW),
            pixel_format=camera_config.get("pixel_format", DEFAULT_PIXEL_FORMAT),
            preview=camera_config.get("preview", True),
            save_path=live_capture_path,
        )

        img_color = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

    else:
        if not static_sample_image_path:
            raise ValueError("static_sample_image_path is required when use_camera=False")

        img_color = cv2.imread(
            static_sample_image_path,
            cv2.IMREAD_COLOR
        )

        if img_color is None:
            raise FileNotFoundError(static_sample_image_path)

        frame_gray = to_gray(img_color)

    img_gray = to_gray(img_color)

    roi_templates = load_roi_templates(product_paths["roi"])
    master_masks = load_master_masks_by_name(product_paths["master_masks"])

    if len(roi_templates) == 0:
        raise RuntimeError(f"No ROI templates found in: {product_paths['roi']}")

    if len(master_masks) == 0:
        raise RuntimeError(f"No master masks found in: {product_paths['master_masks']}")

    print("Templates loaded:", len(roi_templates))
    print("Master masks loaded:", len(master_masks))

    hits = mtm.matchTemplates(
        roi_templates,
        img_gray,
        method=qc_config["mtm_method"],
        N_object=qc_config["mtm_n_object"],
        score_threshold=qc_config["mtm_score_threshold"],
        maxOverlap=qc_config["mtm_max_overlap"],
        searchBox=qc_config["search_box"]
    )

    if len(hits) == 0:
        raise RuntimeError("No MTM hits found.")

    hits.sort(
        key=lambda x: (x[0], x[1][1], x[1][0])
    )

    overlay = img_color.copy()

    total_extra = 0
    total_missing = 0
    total_extra_raw = 0
    total_missing_raw = 0
    fail_count = 0

    result_rows = []

    print("Hits found:", len(hits))
    print(hits)

    for index, hit in enumerate(hits):
        template_name = hit[0]
        bbox = hit[1]
        score = float(hit[2])

        x, y, w, h = bbox

        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h

        crop = img_gray[y1:y2, x1:x2]

        if template_name not in master_masks:
            print("WARNING: no master mask for:", template_name)
            fail_count += 1

            result_rows.append({
                "No": index,
                "Template": template_name,
                "Score": score,
                "BBox": bbox,
                "MasterMask": None,
                "Extra": 0,
                "Missing": 0,
                "ExtraRaw": 0,
                "MissingRaw": 0,
                "Result": "FAIL_NO_MASTER_MASK",
                "AlignDX": 0,
                "AlignDY": 0,
            })

            continue

        master_mask_info = master_masks[template_name]
        master_mask = master_mask_info["mask"]

        sample_mask = create_laser_mask(
            crop,
            config=masking_config
        )

        if master_mask.shape[:2] != sample_mask.shape[:2]:
            master_mask = cv2.resize(
                master_mask,
                (sample_mask.shape[1], sample_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

            _, master_mask = cv2.threshold(
                master_mask,
                127,
                255,
                cv2.THRESH_BINARY
            )

        comparison = compare_masks(
            master_mask,
            sample_mask,
            qc_config=qc_config
        )

        if qc_config["save_debug_images"]:
            cv2.imwrite(
                os.path.join(product_paths["qc_result"], f"sample_mask_{index}_{template_name}.bmp"),
                sample_mask
            )

            cv2.imwrite(
                os.path.join(product_paths["qc_result"], f"extra_{index}_{template_name}.bmp"),
                comparison["extra"]
            )

            cv2.imwrite(
                os.path.join(product_paths["qc_result"], f"missing_{index}_{template_name}.bmp"),
                comparison["missing"]
            )

            cv2.imwrite(
                os.path.join(product_paths["qc_result"], f"extra_raw_{index}_{template_name}.bmp"),
                comparison["extra_raw"]
            )

            cv2.imwrite(
                os.path.join(product_paths["qc_result"], f"missing_raw_{index}_{template_name}.bmp"),
                comparison["missing_raw"]
            )

        roi_overlay = make_roi_result_overlay(
            crop_gray=crop,
            sample_mask=comparison["aligned_sample_mask"],
            extra=comparison["extra"],
            missing=comparison["missing"]
        )

        overlay[y1:y2, x1:x2] = roi_overlay

        if comparison["result"] == "PASS":
            box_color = (5, 220, 82)
        else:
            box_color = (0, 0, 255)
            fail_count += 1

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            box_color,
            2
        )

        label = (
            f"{template_name} {comparison['result']} "
            f"E:{comparison['extra_count']} "
            f"M:{comparison['missing_count']}"
        )

        cv2.putText(
            overlay,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            box_color,
            2,
            cv2.LINE_AA
        )

        total_extra += comparison["extra_count"]
        total_missing += comparison["missing_count"]
        total_extra_raw += comparison["extra_count_raw"]
        total_missing_raw += comparison["missing_count_raw"]

        result_rows.append({
            "No": index,
            "Template": template_name,
            "Score": score,
            "BBox": bbox,
            "MasterMask": master_mask_info["filename"],
            "Extra": comparison["extra_count"],
            "Missing": comparison["missing_count"],
            "ExtraRaw": comparison["extra_count_raw"],
            "MissingRaw": comparison["missing_count_raw"],
            "Result": comparison["result"],
            "AlignDX": comparison["align_dx"],
            "AlignDY": comparison["align_dy"],
        })

    final_decision = "PASS" if fail_count == 0 else "FAIL"

    final_color = (5, 220, 82) if final_decision == "PASS" else (0, 0, 255)

    cv2.putText(
        overlay,
        f"FINAL: {final_decision}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        final_color,
        3,
        cv2.LINE_AA
    )

    cv2.imwrite(output_overlay_path, overlay)

    print("================================")
    print("FINAL DECISION:", final_decision)
    print("Total extra:", total_extra)
    print("Total missing:", total_missing)
    print("Total extra raw:", total_extra_raw)
    print("Total missing raw:", total_missing_raw)
    print("Fail ROI:", fail_count)
    print("Overlay saved:", output_overlay_path)
    print("--------------------------------")

    for row in result_rows:
        print("No:", row["No"])
        print("Template:", row["Template"])
        print("Score:", row["Score"])
        print("BBox:", row["BBox"])
        print("Master mask:", row["MasterMask"])
        print("Extra:", row["Extra"], "Raw:", row["ExtraRaw"])
        print("Missing:", row["Missing"], "Raw:", row["MissingRaw"])
        print("Align dx/dy:", row["AlignDX"], row["AlignDY"])
        print("Result:", row["Result"])
        print("--------------------------------")

    if qc_config["show_window"]:
        display = resize_with_aspect_ratio(
            overlay,
            width=qc_config["display_width"]
        )

        cv2.namedWindow("LaserQC Output", cv2.WINDOW_NORMAL)
        cv2.imshow("LaserQC Output", display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return {
        "ok": True,
        "final_decision": final_decision,
        "pass": final_decision == "PASS",
        "fail": final_decision == "FAIL",
        "total_extra": int(total_extra),
        "total_missing": int(total_missing),
        "total_extra_raw": int(total_extra_raw),
        "total_missing_raw": int(total_missing_raw),
        "fail_count": int(fail_count),
        "overlay_path": output_overlay_path,
        "capture_path": live_capture_path if use_camera else static_sample_image_path,
        "rows": result_rows,
    }


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":
    test_product_paths = {
        "base": "products/TEST_PRODUCT",
        "roi": "products/TEST_PRODUCT/ROI",
        "master_masks": "products/TEST_PRODUCT/master_masks",
        "master_capture": "products/TEST_PRODUCT/master_capture",
        "qc_result": "products/TEST_PRODUCT/qc_result",
    }

    result = run_qc_for_product(
        test_product_paths,
        use_camera=False,
        static_sample_image_path="sample/defect.bmp"
    )

    print(result)