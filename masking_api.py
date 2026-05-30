from harvesters.core import Harvester
import cv2
import numpy as np
import os
import glob
import time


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

    # Optional master-mask thickening.
    # Keep False unless you intentionally want thicker saved master masks.
    "use_dilate": False,
    "dilate_kernel_size": (2, 2),
    "dilate_iterations": 1,
}


# ============================================================
# DISPLAY SETTINGS
# ============================================================

WINDOW_NAME = "LaserQC Master Teaching"
DISPLAY_MARGIN = 120


# ============================================================
# BASIC HELPERS
# ============================================================

def ensure_dir(folder):
    os.makedirs(folder, exist_ok=True)


def clear_folder(folder, extensions=(".bmp", ".png", ".jpg", ".jpeg")):
    ensure_dir(folder)

    for ext in extensions:
        for path in glob.glob(os.path.join(folder, f"*{ext}")):
            if os.path.isfile(path):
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


def get_screen_size():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()

        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()

        root.destroy()

        return screen_width, screen_height

    except Exception:
        return 1280, 720


def resize_to_fit_screen(image, margin=120):
    screen_width, screen_height = get_screen_size()

    max_width = screen_width - margin
    max_height = screen_height - margin

    h, w = image.shape[:2]

    scale_w = max_width / float(w)
    scale_h = max_height / float(h)

    scale = min(scale_w, scale_h, 1.0)

    new_width = int(w * scale)
    new_height = int(h * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


# ============================================================
# PRODUCT PATH HELPERS
# ============================================================

def normalize_product_paths(product_paths):
    """
    Required keys:
        base
        roi
        master_masks
        master_capture
        qc_result

    The controller should pass this dictionary.
    """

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


def prepare_product_folders(product_paths, clear_old_output=False):
    product_paths = normalize_product_paths(product_paths)

    ensure_dir(product_paths["base"])
    ensure_dir(product_paths["roi"])
    ensure_dir(product_paths["master_masks"])
    ensure_dir(product_paths["master_capture"])
    ensure_dir(product_paths["qc_result"])

    if clear_old_output:
        clear_folder(product_paths["roi"])
        clear_folder(product_paths["master_masks"])


# ============================================================
# MASKING FUNCTIONS
# ============================================================

def remove_small_components(binary, min_area=3):
    """
    Remove tiny white noise while preserving original shape.
    This avoids filling the entire textbox.
    """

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
    """
    Create binary laser mask from one ROI crop.

    Output:
        white = laser mark
        black = background
    """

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
    """
    Captures one Mono8 frame from camera.

    If preview=True:
        SPACE or S = capture
        Q or ESC   = cancel

    Returns:
        frame_gray
    """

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
            print("SPACE or S = capture")
            print("Q or ESC   = cancel")

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

            while True:
                with ia.fetch(timeout=1) as buffer:
                    component = buffer.payload.components[0]

                    image = component.data.reshape(
                        component.height,
                        component.width
                    )

                    frame_gray = image.astype(np.uint8).copy()

                    display, _ = resize_to_fit_screen(
                        frame_gray,
                        margin=DISPLAY_MARGIN
                    )

                    cv2.imshow(WINDOW_NAME, display)

                    key = cv2.waitKey(10) & 0xFF

                    if key in [ord("q"), ord("Q"), 27]:
                        raise RuntimeError("Camera capture cancelled.")

                    if key in [ord("s"), ord("S"), 32]:
                        captured_frame = frame_gray.copy()
                        break

            cv2.destroyWindow(WINDOW_NAME)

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
            ok = cv2.imwrite(save_path, captured_frame)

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
# ROI TEACHING FUNCTIONS
# ============================================================

def get_next_object_index(roi_folder):
    existing = glob.glob(os.path.join(roi_folder, "object*.bmp"))

    max_index = 0

    for path in existing:
        name = os.path.splitext(os.path.basename(path))[0]

        if name.startswith("object"):
            number_text = name.replace("object", "")

            if number_text.isdigit():
                max_index = max(max_index, int(number_text))

    return max_index + 1


def save_roi_and_mask(
    master_frame,
    bbox,
    object_index,
    product_paths,
    masking_config=None
):
    x, y, w, h = bbox

    gray = to_gray(master_frame)

    crop = gray[y:y + h, x:x + w]

    if crop.size == 0:
        print("WARNING: empty crop ignored.")
        return None

    object_name = f"object{object_index}"

    roi_path = os.path.join(
        product_paths["roi"],
        f"{object_name}.bmp"
    )

    mask_path = os.path.join(
        product_paths["master_masks"],
        f"masking_{object_index - 1:02d}_{object_name}.bmp"
    )

    mask = create_laser_mask(
        crop,
        config=masking_config
    )

    cv2.imwrite(roi_path, crop)
    cv2.imwrite(mask_path, mask)

    record = {
        "object_name": object_name,
        "roi_path": roi_path,
        "mask_path": mask_path,
        "bbox": bbox,
        "mask_white": int(cv2.countNonZero(mask)),
    }

    print("--------------------------------")
    print("Saved ROI :", roi_path)
    print("Saved mask:", mask_path)
    print("BBox      :", bbox)
    print("White px  :", record["mask_white"])

    return record


def select_rois_from_frame(
    master_frame,
    product_paths,
    masking_config=None
):
    """
    Interactive ROI selection.

    Controls:
        Drag mouse      = select ROI
        ENTER / SPACE   = save selected ROI
        ESC             = finish
    """

    print()
    print("================================")
    print("ROI SELECTION MODE")
    print("Drag ROI, then press ENTER or SPACE.")
    print("Press ESC or select empty ROI to finish.")
    print("================================")
    print()

    display_base = to_bgr(master_frame)

    display_image, scale = resize_to_fit_screen(
        display_base,
        margin=DISPLAY_MARGIN
    )

    object_index = get_next_object_index(product_paths["roi"])

    selected_records = []

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        temp_display = display_image.copy()

        cv2.putText(
            temp_display,
            f"Next: object{object_index} | ENTER/SPACE=save | ESC=finish",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        roi = cv2.selectROI(
            WINDOW_NAME,
            temp_display,
            showCrosshair=True,
            fromCenter=False
        )

        dx, dy, dw, dh = roi

        if dw == 0 or dh == 0:
            print("ROI selection finished.")
            break

        x = int(dx / scale)
        y = int(dy / scale)
        w = int(dw / scale)
        h = int(dh / scale)

        img_h, img_w = master_frame.shape[:2]

        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))

        record = save_roi_and_mask(
            master_frame=master_frame,
            bbox=(x, y, w, h),
            object_index=object_index,
            product_paths=product_paths,
            masking_config=masking_config
        )

        if record is not None:
            selected_records.append(record)

            cv2.rectangle(
                display_image,
                (dx, dy),
                (dx + dw, dy + dh),
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_image,
                f"object{object_index}",
                (dx, max(20, dy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            object_index += 1

    cv2.destroyWindow(WINDOW_NAME)

    return selected_records


# ============================================================
# PUBLIC API
# ============================================================

def run_masking_for_product(
    product_paths,
    use_camera=True,
    static_master_image_path=None,
    clear_old_output=True,
    masking_config=None,
    camera_config=None,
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

    if camera_config is None:
        camera_config = {}

    product_paths = normalize_product_paths(product_paths)

    prepare_product_folders(
        product_paths,
        clear_old_output=clear_old_output
    )

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    master_capture_path = os.path.join(
        product_paths["master_capture"],
        f"master_{timestamp}.bmp"
    )

    if use_camera:
        master_frame = capture_frame_from_camera(
            sdk_path=camera_config.get("sdk_path", DEFAULT_SDK_PATH),
            cti_path=camera_config.get("cti_path", DEFAULT_CTI_PATH),
            exposure_time=camera_config.get("exposure_time", DEFAULT_EXPOSURE_TIME),
            gain_raw=camera_config.get("gain_raw", DEFAULT_GAIN_RAW),
            pixel_format=camera_config.get("pixel_format", DEFAULT_PIXEL_FORMAT),
            preview=camera_config.get("preview", True),
            save_path=master_capture_path,
        )
    else:
        if not static_master_image_path:
            raise ValueError("static_master_image_path is required when use_camera=False")

        master_frame = cv2.imread(
            static_master_image_path,
            cv2.IMREAD_COLOR
        )

        if master_frame is None:
            raise FileNotFoundError(static_master_image_path)

        cv2.imwrite(master_capture_path, to_gray(master_frame))

    records = select_rois_from_frame(
        master_frame=master_frame,
        product_paths=product_paths,
        masking_config=masking_config
    )

    return {
        "ok": True,
        "product_base": product_paths["base"],
        "roi_folder": product_paths["roi"],
        "master_mask_folder": product_paths["master_masks"],
        "master_capture_path": master_capture_path,
        "roi_count": len(records),
        "records": records,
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

    result = run_masking_for_product(
        test_product_paths,
        use_camera=True,
        clear_old_output=True
    )

    print(result)