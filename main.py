import os
import re
import time
import threading
import traceback

from pymodbus.server import StartSerialServer
from pymodbus.datastore import ModbusSlaveContext, ModbusServerContext
from pymodbus.datastore import ModbusSequentialDataBlock
from pymodbus.transaction import ModbusRtuFramer

import masking_api
import qc_api


# ============================================================
# SIMULATION MODE
# ============================================================

SIMULATION_MODE = True
SIM_PRODUCT_NAME = "TEST_PRODUCT"


# ============================================================
# MODBUS SERVER SETTINGS
# ============================================================

SLAVE_ID = 2

MODBUS_PORT = "COM7"
MODBUS_BAUDRATE = 115200
MODBUS_BYTESIZE = 8
MODBUS_PARITY = "E"
MODBUS_STOPBITS = 1


# ============================================================
# PRODUCT ROOT
# ============================================================

PRODUCT_ROOT = "products"


# ============================================================
# HMI / PLC -> PC COMMAND COILS
# ============================================================

COIL_REQ_PRODUCT_SYNC = 0
COIL_REQ_CREATE_MASK = 1
COIL_REQ_RUN_MATCHING = 2
COIL_REQ_RUN_QC = 3
COIL_REQ_RESET_STATUS = 4


# ============================================================
# PC -> HMI / PLC STATUS COILS
# ============================================================

COIL_PC_ALIVE = 10

COIL_PRODUCT_SYNC_BUSY = 11
COIL_PRODUCT_SYNC_DONE = 12
COIL_PRODUCT_SYNC_OK = 13
COIL_PRODUCT_SYNC_ERROR = 14

COIL_MASKING_BUSY = 20
COIL_MASKING_DONE = 21
COIL_MASKING_ERROR = 22

COIL_MATCHING_BUSY = 30
COIL_MATCHING_DONE = 31
COIL_MATCHING_ERROR = 32

COIL_QC_BUSY = 40
COIL_QC_DONE = 41
COIL_QC_PASS = 42
COIL_QC_FAIL = 43
COIL_QC_ERROR = 44


# ============================================================
# HOLDING REGISTERS
# ============================================================

HR_PRODUCT_NAME_START = 100
HR_PRODUCT_NAME_LENGTH = 20

HR_PC_PRODUCT_ECHO_START = 130
HR_PC_PRODUCT_ECHO_LENGTH = 20

HR_LAST_ERROR_CODE = 160
HR_LAST_EXTRA_COUNT = 161
HR_LAST_MISSING_COUNT = 162
HR_LAST_FAIL_COUNT = 163


# ============================================================
# ERROR CODES
# ============================================================

ERR_NONE = 0
ERR_INVALID_PRODUCT = 1
ERR_PRODUCT_NOT_SYNCED = 2
ERR_MASKING_FAILED = 10
ERR_MATCHING_FAILED = 20
ERR_QC_FAILED_RUNTIME = 30
ERR_UNKNOWN = 99


# ============================================================
# MODBUS DATASTORE
# ============================================================

store = ModbusSlaveContext(
    di=ModbusSequentialDataBlock(0, [0] * 500),
    co=ModbusSequentialDataBlock(0, [0] * 500),
    hr=ModbusSequentialDataBlock(0, [0] * 500),
    ir=ModbusSequentialDataBlock(0, [0] * 500),
)

context = ModbusServerContext(
    slaves={SLAVE_ID: store},
    single=False
)


# ============================================================
# STATE
# ============================================================

current_product_name = None
current_product_paths = None
product_synced = False
busy_lock = threading.Lock()


# ============================================================
# BASIC MODBUS HELPERS
# ============================================================

def read_coil(address):
    return bool(context[SLAVE_ID].getValues(1, address, count=1)[0])


def write_coil(address, value):
    context[SLAVE_ID].setValues(
        1,
        address,
        [1 if value else 0]
    )


def write_coils(addresses, value):
    for address in addresses:
        write_coil(address, value)


def read_hr(address, count=1):
    return context[SLAVE_ID].getValues(
        3,
        address,
        count=count
    )


def write_hr(address, values):
    if not isinstance(values, list):
        values = [values]

    context[SLAVE_ID].setValues(
        3,
        address,
        values
    )


# ============================================================
# STRING <-> HOLDING REGISTER HELPERS
# ============================================================

def registers_to_string(registers):
    chars = []

    for reg in registers:
        high = (reg >> 8) & 0xFF
        low = reg & 0xFF

        if high != 0:
            chars.append(chr(high))

        if low != 0:
            chars.append(chr(low))

    return "".join(chars).strip()


def string_to_registers(text, length):
    text = text[:length * 2]
    raw = text.encode("ascii", errors="ignore")

    if len(raw) % 2 != 0:
        raw += b"\x00"

    registers = []

    for i in range(0, len(raw), 2):
        high = raw[i]
        low = raw[i + 1]

        registers.append(
            (high << 8) + low
        )

    while len(registers) < length:
        registers.append(0)

    return registers[:length]


def read_hmi_product_name():
    regs = read_hr(
        HR_PRODUCT_NAME_START,
        HR_PRODUCT_NAME_LENGTH
    )

    return registers_to_string(regs)


def write_pc_product_echo(product_name):
    regs = string_to_registers(
        product_name,
        HR_PC_PRODUCT_ECHO_LENGTH
    )

    write_hr(
        HR_PC_PRODUCT_ECHO_START,
        regs
    )


# ============================================================
# PRODUCT FOLDER HELPERS
# ============================================================

def sanitize_product_name(name):
    name = name.strip()

    # Allow only safe folder characters.
    name = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        name
    )

    return name


def get_product_paths(product_name):
    base = os.path.join(
        PRODUCT_ROOT,
        product_name
    )

    return {
        "base": base,
        "roi": os.path.join(base, "ROI"),
        "master_masks": os.path.join(base, "master_masks"),
        "master_capture": os.path.join(base, "master_capture"),
        "qc_result": os.path.join(base, "qc_result"),
        "config": os.path.join(base, "config.json"),
    }


def ensure_product_folders(product_paths):
    for key in [
        "base",
        "roi",
        "master_masks",
        "master_capture",
        "qc_result",
    ]:
        os.makedirs(
            product_paths[key],
            exist_ok=True
        )


def product_has_master_data(product_paths):
    roi_folder = product_paths["roi"]
    mask_folder = product_paths["master_masks"]

    roi_ok = (
        os.path.isdir(roi_folder)
        and len(os.listdir(roi_folder)) > 0
    )

    mask_ok = (
        os.path.isdir(mask_folder)
        and len(os.listdir(mask_folder)) > 0
    )

    return roi_ok and mask_ok


# ============================================================
# STATUS HELPERS
# ============================================================

def clear_status_flags():
    write_coils(
        [
            COIL_PRODUCT_SYNC_BUSY,
            COIL_PRODUCT_SYNC_DONE,
            COIL_PRODUCT_SYNC_OK,
            COIL_PRODUCT_SYNC_ERROR,

            COIL_MASKING_BUSY,
            COIL_MASKING_DONE,
            COIL_MASKING_ERROR,

            COIL_MATCHING_BUSY,
            COIL_MATCHING_DONE,
            COIL_MATCHING_ERROR,

            COIL_QC_BUSY,
            COIL_QC_DONE,
            COIL_QC_PASS,
            COIL_QC_FAIL,
            COIL_QC_ERROR,
        ],
        False
    )

    write_hr(HR_LAST_ERROR_CODE, ERR_NONE)
    write_hr(HR_LAST_EXTRA_COUNT, 0)
    write_hr(HR_LAST_MISSING_COUNT, 0)
    write_hr(HR_LAST_FAIL_COUNT, 0)


def set_error(error_code):
    write_hr(
        HR_LAST_ERROR_CODE,
        error_code
    )


# ============================================================
# SIMULATION HELPERS
# ============================================================

def pulse_coil(address, pulse_time=0.2):
    write_coil(address, True)
    time.sleep(pulse_time)
    write_coil(address, False)


def simulation_write_hmi_product_name(product_name):
    regs = string_to_registers(
        product_name,
        HR_PRODUCT_NAME_LENGTH
    )

    write_hr(
        HR_PRODUCT_NAME_START,
        regs
    )

    print("SIM HMI wrote product name:", product_name)


def simulation_print_status():
    product_echo_regs = read_hr(
        HR_PC_PRODUCT_ECHO_START,
        HR_PC_PRODUCT_ECHO_LENGTH
    )

    product_echo = registers_to_string(product_echo_regs)

    print()
    print("========== SIM STATUS ==========")
    print("CURRENT PC PRODUCT:", current_product_name)
    print("PRODUCT SYNCED:", product_synced)
    print("PC_PRODUCT_ECHO:", product_echo)

    print("PC_ALIVE:", read_coil(COIL_PC_ALIVE))

    print("PRODUCT_SYNC_BUSY:", read_coil(COIL_PRODUCT_SYNC_BUSY))
    print("PRODUCT_SYNC_DONE:", read_coil(COIL_PRODUCT_SYNC_DONE))
    print("PRODUCT_SYNC_OK:", read_coil(COIL_PRODUCT_SYNC_OK))
    print("PRODUCT_SYNC_ERROR:", read_coil(COIL_PRODUCT_SYNC_ERROR))

    print("MASKING_BUSY:", read_coil(COIL_MASKING_BUSY))
    print("MASKING_DONE:", read_coil(COIL_MASKING_DONE))
    print("MASKING_ERROR:", read_coil(COIL_MASKING_ERROR))

    print("MATCHING_BUSY:", read_coil(COIL_MATCHING_BUSY))
    print("MATCHING_DONE:", read_coil(COIL_MATCHING_DONE))
    print("MATCHING_ERROR:", read_coil(COIL_MATCHING_ERROR))

    print("QC_BUSY:", read_coil(COIL_QC_BUSY))
    print("QC_DONE:", read_coil(COIL_QC_DONE))
    print("QC_PASS:", read_coil(COIL_QC_PASS))
    print("QC_FAIL:", read_coil(COIL_QC_FAIL))
    print("QC_ERROR:", read_coil(COIL_QC_ERROR))

    print("ERROR_CODE:", read_hr(HR_LAST_ERROR_CODE, 1)[0])
    print("EXTRA_COUNT:", read_hr(HR_LAST_EXTRA_COUNT, 1)[0])
    print("MISSING_COUNT:", read_hr(HR_LAST_MISSING_COUNT, 1)[0])
    print("FAIL_COUNT:", read_hr(HR_LAST_FAIL_COUNT, 1)[0])
    print("===============================")
    print()


def simulation_console_loop():
    print()
    print("================================")
    print("SIMULATION HMI MODE ENABLED")
    print("================================")
    print("Commands:")
    print("  p = write product name")
    print("  s = product sync")
    print("  m = create master / masking")
    print("  q = run QC")
    print("  r = reset status")
    print("  v = view status")
    print("  x = exit simulation console")
    print("================================")
    print()

    simulation_write_hmi_product_name(SIM_PRODUCT_NAME)

    while True:
        cmd = input(
            "SIM HMI command [p/s/m/q/r/v/x]: "
        ).strip().lower()

        if cmd == "p":
            name = input("Product name: ").strip()

            if name:
                simulation_write_hmi_product_name(name)
            else:
                print("Product name ignored because empty.")

        elif cmd == "s":
            print("SIM: Product Sync request")
            pulse_coil(COIL_REQ_PRODUCT_SYNC)

        elif cmd == "m":
            print("SIM: Create Masking request")
            pulse_coil(COIL_REQ_CREATE_MASK)

        elif cmd == "q":
            print("SIM: Run QC request")
            pulse_coil(COIL_REQ_RUN_QC)

        elif cmd == "r":
            print("SIM: Reset Status request")
            pulse_coil(COIL_REQ_RESET_STATUS)

        elif cmd == "v":
            simulation_print_status()

        elif cmd == "x":
            print("Exiting simulation console.")
            break

        else:
            print("Unknown command.")


# ============================================================
# API: PRODUCT SYNC
# ============================================================

def api_product_sync():
    global current_product_name
    global current_product_paths
    global product_synced

    write_coil(COIL_PRODUCT_SYNC_BUSY, True)
    write_coil(COIL_PRODUCT_SYNC_DONE, False)
    write_coil(COIL_PRODUCT_SYNC_OK, False)
    write_coil(COIL_PRODUCT_SYNC_ERROR, False)

    try:
        raw_name = read_hmi_product_name()
        product_name = sanitize_product_name(raw_name)

        if not product_name:
            raise ValueError("Empty or invalid product name from HMI.")

        product_paths = get_product_paths(product_name)
        ensure_product_folders(product_paths)

        write_pc_product_echo(product_name)

        current_product_name = product_name
        current_product_paths = product_paths
        product_synced = True

        write_coil(COIL_PRODUCT_SYNC_OK, True)
        set_error(ERR_NONE)

        print("PRODUCT SYNC OK:", product_name)
        print("Product folder:", product_paths["base"])

    except Exception:
        current_product_name = None
        current_product_paths = None
        product_synced = False

        write_coil(COIL_PRODUCT_SYNC_ERROR, True)
        set_error(ERR_INVALID_PRODUCT)

        print("PRODUCT SYNC ERROR")
        traceback.print_exc()

    finally:
        write_coil(COIL_PRODUCT_SYNC_BUSY, False)
        write_coil(COIL_PRODUCT_SYNC_DONE, True)


# ============================================================
# API: MASKING / MASTER CREATION
# ============================================================

def api_create_masking():
    if not product_synced or current_product_paths is None:
        write_coil(COIL_MASKING_ERROR, True)
        write_coil(COIL_MASKING_DONE, True)
        set_error(ERR_PRODUCT_NOT_SYNCED)
        print("MASKING ERROR: product not synced")
        return

    write_coil(COIL_MASKING_BUSY, True)
    write_coil(COIL_MASKING_DONE, False)
    write_coil(COIL_MASKING_ERROR, False)

    try:
        print("START MASKING PRODUCT:", current_product_name)
        print("Product folder:", current_product_paths["base"])

        result = masking_api.run_masking_for_product(
            current_product_paths,
            use_camera=True,
            clear_old_output=True,
            camera_config={
                "preview": True
            }
        )

        print("MASKING RESULT:", result)

        write_coil(COIL_MASKING_ERROR, False)
        set_error(ERR_NONE)

    except Exception:
        write_coil(COIL_MASKING_ERROR, True)
        set_error(ERR_MASKING_FAILED)

        print("MASKING ERROR")
        traceback.print_exc()

    finally:
        write_coil(COIL_MASKING_BUSY, False)
        write_coil(COIL_MASKING_DONE, True)


# ============================================================
# API: MATCHING ONLY
# ============================================================

def api_run_matching_only():
    """
    Matching-only placeholder.

    This does not open ROI teaching.
    This only checks whether the selected product already has ROI
    templates and master masks.
    """

    if not product_synced or current_product_paths is None:
        write_coil(COIL_MATCHING_ERROR, True)
        write_coil(COIL_MATCHING_DONE, True)
        set_error(ERR_PRODUCT_NOT_SYNCED)
        print("MATCHING ERROR: product not synced")
        return

    write_coil(COIL_MATCHING_BUSY, True)
    write_coil(COIL_MATCHING_DONE, False)
    write_coil(COIL_MATCHING_ERROR, False)

    try:
        if not product_has_master_data(current_product_paths):
            raise RuntimeError("Product has no ROI or master mask data.")

        print("MATCHING CHECK OK:", current_product_name)
        print("ROI folder:", current_product_paths["roi"])
        print("Master mask folder:", current_product_paths["master_masks"])

        write_coil(COIL_MATCHING_ERROR, False)
        set_error(ERR_NONE)

    except Exception:
        write_coil(COIL_MATCHING_ERROR, True)
        set_error(ERR_MATCHING_FAILED)

        print("MATCHING ERROR")
        traceback.print_exc()

    finally:
        write_coil(COIL_MATCHING_BUSY, False)
        write_coil(COIL_MATCHING_DONE, True)


# ============================================================
# API: QC
# ============================================================

def api_run_qc():
    if not product_synced or current_product_paths is None:
        write_coil(COIL_QC_ERROR, True)
        write_coil(COIL_QC_DONE, True)
        set_error(ERR_PRODUCT_NOT_SYNCED)
        print("QC ERROR: product not synced")
        return

    write_coil(COIL_QC_BUSY, True)
    write_coil(COIL_QC_DONE, False)
    write_coil(COIL_QC_PASS, False)
    write_coil(COIL_QC_FAIL, False)
    write_coil(COIL_QC_ERROR, False)

    try:
        if not product_has_master_data(current_product_paths):
            raise RuntimeError("Product has no ROI or master mask data.")

        print("START QC PRODUCT:", current_product_name)
        print("ROI folder:", current_product_paths["roi"])
        print("Master mask folder:", current_product_paths["master_masks"])
        print("QC result folder:", current_product_paths["qc_result"])

        # IMPORTANT:
        # QC must call qc_api, not masking_api.
        # preview=False means automatic one-frame capture for production.
        result = qc_api.run_qc_for_product(
            current_product_paths,
            use_camera=True,
            camera_config={
                "preview": True
            }
        )

        total_extra = int(result.get("total_extra", 0))
        total_missing = int(result.get("total_missing", 0))
        fail_count = int(result.get("fail_count", 0))

        write_hr(HR_LAST_EXTRA_COUNT, min(total_extra, 65535))
        write_hr(HR_LAST_MISSING_COUNT, min(total_missing, 65535))
        write_hr(HR_LAST_FAIL_COUNT, min(fail_count, 65535))

        if result.get("pass", False):
            write_coil(COIL_QC_PASS, True)
            write_coil(COIL_QC_FAIL, False)
        else:
            write_coil(COIL_QC_PASS, False)
            write_coil(COIL_QC_FAIL, True)

        write_coil(COIL_QC_ERROR, False)
        set_error(ERR_NONE)

        print("QC DONE:", result.get("final_decision"))

    except Exception:
        write_coil(COIL_QC_ERROR, True)
        write_coil(COIL_QC_PASS, False)
        write_coil(COIL_QC_FAIL, True)
        set_error(ERR_QC_FAILED_RUNTIME)

        print("QC ERROR")
        traceback.print_exc()

    finally:
        write_coil(COIL_QC_BUSY, False)
        write_coil(COIL_QC_DONE, True)


# ============================================================
# COMMAND EDGE DETECTION
# ============================================================

previous_command_state = {
    COIL_REQ_PRODUCT_SYNC: False,
    COIL_REQ_CREATE_MASK: False,
    COIL_REQ_RUN_MATCHING: False,
    COIL_REQ_RUN_QC: False,
    COIL_REQ_RESET_STATUS: False,
}


def rising_edge(coil_address):
    current = read_coil(coil_address)
    previous = previous_command_state[coil_address]

    previous_command_state[coil_address] = current

    return current and not previous


# ============================================================
# MAIN MONITOR LOOP
# ============================================================

def monitor_loop():
    heartbeat = False
    last_heartbeat_time = time.time()

    clear_status_flags()

    print("PC QC controller monitor started.")

    while True:
        try:
            now = time.time()

            if now - last_heartbeat_time >= 0.5:
                heartbeat = not heartbeat
                write_coil(COIL_PC_ALIVE, heartbeat)
                last_heartbeat_time = now

            if rising_edge(COIL_REQ_RESET_STATUS):
                clear_status_flags()
                print("Status reset requested.")

            if busy_lock.locked():
                time.sleep(0.05)
                continue

            if rising_edge(COIL_REQ_PRODUCT_SYNC):
                threading.Thread(
                    target=run_api_thread,
                    args=(api_product_sync,),
                    daemon=True
                ).start()

            elif rising_edge(COIL_REQ_CREATE_MASK):
                threading.Thread(
                    target=run_api_thread,
                    args=(api_create_masking,),
                    daemon=True
                ).start()

            elif rising_edge(COIL_REQ_RUN_MATCHING):
                threading.Thread(
                    target=run_api_thread,
                    args=(api_run_matching_only,),
                    daemon=True
                ).start()

            elif rising_edge(COIL_REQ_RUN_QC):
                threading.Thread(
                    target=run_api_thread,
                    args=(api_run_qc,),
                    daemon=True
                ).start()

        except Exception:
            set_error(ERR_UNKNOWN)
            print("MONITOR LOOP ERROR")
            traceback.print_exc()

        time.sleep(0.05)


def run_api_thread(api_function):
    with busy_lock:
        api_function()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    threading.Thread(
        target=monitor_loop,
        daemon=True
    ).start()

    if SIMULATION_MODE:
        simulation_console_loop()

    else:
        print("Starting Modbus RTU Server...")
        print("Port:", MODBUS_PORT)
        print("Slave ID:", SLAVE_ID)

        StartSerialServer(
            context=context,
            framer=ModbusRtuFramer,
            port=MODBUS_PORT,
            baudrate=MODBUS_BAUDRATE,
            bytesize=MODBUS_BYTESIZE,
            parity=MODBUS_PARITY,
            stopbits=MODBUS_STOPBITS,
            identity=None
        )