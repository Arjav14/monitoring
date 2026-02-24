import cv2
import yaml
import time
import logging

from detector import HumanDetector
from activity import ActivityMonitor
from db_logger import SystemLogger
from alert import AlertSystem


def load_config():
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # ---------------------------
    # Camera Setup
    # ---------------------------
    cap = cv2.VideoCapture(config["camera"]["source"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera"]["height"])

    if not cap.isOpened():
        logging.error("Camera could not be opened.")
        return

    # ---------------------------
    # Initialize Modules
    # ---------------------------
    detector = HumanDetector()

    activity = ActivityMonitor(
        config["thresholds"]["idle_minutes"],
        config["thresholds"]["break_minutes"],
        config["thresholds"]["absence_seconds"]
    )

    logger = SystemLogger(
        config["logging"]["csv_path"],
        config["logging"]["db_path"]
    )

    alert = AlertSystem(config["alerts"]["email_enabled"])

    roi = (
        config["roi"]["x1"],
        config["roi"]["y1"],
        config["roi"]["x2"],
        config["roi"]["y2"]
    )

    prev_gray = None

    logging.info("Operator Monitoring System Started")

    # ---------------------------
    # Main Loop
    # ---------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            logging.warning("Frame capture failed.")
            break

        # ---------------------------
        # Person Detection in ROI
        # ---------------------------
        detected = detector.detect_person(frame, roi)
        activity.update_presence(detected)

        # ---------------------------
        # Absence Check (10 seconds)
        # ---------------------------
        if activity.check_absence():
            logger.log("OPERATOR ABSENT > 10 SECONDS")
            alert.send_alert("Operator not visible for 10 seconds")
            logging.warning("Operator absent for more than 10 seconds")

        # ---------------------------
        # Motion / Idle Detection
        # ---------------------------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            idle = activity.detect_motion(prev_gray, gray)

            if idle:
                logger.log("IDLE")
                alert.send_alert("Operator Idle")
                logging.warning("Operator idle detected")

        prev_gray = gray

        # ---------------------------
        # Break Detection
        # ---------------------------
        if activity.check_break():
            logger.log("BREAK EXCEEDED")
            alert.send_alert("Operator break exceeded")
            logging.warning("Break threshold exceeded")

        # ---------------------------
        # Draw ROI
        # ---------------------------
        cv2.rectangle(frame,
                      (roi[0], roi[1]),
                      (roi[2], roi[3]),
                      (0, 255, 0),
                      2)

        # ---------------------------
        # On-Screen Absence Alert
        # ---------------------------
        if not activity.operator_present:
            elapsed = time.time() - activity.last_seen_time

            if elapsed > config["thresholds"]["absence_seconds"]:
                cv2.putText(
                    frame,
                    "ALERT: OPERATOR NOT PRESENT",
                    (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    3
                )

        # ---------------------------
        # Display Window
        # ---------------------------
        cv2.imshow("Operator Monitoring System", frame)

        # Press Q to exit safely
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ---------------------------
    # Cleanup
    # ---------------------------
    cap.release()
    cv2.destroyAllWindows()
    logging.info("System Stopped")


if __name__ == "__main__":
    main()