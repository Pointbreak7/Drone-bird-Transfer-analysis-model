"""
Drone vs Bird — Inference Script
Run predictions on images, videos, or live webcam feed.
"""

import argparse
from pathlib import Path


def predict(weights: str, source: str, imgsz: int = 640, conf: float = 0.4,
            iou: float = 0.5, save: bool = True, show: bool = False):
    """
    Run inference on any source:
        source = 'path/to/image.jpg'
        source = 'path/to/video.mp4'
        source = 'path/to/folder/'
        source = '0'   (webcam)
        source = 'rtsp://...' (IP camera)
    """
    from ultralytics import YOLO

    model = YOLO(weights)

    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        save=save,
        show=show,
        line_width=2,
        classes=[0, 1],   # 0=drone, 1=bird
        verbose=True,
    )

    # Print summary
    for r in results:
        boxes = r.boxes
        if boxes is not None and len(boxes):
            for box in boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                name = ["drone", "bird"][cls]
                xyxy = box.xyxy[0].tolist()
                print(f"  [{name.upper()}] conf={conf:.2f}  bbox={[round(v,1) for v in xyxy]}")
        else:
            print("  No detections.")

    return results


def export_model(weights: str, fmt: str = "onnx"):
    """
    Export to ONNX / TFLite / TensorRT etc.
    fmt options: onnx, tflite, engine (TRT), coreml, openvino
    """
    from ultralytics import YOLO
    model = YOLO(weights)
    model.export(format=fmt, imgsz=640, half=False, simplify=True)
    print(f"Model exported as {fmt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")

    pred = sub.add_parser("predict")
    pred.add_argument("--weights", required=True)
    pred.add_argument("--source",  required=True, help="image/video/folder/webcam(0)")
    pred.add_argument("--conf",    type=float, default=0.4)
    pred.add_argument("--iou",     type=float, default=0.5)
    pred.add_argument("--imgsz",   type=int,   default=640)
    pred.add_argument("--show",    action="store_true")

    exp = sub.add_parser("export")
    exp.add_argument("--weights", required=True)
    exp.add_argument("--format",  default="onnx", help="onnx/tflite/engine/openvino")

    args = p.parse_args()

    if args.cmd == "predict":
        predict(args.weights, args.source, args.imgsz, args.conf, args.iou, show=args.show)
    elif args.cmd == "export":
        export_model(args.weights, args.format)
    else:
        print("Use: python infer.py [predict|export] --help")
