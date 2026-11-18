"""Export the Awiros plate OCR model (Paddle, models/model.safetensors) to ONNX.

Run this ONCE on a PC that has Paddle installed:

    pip install paddlepaddle paddle2onnx
    python tools/export_ocr_onnx.py

It writes models/plate_ocr.onnx. That file is all the pipeline needs to
read plates, both on the PC and on the Jetson: Paddle is then no longer
needed at run time. The Jetson runs it with ONNX Runtime (TensorRT / CUDA)
or converts it to a TensorRT engine (tools/export_jetson.py).

The model input is a batch of plate rows, float32 [N, 3, 48, 320], BGR
scaled to [-1, 1]. The output is CTC character probabilities [N, 40, 64]
(see src/ocr_engine.py for the decoding).
"""

import argparse
import copy
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from awiros_worker import MODEL_CONFIG, IMAGE_SHAPE  # noqa: E402
from ocr_image import _ensure_paddleocr, load_safetensors_to_paddle  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weights", default=str(ROOT / "models" / "model.safetensors"))
    p.add_argument("--output", default=str(ROOT / "models" / "plate_ocr.onnx"))
    p.add_argument("--opset", type=int, default=14)
    args = p.parse_args()

    _ensure_paddleocr(str(ROOT / "third_party" / "PaddleOCR"))

    import paddle
    import paddle2onnx
    from ppocr.modeling.architectures import build_model

    paddle.set_device("cpu")

    model = build_model(copy.deepcopy(MODEL_CONFIG)["Architecture"])
    model.set_state_dict(load_safetensors_to_paddle(paddle, args.weights))
    model.eval()

    c, h, w = IMAGE_SHAPE
    static = paddle.jit.to_static(
        model,
        input_spec=[paddle.static.InputSpec([None, c, h, w], "float32", "x")],
        full_graph=True,
    )

    tmp = Path(tempfile.mkdtemp(prefix="ocr_export_"))
    try:
        paddle.jit.save(static, str(tmp / "inference"))

        model_file = next(
            (tmp / n for n in ("inference.json", "inference.pdmodel")
             if (tmp / n).is_file()),
            None,
        )
        if model_file is None:
            raise FileNotFoundError(f"Paddle did not write a model in {tmp}")

        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        paddle2onnx.export(
            str(model_file),
            str(tmp / "inference.pdiparams"),
            save_file=args.output,
            opset_version=args.opset,
            enable_onnx_checker=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"[EXPORT] Wrote {args.output}")


if __name__ == "__main__":
    main()
