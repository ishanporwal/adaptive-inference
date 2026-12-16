import torch
import onnx
import onnxruntime as ort
import time

from torchvision.models import resnet18, ResNet18_Weights

def main():
    device = "gpu"

    if device == "cpu":
        provider = "CPUExecutionProvider"
    else:
        provider = "CUDAExecutionProvider"
        

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    torch.onnx.export(model,                                # model being run
                    torch.randn(1, 3, 224, 224),    # model input (or a tuple for multiple inputs)
                    "resnet18.onnx",           # where to save the model (can be a file or file-like object)
                    input_names = ['input'],              # the model's input names
                    output_names = ['output'])            # the model's output names

    onnx_model = onnx.load("resnet18.onnx")
    onnx.checker.check_model(onnx_model)

    x = torch.randn(1, 3, 224, 224)
    if device == "gpu":
        ort.preload_dlls(directory="")
    ort_sess = ort.InferenceSession('resnet18.onnx', providers=[provider])
    print(ort_sess.get_providers()[0])
    # warmup for overhead
    for _ in range(10):
        ort_sess.run(None, {'input': x.numpy()})
    start = time.perf_counter();

    for _ in range(50):
        ort_sess.run(None, {'input': x.numpy()})

    elapsed = time.perf_counter() - start

    print(f"mean latency: {elapsed/50*1000} ms")

    outputs = ort_sess.run(None, {'input': x.numpy()})
    print(outputs[0].shape)


if __name__ == "__main__":
    main()