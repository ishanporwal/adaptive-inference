import torch
import onnx
import onnxruntime as ort
import time

from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models import resnet50, ResNet50_Weights

def main():
    device = "cpu"
    model_name = "resnet18"
    batch_size = 1

    if device == "cpu":
        provider = "CPUExecutionProvider"
    else:
        provider = "CUDAExecutionProvider"
        

    weights18 = ResNet18_Weights.DEFAULT
    weights50 = ResNet50_Weights.DEFAULT

    if model_name == "resnet18":
        model = resnet18(weights=weights18)
    else:
        model = resnet50(weights=weights50)

    model_path = f"{model_name}.onnx"
    
    model.eval()
    torch.onnx.export(model,                                # model being run
                    torch.randn(batch_size, 3, 224, 224),    # model input (or a tuple for multiple inputs)
                    model_path,           # where to save the model (can be a file or file-like object)
                    input_names = ['input'],              # the model's input names
                    output_names = ['output'],            # the model's output names
                    opset_version=12,
                    dynamo=False,
                    external_data=False)

    onnx_model = onnx.load(model_path)
    onnx.checker.check_model(onnx_model)

    x = torch.randn(batch_size, 3, 224, 224)
    if device == "gpu":
        ort.preload_dlls(directory="")
    ort_sess = ort.InferenceSession(model_path, providers=[provider])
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