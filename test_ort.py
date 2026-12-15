import torch
import onnx
import onnxruntime as ort


from torchvision.models import resnet18, ResNet18_Weights

def main():
    device = "cpu"
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights).to(device)
    model.eval()
    torch.onnx.export(model,                                # model being run
                    torch.randn(1, 3, 224, 224).to(device),    # model input (or a tuple for multiple inputs)
                    "resnet18.onnx",           # where to save the model (can be a file or file-like object)
                    input_names = ['input'],              # the model's input names
                    output_names = ['output'])            # the model's output names

    onnx_model = onnx.load("resnet18.onnx")
    onnx.checker.check_model(onnx_model)

    x = torch.randn(1, 3, 224, 224).to(device)
    ort_sess = ort.InferenceSession('resnet18.onnx', providers=["CPUExecutionProvider"])
    outputs = ort_sess.run(None, {'input': x.numpy()})
    print(outputs[0].shape)


if __name__ == "__main__":
    main()