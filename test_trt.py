import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import time

def main():
    model_name = "resnet18"
    model_path = f"{model_name}.onnx"

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # empty tensorrt network w/ explicit batch size
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    # used to translate onnx ops into tensorrt ops -> network
    parser = trt.OnnxParser(network, logger)

    # load model
    with open(model_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return
    # builder
    config = builder.create_builder_config()
    # 256 mib for workspace
    config.max_workspace_size = 1 << 28
    # build engine w/ builder
    engine = builder.build_engine(network, config)

    if engine is None:
        raise RuntimeError("Failed to build engine")

    print("Engine built successfully")


if __name__ == "__main__":
    main()