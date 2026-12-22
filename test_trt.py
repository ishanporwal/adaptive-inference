import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import time

def build_engine(model_path, logger):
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
    return engine


def infer(context, input, output, input_mem, output_mem):
    # copy input to gpu and execute inference
    cuda.memcpy_htod(input_mem, input)
    context.execute_v2([int(input_mem), int(output_mem)])
    # copy output from gpu -> cpu
    cuda.memcpy_dtoh(output, output_mem)

    return output


def main():
    model_name = "resnet50"
    model_path = f"{model_name}.onnx"

    print(model_name)

    logger = trt.Logger(trt.Logger.WARNING)
    engine = build_engine(model_path, logger)

    if engine is None:
        return

    context = engine.create_execution_context()

    # input and output arrays
    input = np.random.randn(1,3,224,224).astype(np.float32)
    output = np.empty((1,1000),dtype=np.float32)

    # gpu memory allocation
    input_mem = cuda.mem_alloc(input.nbytes)
    output_mem = cuda.mem_alloc(output.nbytes)

    # warmup executions
    for _ in range(10):
        infer(context, input, output, input_mem, output_mem)

    # actual benchmarking
    start = time.perf_counter()
    for _ in range(50):
        infer(context, input, output, input_mem, output_mem)
    elapsed = time.perf_counter() - start

    print(f"mean latency: {elapsed/50*1000} ms")
    print(output.shape)


if __name__ == "__main__":
    main()