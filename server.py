import os
from fastapi import FastAPI, Request, HTTPException
import tensorrt as trt
import pycuda.driver as cuda
import numpy as np

from test_trt import build_engine, infer

app = FastAPI()

# init model and execution context once
logger = trt.Logger(trt.Logger.WARNING)
model_name = os.environ.get("MODEL_NAME", "resnet50")
print(model_name)
engine = build_engine(f"{model_name}.onnx", logger)
context = engine.create_execution_context()

# allocate gpu memory once
input = np.empty((1, 3, 224, 224), dtype=np.float32)
output = np.empty((1, 1000), dtype=np.float32)

input_mem = cuda.mem_alloc(input.nbytes)
output_mem = cuda.mem_alloc(output.nbytes)


@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/infer")
async def inference(request: Request):
    # receive input tensor over HTTP
    data = await request.body()
    if len(data) != input.nbytes:
        raise HTTPException(400, "Invalid input size")
    input_tensor = np.frombuffer(data, dtype=np.float32)
    input_tensor = input_tensor.reshape(input.shape)

    # execute tensorrt inference
    result = infer(context, input_tensor, output, input_mem, output_mem)

    return {"output": result.tolist()}