import os
import requests
import numpy as np
import time

def request_inference(url, input_tensor):
    # send inference request
    response = requests.post(url, data=input_tensor.tobytes())
    response.raise_for_status()
    # convert response back into numpy array
    output_tensor = np.array(response.json()["output"], dtype=np.float32)
    return output_tensor

def main():
    url = os.environ["INFERENCE_SERVER_URL"]

    # generate input tensor
    input_tensor = np.random.randn(1, 3, 224, 224).astype(np.float32)

    # warmup executions
    for _ in range(10):
        request_inference(url, input_tensor)

    # actual benchmarking
    start = time.perf_counter()
    for _ in range(50):
        output_tensor = request_inference(url, input_tensor)
    elapsed = time.perf_counter() - start

    print(f"mean latency: {elapsed/50*1000} ms")
    print(output_tensor.shape)

if __name__ == "__main__":
    main()