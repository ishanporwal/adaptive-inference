import os
import requests
import numpy as np

def main():
    url = os.environ["INFERENCE_SERVER_URL"]
    # generate input tensor
    input_tensor = np.random.randn(1, 3, 224, 224).astype(np.float32)
    # send inference request
    response = requests.post(url, data=input_tensor.tobytes())
    response.raise_for_status()
    # convert response back into numpy array
    output_tensor = np.array(response.json()["output"], dtype=np.float32)
    print(output_tensor.shape)

if __name__ == "__main__":
    main()