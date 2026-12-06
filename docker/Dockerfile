# Environment used for the paper: PyTorch 2.4.1, CUDA 12.1.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
ENV MPLBACKEND=Agg
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt
WORKDIR /workspace/HERF
