FROM pytorch/pytorch:2.15.0-cuda13.4-cudnn9-devel

RUN apt-get update --fix-missing && \
    apt-get install -y --no-install-recommends git

COPY requirements.txt .
RUN pip install -r requirements.txt --break-system-packages