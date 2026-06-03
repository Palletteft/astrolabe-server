ARG ALLUXIO_VERSION=2.9.4
ARG BASE_IMAGE=lmsysorg/sglang:v0.5.12.post1-cu129
FROM harbor.shopeemobile.com/aip/dataset-cache/alluxio-fuse:${ALLUXIO_VERSION} AS alluxio_fuse_archive

# From NGC container
FROM ${BASE_IMAGE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        sudo \
        openmpi-bin \
        openmpi-common \
        libopenmpi-dev \
        curl \
        unzip \
    && rm -rf /var/lib/apt/lists/*

# if uid is already used by other user. e.g. ubuntu
RUN if getent passwd ubuntu >/dev/null; then \
        usermod -l work ubuntu && \
        usermod -d /home/work -m work && \
        groupmod -n work ubuntu ; \
    fi && \
    mkdir -p /etc/sudoers.d && \
    echo "work ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/work && \
    chmod 440 /etc/sudoers.d/work

RUN pip install --upgrade pip
RUN git clone --depth 1 --branch f/latest-compass https://oauth2:kk5nNsnN2vPEVE1Ks63X@git.garena.com/shopee/llm/model-acceleration/inference/sglang.git /workspace/sglang \
    && cd /workspace/sglang && pip install --no-deps -e "python"
RUN pip install --upgrade transformers tokenizers

RUN pip install -U shopee-ais -i https://pypi.garenanow.com/simple/
RUN pip install blake3 boto3 requests
RUN pip install git+https://oauth2:kk5nNsnN2vPEVE1Ks63X@git.garena.com/shopee/llm/engineering/datasets.git

ENV DISABLE_VERSION_CHECK=1

RUN curl -sSf https://rclone.org/install.sh | bash

# Support Notebook
ENV INSTALL_DIR=/usr/lib/vscode-server
ENV EXTENSION_DIR=/home/work/.vscode-server/extensions
ENV DATA_DIR=/home/work/.vscode-server/data
ENV ENTRYPOINT="$INSTALL_DIR/bin/vscode-server --host 0.0.0.0 --port 8080 --without-connection-token --extensions-dir=$EXTENSION_DIR --data-dir=$DATA_DIR"
EXPOSE 8080
ENV PATH=$INSTALL_DIR/bin:${PATH}

# Paths Configurations
ENV PATH=${PATH}:/home/work/.local/bin
RUN export PATH
RUN chown -R work:work /usr/local/*
WORKDIR /home/work
USER work
RUN git config --global http.proxy aiproxy.shopee.io:80