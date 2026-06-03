#FROM harbor.shopeemobile.com/aip/aip-image-hub/aip-prod/projects/123/compass-tuning:f-mgb-810ea03111
FROM harbor.shopeemobile.com/machine-translation/seallm/shopee-llm-model-acceleration-inference-compass-tuning:0.0.post1.dev120-eb173ea94-notebook

USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/*

RUN pip install -U shopee-ais -i https://pypi.garenanow.com/simple/
RUN pip install blake3 boto3 requests pyyaml

RUN git clone --depth 1 --branch f/compass-v4 https://oauth2:kk5nNsnN2vPEVE1Ks63X@git.garena.com/shopee/llm/model-acceleration/inference/Compass-Tuning.git /opt/Compass-Tuning \
    && cd /opt/Compass-Tuning && pip install --no-deps -e . \
    && /opt/venv/bin/python3 -m pip install --no-deps -e .

# datasets SDK 最后装，--no-deps 避免升级 huggingface-hub 等依赖破坏 transformers 兼容性
RUN pip install --no-deps --force-reinstall git+https://oauth2:qoGN1-SRyxzpQN5adC1Y@git.garena.com/shopee/llm/engineering/datasets.git \
    && /opt/venv/bin/python3 -m pip install --no-deps --force-reinstall git+https://oauth2:qoGN1-SRyxzpQN5adC1Y@git.garena.com/shopee/llm/engineering/datasets.git \
    && /opt/venv/bin/python3 -m pip install "huggingface-hub>=0.34.0,<1.0"

ENV DISABLE_VERSION_CHECK=1

RUN curl -sSf https://rclone.org/install.sh | bash

COPY pipeline/ /home/work/
COPY cpt/ /home/work/cpt/
RUN chown -R work:work /home/work && chmod -R +x /home/work/*.sh /home/work/**/*.sh 2>/dev/null; true

WORKDIR /home/work
USER work
RUN git config --global http.proxy aiproxy.shopee.io:80
