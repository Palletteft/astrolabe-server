FROM harbor.shopeemobile.com/machine-translation/seallm/llama-factory-20250116:latest 

USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/*

RUN pip install -U shopee-ais -i https://pypi.garenanow.com/simple/
RUN pip install blake3 boto3 requests pyyaml tensorboard && pip install git+https://oauth2:kk5nNsnN2vPEVE1Ks63X@git.garena.com/shopee/llm/engineering/datasets.git@341d9e974f78bf3aa1f2820f863449dd644d6ac5

ENV DISABLE_VERSION_CHECK=1

RUN curl -sSf https://rclone.org/install.sh | bash

COPY scripts/train-llama-factory.sh /home/work/train-llama-factory.sh
COPY scripts/train-llama-factory.py /home/work/train-llama-factory.py
COPY scripts/ds_z3_config.json /home/work/ds_z3_config.json