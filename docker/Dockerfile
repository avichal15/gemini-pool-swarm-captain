FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/home/worker \
    PATH="/home/worker/.local/bin:/usr/local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash \
      ca-certificates \
      curl \
      git \
      jq \
      ripgrep \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -s /bin/bash worker \
    && mkdir -p /workspace /home/worker/.local/bin \
    && chown -R worker:worker /workspace /home/worker

USER worker
WORKDIR /workspace

# Official Gemini API CLI installer (provides `gemini-api environments connect`)
RUN curl -fsSL https://raw.githubusercontent.com/google-gemini/gemini-api-cli/main/scripts/install.sh | bash

CMD ["gemini-api", "environments", "connect"]
