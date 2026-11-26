FROM debian:trixie-slim

# Variante de PyTorch (se puede cambiar desde el compose con build.args):
#   cu128 -> NVIDIA RTX 20xx/30xx/40xx/50xx (sm_75 a sm_120, driver NVIDIA >= 570)
#   cu118 -> NVIDIA más viejas (GTX 10xx/16xx) o drivers < 570
#   cpu   -> sin GPU NVIDIA
ARG RVC_DEVICE=cu128
ARG TORCH_VERSION=2.7.1
ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.13.10
ARG HF_HUB_VERSION=2.5.0

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    GRADIO_ANALYTICS_ENABLED=False \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Paquetes del sistema (los que pide el README para Linux)
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
        libsndfile1 \
        libportaudio2 \
        unzip \
 && rm -rf /var/lib/apt/lists/*

# uv + Python 3.12 (Debian slim no trae 3.12: bookworm tiene 3.11 y trixie 3.13,
# y numpy<2, que exige el proyecto, no tiene wheels para 3.13)
RUN set -eux; \
    UV_TGZ="uv-$(uname -m)-unknown-linux-gnu.tar.gz"; \
    curl -fsSLo "/tmp/${UV_TGZ}" "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${UV_TGZ}"; \
    curl -fsSLo "/tmp/${UV_TGZ}.sha256" "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${UV_TGZ}.sha256"; \
    cd /tmp && sha256sum -c "${UV_TGZ}.sha256"; \
    tar -xzf "/tmp/${UV_TGZ}" -C /usr/local/bin --strip-components=1; \
    rm -f "/tmp/${UV_TGZ}" "/tmp/${UV_TGZ}.sha256"; \
    uv python install "${PYTHON_VERSION}"; \
    uv venv /opt/venv --python "${PYTHON_VERSION}"; \
    uv cache clean

# Modelos base de RVC (rutas exactas del README). No dependen del código, por eso
# van antes del COPY: al actualizar el fork no se vuelven a descargar.
# Ojo: con huggingface_hub 2.x hay que repetir --include por cada patrón.
RUN set -eux; \
    mkdir -p /app && cd /app; \
    export HF_HOME=/tmp/hf; \
    HF="uvx --from huggingface_hub==${HF_HUB_VERSION} hf download lj1995/VoiceConversionWebUI --revision main"; \
    $HF --include "hubert_base/*" --include "pretrained/*" --include "pretrained_v2/*" --local-dir assets; \
    $HF rmvpe.pt --local-dir assets/rmvpe; \
    $HF mute.zip --local-dir /tmp/rvc-models; \
    unzip -q /tmp/rvc-models/mute.zip -d logs; \
    rm -rf /tmp/rvc-models /tmp/hf assets/.cache assets/rmvpe/.cache; \
    uv cache clean

# Modelos pymss/MSST (separación voz/instrumental, de-reverb, karaoke)
RUN set -eux; \
    cd /app; \
    export HF_HOME=/tmp/hf; \
    uvx --from huggingface_hub==${HF_HUB_VERSION} hf download lj1995/VoiceConversionWebUI --revision main \
        --include "pymss_weights/*" --local-dir assets; \
    rm -rf /tmp/hf assets/.cache; \
    uv cache clean

WORKDIR /app

COPY . /app/

# Dependencias Python según los requirements del repo.
#  - Se ignoran los mirrors chinos de los requirements: se usa PyPI + download.pytorch.org.
#  - Se ignoran las líneas nvidia-*: en Linux torch ya trae sus propias libs CUDA, y el
#    cuDNN 8.9.5.29 que fija requirments_cu118 solo existe para Windows (rompe en Linux).
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eux; \
    case "${RVC_DEVICE}" in \
        cpu)   REQ=requirments_cpu_py312.txt ;; \
        cu118) REQ=requirments_cu118_py312.txt ;; \
        cu128) REQ=requirments_cu128_py312.txt ;; \
        *) echo "RVC_DEVICE invalido: '${RVC_DEVICE}' (usar cpu, cu118 o cu128)" >&2; exit 1 ;; \
    esac; \
    grep -vE '^[[:space:]]*(--index-url|--extra-index-url|nvidia-)' "${REQ}" > /tmp/requirements.txt; \
    if [ "${RVC_DEVICE}" = "cpu" ]; then \
        uv pip install -r /tmp/requirements.txt \
            --index-url https://pypi.org/simple \
            --extra-index-url https://download.pytorch.org/whl/cpu \
            --index-strategy unsafe-best-match; \
    else \
        printf 'torch==%s+%s\ntorchaudio==%s+%s\n' \
            "${TORCH_VERSION}" "${RVC_DEVICE}" "${TORCH_VERSION}" "${RVC_DEVICE}" > /tmp/torch.txt; \
        uv pip install -r /tmp/torch.txt \
            --index-url "https://download.pytorch.org/whl/${RVC_DEVICE}" \
            --extra-index-url https://pypi.org/simple \
            --index-strategy unsafe-best-match; \
        uv pip install -r /tmp/requirements.txt -c /tmp/torch.txt \
            --index-url https://pypi.org/simple; \
    fi; \
    rm -f /tmp/requirements.txt /tmp/torch.txt; \
    python -c "import torch, torchaudio, gradio, faiss, librosa, parselmouth, torchfcpe, transformers, av, soundfile, sklearn, ffmpeg; print('torch', torch.__version__, 'cuda', torch.version.cuda)"; \
    ffmpeg -hide_banner -version | head -n 1

# El webui lanza el entrenamiento como "python train/xxx.py". Sin esto, Python antepone
# /app/train al sys.path, "import train" agarra train/train.py y el entrenamiento falla
# (No module named 'infer' / circular import). En Windows lo resuelve el runtime embebido.
ENV PYTHONPATH=/app \
    PYTHONSAFEPATH=1
