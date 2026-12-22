# chonk.cpp (llama.cpp + MoE expert-cache patch stack), built from source. Context: chonk.cpp/
ARG CUDA_VERSION=13.0.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
ARG CUDA_ARCHS=120a-real
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates cmake git ninja-build \
 && rm -rf /var/lib/apt/lists/*
COPY . /chonk
WORKDIR /chonk
# fetches llama.cpp at the pinned base SHA, applies the --v2.0 patch stack
RUN bash scripts/build_linux_cuda.sh --v2.0 --cuda-archs "$CUDA_ARCHS" --bundle-cuda-libs

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /chonk/llama_src/build/bin /app
ENTRYPOINT ["/app/llama-server"]
