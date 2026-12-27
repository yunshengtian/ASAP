# ASAP (ICRA 2024): RedMax simulation, sequence planners and pretrained part generator, headless on CPU.
#
# Build:   docker build -t asap .
#          (compile jobs: --build-arg JOBS=3)
#
# Demo (no GPU, no display; about 5 minutes; result line "[demo] RESULT: PASS"):
#          docker run --rm asap
#   1. simulation test of the README (box_stack);
#   2. beam assembly: planning, then result generation with rendered GIFs (Xvfb + software OpenGL);
#   3. the same assembly planned with the authors' pretrained network (downloaded once, 20 MB).
#   Keep the outputs:  docker run --rm -e OUT_DIR=/out -v <writable dir>:/out asap
#
# Benchmark (Table I of the paper, 19 assemblies, hours): see docker/demo/benchmark.sh
#          docker run --rm --cpus=3 -v <data>/test_assembly:/asap/assets/test_assembly -v <out>:/out \
#              asap bash docker/demo/benchmark.sh
FROM python:3.8-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates ffmpeg \
        libgl1-mesa-dev libglu1-mesa-dev libgl1-mesa-dri \
        libx11-dev libxi-dev libxrandr-dev libxxf86vm-dev libxinerama-dev libxcursor-dev \
        xvfb xauth \
    && rm -rf /var/lib/apt/lists/*

# Versions of environment.yml (only the packages that the code imports); CPU builds of torch.
RUN pip install --retries 10 "pip<24.1" "setuptools==58.0.4" "wheel==0.37.0" \
    && pip install --retries 10 torch==1.13.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu \
    && pip install --retries 10 \
        numpy==1.21.4 scipy==1.7.3 networkx==2.6.3 matplotlib==3.5.1 pillow==8.4.0 pyglet==1.5.23 \
        rtree==0.9.7 python-fcl==0.6.1 scikit-learn==1.0.2 seaborn==0.12.2 sortedcontainers==2.4.0 \
        tqdm==4.62.3 trimesh==3.10.8 ikpy==3.3.4 pyquaternion==0.9.9 torch-geometric==2.2.0 \
    && pip install --retries 10 torch_scatter==2.1.0+pt113cpu torch_sparse==0.6.16+pt113cpu \
        -f https://data.pyg.org/whl/torch-1.13.1+cpu.html

# The simulator first, so that changes in the scripts do not compile it again.
COPY simulation /asap/simulation
WORKDIR /asap/simulation

# simulation/setup.py asks for 8 parallel compile jobs; the number is changed in the image only.
ARG JOBS=3
RUN sed -i "s/'-j8'/'-j${JOBS}'/" setup.py \
    && python setup.py install \
    && rm -rf build

COPY . /asap
WORKDIR /asap
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl LIBGL_ALWAYS_SOFTWARE=1

# The planner stores signed distance fields beside the meshes and the network weights beside its code.
RUN useradd --create-home --uid 1000 asap \
    && mkdir -p assets/test_assembly logs \
    && chown -R asap:asap assets logs plan_sequence/generator/network
USER asap

CMD ["bash", "docker/demo/run_demo.sh"]
