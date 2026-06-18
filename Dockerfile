FROM python:3.11-bookworm

LABEL Description="Conda-free python environment for PhD manuscript"
ENV SHELL=/bin/bash

# Install system dependencies
RUN apt-get update -y --quiet --fix-missing && \
    apt-get dist-upgrade -y --quiet --fix-missing && \
    apt-cache policy autconf && \ 
    apt-get install -y --quiet \
    apt-utils \
    autoconf \
    automake \
    build-essential \
    cmake \
    curl \
    ffmpeg \
    g++ \
    gcc  \
    gfortran \
    git \
    git-lfs \
    libatlas-base-dev \
    libblas-dev \
    liblapack-dev \
    libcfitsio-dev \
    libfftw3-bin \
    libfftw3-dev \
    libgl1-mesa-glx \
    libgsl-dev \
    libhealpix-cxx-dev \
    libtool \
    libtool-bin \
    libtool-doc \
    locales \
    locate \
    make \
    openmpi-bin \
    libopenmpi-dev \
    pkg-config \
    protobuf-compiler \
    psfex=3.21.1-1 \
    source-extractor=2.25.0+ds-3 \
    weightwatcher=1.12+dfsg-3 \
    vim \
    xterm && \
    apt-get clean -y && \
    apt-get autoremove --purge --quiet -y && \
    rm -rf /var/lib/apt/lists/* /var/tmp/*

# Install python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    astropy==5.2 \
    camb==1.6.5 \
    classy==3.3.4.0 \
    fast-pt==4.0.0 \
    jax[cuda12]==0.6.2 \
    jaxpm==0.1.6 \
    jupyter==1.1.1 \
    matplotlib==3.8.4 \
    numba==0.58.1 \
    numpy==1.26.4 \
    numpydoc==1.2  \
    pandas==2.2  \
    pytest==8.3.3 \
    pytest-cov==5.0.0 \
    pytest-pycodestyle==2.4.1 \
    pytest-pydocstyle==2.4.0 \
    scipy==1.16.3 \
    seaborn==0.13.2 \
    shear_psf_leakage==0.2.1 \
    snakemake==8.30 \
    tqdm==4.66.2 \
    treecorr==5.1.1 

RUN pip install --no-cache-dir \
    "sp_validation @ git+https://github.com/CosmoStat/sp_validation.git@develop"
