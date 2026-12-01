# The Opus reference rig only: libopus, its tools and
# the conformance test vectors, to measure decoders and encoders against.
# Kept apart from the build and test image: libopus is a dependency of no
# crate of the codec and never ships. Pinned by digest. A newer
# compiler than the codec's 1.91: some of the codecs measured here need
# one, which is itself a finding about them.
FROM rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c

# The reference implementation, a release tarball pinned by SHA-256. Built
# with its defaults (floating point, the CPU's vector code where it has
# any), static, with `opus_demo` and `opus_compare`.
ARG OPUS_VERSION=1.5.2
ARG OPUS_SHA256=65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1
RUN set -eu; \
    curl -sSfL -o /tmp/opus.tar.gz \
      "https://github.com/xiph/opus/releases/download/v$OPUS_VERSION/opus-$OPUS_VERSION.tar.gz"; \
    echo "$OPUS_SHA256  /tmp/opus.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/opus-ref/src; \
    tar -xzf /tmp/opus.tar.gz -C /opt/opus-ref/src --strip-components=1; \
    cd /opt/opus-ref/src; \
    ./configure --disable-shared --enable-static --disable-doc --prefix=/opt/opus-ref >/dev/null; \
    make -j"$(nproc)" >/dev/null; \
    make install >/dev/null; \
    install -m 0755 opus_demo opus_compare /opt/opus-ref/bin/ 2>/dev/null \
      || { mkdir -p /opt/opus-ref/bin && install -m 0755 opus_demo opus_compare /opt/opus-ref/bin/; }; \
    rm -f /tmp/opus.tar.gz

# The conformance test vectors: those of RFC 6716, and those of RFC 8251,
# which allow the decoder changes that RFC made. Pinned by SHA-256.
ARG VECTORS_6716_SHA256=94ac78ca4f74c4e43bc9fe4ec1ad0aa36f38ab90f45b0727c40dd1e96096e767
ARG VECTORS_8251_SHA256=6b26a22f9ba87b2b836906a9bb7afec5f8e54d49553b1200382520ee6fedfa55
RUN set -eu; \
    mkdir -p /opt/opus-ref/vectors/rfc6716 /opt/opus-ref/vectors/rfc8251; \
    curl -sSfL -o /tmp/v1.tar.gz https://opus-codec.org/static/testvectors/opus_testvectors.tar.gz; \
    echo "$VECTORS_6716_SHA256  /tmp/v1.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/v1.tar.gz -C /opt/opus-ref/vectors/rfc6716 --strip-components=1; \
    curl -sSfL -o /tmp/v2.tar.gz https://opus-codec.org/static/testvectors/opus_testvectors-rfc8251.tar.gz; \
    echo "$VECTORS_8251_SHA256  /tmp/v2.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/v2.tar.gz -C /opt/opus-ref/vectors/rfc8251 --strip-components=1; \
    rm -f /tmp/v1.tar.gz /tmp/v2.tar.gz

# A small timing program on the reference library, for the speed baseline.
COPY opus-ref/ref_bench.c /opt/opus-ref/ref_bench.c
RUN cc -O2 -o /opt/opus-ref/bin/ref_bench /opt/opus-ref/ref_bench.c \
      -I/opt/opus-ref/include/opus /opt/opus-ref/lib/libopus.a -lm

# Makes fixtures for our own codec's tests with the reference library's
# internals, such as its range coder (`ec_fixture`).
COPY opus-ref/ec_fixture.c /opt/opus-ref/ec_fixture.c
RUN cc -O2 -DHAVE_CONFIG_H -o /opt/opus-ref/bin/ec_fixture /opt/opus-ref/ec_fixture.c \
      -I/opt/opus-ref/src -I/opt/opus-ref/src/celt -I/opt/opus-ref/src/include \
      /opt/opus-ref/lib/libopus.a -lm

COPY opus-ref/packet_fixture.c /opt/opus-ref/packet_fixture.c
RUN cc -O2 -o /opt/opus-ref/bin/packet_fixture /opt/opus-ref/packet_fixture.c \
      -I/opt/opus-ref/include/opus /opt/opus-ref/lib/libopus.a -lm

# Speech-like signals coded by the reference library forced to SILK, with
# what its decoder makes of each packet, for our SILK decoder's tests.
COPY opus-ref/silk_fixture.c /opt/opus-ref/silk_fixture.c
RUN cc -O2 -o /opt/opus-ref/bin/silk_fixture /opt/opus-ref/silk_fixture.c \
      -I/opt/opus-ref/include/opus /opt/opus-ref/lib/libopus.a -lm

# The same for every mode, with the decoded samples themselves: CELT's
# output is not fixed to the bit, so a test compares within rounding.
COPY opus-ref/opus_fixture.c /opt/opus-ref/opus_fixture.c
RUN cc -O2 -o /opt/opus-ref/bin/opus_fixture /opt/opus-ref/opus_fixture.c \
      -I/opt/opus-ref/include/opus /opt/opus-ref/lib/libopus.a -lm

# linux-perf shows where a codec's time goes (`./run opus-profile`); it
# needs the PERFMON capability, which only that command grants.
RUN apt-get update \
    && apt-get install -y --no-install-recommends linux-perf \
    && rm -rf /var/lib/apt/lists/*

ENV OPUS_REF=/opt/opus-ref
WORKDIR /work

# Another implementation of G.722, to make fixtures for our own:
# ffmpeg from the image's distribution, used as a program here only. No
# crate of the codec depends on it and it never ships. Its version is
# written beside the fixtures it made.
RUN set -eu; \
    apt-get update -qq; \
    apt-get install -y -qq --no-install-recommends ffmpeg >/dev/null; \
    rm -rf /var/lib/apt/lists/*
