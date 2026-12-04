/* Times the reference library (libopus) on one stream, for the Opus
 * reference rig. Not part of the codec.
 *
 *   ref_bench decode FILE.bit RATE CHANNELS ROUNDS
 *   ref_bench encode FILE.pcm RATE CHANNELS BITRATE ROUNDS OUT.bit
 *   ref_bench streams FILE.bit FILE.pcm RATE BITRATE COUNT ROUNDS
 *
 * FILE.bit is in opus_demo's format: for each packet a 4-byte big-endian
 * length, a 4-byte big-endian final range, then the packet. FILE.pcm is
 * 16-bit little-endian samples. `encode` uses 20 ms frames, the VoIP
 * application and the library's defaults otherwise, and writes OUT.bit in
 * the same format. Prints one line:
 *
 *   frames=N ns_per_frame=X
 *
 * where a frame is one packet decoded, or one 20 ms frame encoded, and the
 * time is the best of ROUNDS passes over the whole stream.
 *
 * `streams` holds COUNT pairs of a decoder and an encoder, mono at RATE,
 * as a server holds one pair for each call. In each round every pair in
 * turn decodes its next packet of FILE.bit and encodes its next 20 ms of
 * FILE.pcm, each pair starting at its own place in both. A first round is
 * not timed. Prints the mean time of one packet decoded and one frame
 * encoded, and the bytes of state of each:
 *
 *   decode_ns=X encode_ns=Y decoder_bytes=A encoder_bytes=B
 */
#include <opus.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static unsigned char *read_file(const char *path, size_t *length) {
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); exit(1); }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    unsigned char *bytes = malloc(size > 0 ? (size_t)size : 1);
    if (fread(bytes, 1, (size_t)size, file) != (size_t)size) { perror(path); exit(1); }
    fclose(file);
    *length = (size_t)size;
    return bytes;
}

static uint32_t be32(const unsigned char *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

static void put_be32(FILE *file, uint32_t value) {
    unsigned char b[4] = {value >> 24, value >> 16, value >> 8, value};
    fwrite(b, 1, 4, file);
}

int main(int argc, char **argv) {
    if (argc >= 6 && strcmp(argv[1], "decode") == 0) {
        size_t length;
        unsigned char *bytes = read_file(argv[2], &length);
        int rate = atoi(argv[3]), channels = atoi(argv[4]), rounds = atoi(argv[5]);
        opus_int16 *pcm = malloc(sizeof(opus_int16) * 5760 * 2);
        uint64_t best = UINT64_MAX;
        long frames = 0;
        for (int round = 0; round < rounds; round++) {
            int error;
            OpusDecoder *decoder = opus_decoder_create(rate, channels, &error);
            if (error != OPUS_OK) { fprintf(stderr, "decoder: %s\n", opus_strerror(error)); return 1; }
            frames = 0;
            uint64_t start = now_ns();
            size_t at = 0;
            while (at + 8 <= length) {
                uint32_t size = be32(bytes + at);
                at += 8;
                if (at + size > length) break;
                opus_decode(decoder, size ? bytes + at : NULL, (opus_int32)size, pcm, 5760, 0);
                at += size;
                frames++;
            }
            uint64_t took = now_ns() - start;
            if (took < best) best = took;
            opus_decoder_destroy(decoder);
        }
        printf("frames=%ld ns_per_frame=%llu\n", frames,
               (unsigned long long)(frames ? best / (uint64_t)frames : 0));
        return 0;
    }
    if (argc >= 8 && strcmp(argv[1], "encode") == 0) {
        size_t length;
        unsigned char *bytes = read_file(argv[2], &length);
        int rate = atoi(argv[3]), channels = atoi(argv[4]), bitrate = atoi(argv[5]);
        int rounds = atoi(argv[6]);
        /* An eighth argument gives the packet's milliseconds; 20 without. */
        int frame = rate / 1000 * (argc >= 9 ? atoi(argv[8]) : 20);
        size_t frame_bytes = (size_t)frame * (size_t)channels * 2;
        unsigned char packet[1500];
        uint64_t best = UINT64_MAX;
        long frames = 0;
        for (int round = 0; round < rounds; round++) {
            int error;
            OpusEncoder *encoder =
                opus_encoder_create(rate, channels, OPUS_APPLICATION_VOIP, &error);
            if (error != OPUS_OK) { fprintf(stderr, "encoder: %s\n", opus_strerror(error)); return 1; }
            opus_encoder_ctl(encoder, OPUS_SET_BITRATE(bitrate));
            /* A ninth argument of 1 lets the encoder leave pauses unsent. */
            if (argc >= 10 && atoi(argv[9])) opus_encoder_ctl(encoder, OPUS_SET_DTX(1));
            FILE *out = round == 0 ? fopen(argv[7], "wb") : NULL;
            frames = 0;
            uint64_t spent = 0;
            for (size_t at = 0; at + frame_bytes <= length; at += frame_bytes) {
                uint64_t start = now_ns();
                opus_int32 size = opus_encode(encoder, (const opus_int16 *)(bytes + at), frame,
                                              packet, sizeof packet);
                spent += now_ns() - start;
                if (size < 0) { fprintf(stderr, "encode: %s\n", opus_strerror(size)); return 1; }
                if (out) {
                    opus_uint32 range;
                    opus_encoder_ctl(encoder, OPUS_GET_FINAL_RANGE(&range));
                    put_be32(out, (uint32_t)size);
                    put_be32(out, range);
                    fwrite(packet, 1, (size_t)size, out);
                }
                frames++;
            }
            if (out) fclose(out);
            if (spent < best) best = spent;
            opus_encoder_destroy(encoder);
        }
        printf("frames=%ld ns_per_frame=%llu\n", frames,
               (unsigned long long)(frames ? best / (uint64_t)frames : 0));
        return 0;
    }
    if (argc >= 8 && strcmp(argv[1], "streams") == 0) {
        size_t bit_length, pcm_length;
        unsigned char *bits = read_file(argv[2], &bit_length);
        unsigned char *pcm_bytes = read_file(argv[3], &pcm_length);
        int rate = atoi(argv[4]), bitrate = atoi(argv[5]);
        long count = atol(argv[6]), rounds = atol(argv[7]);
        /* Where each packet starts, and its length. */
        long packets = 0;
        for (size_t at = 0; at + 8 <= bit_length; packets++) {
            uint32_t size = be32(bits + at);
            if (at + 8 + size > bit_length) break;
            at += 8 + size;
        }
        const unsigned char **packet = malloc(sizeof *packet * (size_t)packets);
        opus_int32 *length = malloc(sizeof *length * (size_t)packets);
        for (long index = 0, at = 0; index < packets; index++) {
            length[index] = (opus_int32)be32(bits + at);
            packet[index] = bits + at + 8;
            at += 8 + length[index];
        }
        int frame = rate / 50;
        long frames = (long)(pcm_length / 2 / (size_t)frame);
        if (packets == 0 || frames == 0 || count < 1) { fprintf(stderr, "streams: no input\n"); return 1; }
        const opus_int16 *samples = (const opus_int16 *)pcm_bytes;
        OpusDecoder **decoders = malloc(sizeof *decoders * (size_t)count);
        OpusEncoder **encoders = malloc(sizeof *encoders * (size_t)count);
        long *start = malloc(sizeof *start * (size_t)count);
        for (long stream = 0; stream < count; stream++) {
            int error;
            decoders[stream] = opus_decoder_create(rate, 1, &error);
            if (error != OPUS_OK) { fprintf(stderr, "decoder: %s\n", opus_strerror(error)); return 1; }
            encoders[stream] = opus_encoder_create(rate, 1, OPUS_APPLICATION_VOIP, &error);
            if (error != OPUS_OK) { fprintf(stderr, "encoder: %s\n", opus_strerror(error)); return 1; }
            opus_encoder_ctl(encoders[stream], OPUS_SET_BITRATE(bitrate));
            start[stream] = stream * packets / count;
        }
        static opus_int16 out[5760];
        unsigned char coded[1500];
        uint64_t decode_ns = 0, encode_ns = 0;
        for (long round = 0; round <= rounds; round++) {
            for (long stream = 0; stream < count; stream++) {
                long at = start[stream] + round;
                long p = at % packets, f = at % frames;
                uint64_t t0 = now_ns();
                opus_decode(decoders[stream], length[p] ? packet[p] : NULL, length[p], out, 5760, 0);
                uint64_t t1 = now_ns();
                opus_encode(encoders[stream], samples + (size_t)f * (size_t)frame, frame, coded,
                            sizeof coded);
                uint64_t t2 = now_ns();
                if (round > 0) {
                    decode_ns += t1 - t0;
                    encode_ns += t2 - t1;
                }
            }
        }
        uint64_t calls = (uint64_t)count * (uint64_t)(rounds > 0 ? rounds : 1);
        printf("decode_ns=%llu encode_ns=%llu decoder_bytes=%d encoder_bytes=%d\n",
               (unsigned long long)(decode_ns / calls), (unsigned long long)(encode_ns / calls),
               opus_decoder_get_size(1), opus_encoder_get_size(1));
        for (long stream = 0; stream < count; stream++) {
            opus_decoder_destroy(decoders[stream]);
            opus_encoder_destroy(encoders[stream]);
        }
        return 0;
    }
    fprintf(stderr, "usage: ref_bench decode FILE.bit RATE CHANNELS ROUNDS\n"
                    "       ref_bench encode FILE.pcm RATE CHANNELS BITRATE ROUNDS OUT.bit\n"
                    "       ref_bench streams FILE.bit FILE.pcm RATE BITRATE COUNT ROUNDS\n");
    return 2;
}
