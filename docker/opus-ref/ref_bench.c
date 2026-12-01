/* Times the reference library (libopus) on one stream, for the Opus
 * reference rig. Not part of the codec.
 *
 *   ref_bench decode FILE.bit RATE CHANNELS ROUNDS
 *   ref_bench encode FILE.pcm RATE CHANNELS BITRATE ROUNDS OUT.bit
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
    fprintf(stderr, "usage: ref_bench decode FILE.bit RATE CHANNELS ROUNDS\n"
                    "       ref_bench encode FILE.pcm RATE CHANNELS BITRATE ROUNDS OUT.bit\n");
    return 2;
}
