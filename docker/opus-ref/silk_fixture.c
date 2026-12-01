/* Makes a fixture for our SILK decoder's tests with the reference library.
 * Not part of the codec; built and run in the rig's image
 * only:
 *
 *   silk_fixture RATE MS BITRATE FEC SEED SECONDS [OUT [LOSS [DTX [pcm]]]]
 *       > fixture.txt
 *
 * A speech-like signal of our own making (a pulse train with a wandering
 * pitch through moving resonances, noise bursts and pauses) is coded by
 * libopus, forced to SILK alone at RATE (8000, 12000 or 16000) in packets
 * of MS (10, 20, 40 or 60), and decoded by libopus at OUT (8000 to 48000;
 * RATE if not given). RATE 0 splices three streams, at 16, 8 and 12 kHz,
 * each with its own encoder and signal, in turns of half a second, read
 * by the one decoder: a stream that changes its rate, which libopus's
 * encoder alone only does with a CELT frame. FEC 1 turns on the low-rate copies
 * (LBRR). LOSS is the share of packets, in percent, that the decoder
 * does not get and conceals; a negative LOSS is that share too, and the
 * decoder then asks the packet after a lost one for its low-rate copy
 * (such a line starts with "+" in place of "-"; it is still concealed if
 * the next packet is lost too). DTX 1 lets the encoder stop sending in
 * pauses. The first line names the fixture, "silk RATE MS BITRATE FEC
 * OUT"; then one line for each packet:
 *
 *   HEX FINAL_RANGE SAMPLES FNV
 *
 * with "-" for HEX where the packet was lost. A packet of one byte is one
 * the encoder did not fill, in a pause.
 *
 * where FNV is the 64-bit FNV-1a checksum of the decoded samples as
 * little-endian bytes. With "pcm" the samples follow, for finding a
 * difference by hand.
 */
#include <math.h>
#include <opus.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FORCE_MODE_REQUEST 11002 /* the library's private control */
#define MODE_SILK_ONLY 1000

static unsigned long long state;
static double uniform(void) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(state >> 11) / 9007199254740992.0;
}

/* A two-pole resonance. */
typedef struct { double y1, y2; } Pole;
static double resonate(Pole *p, double x, double hz, double width, double rate) {
    double r = exp(-M_PI * width / rate);
    double c = 2.0 * r * cos(2.0 * M_PI * hz / rate);
    double y = x + c * p->y1 - r * r * p->y2;
    p->y2 = p->y1;
    p->y1 = y;
    return y * (1.0 - r);
}

static int long_pauses;

/* The signal: its state, and one frame of it. */
typedef struct {
    Pole f1, f2, f3, hiss;
    double phase, pitch, f1hz, f2hz, level, target, f1to, f2to, pitchto;
    int kind, left; /* 0 pause, 1 voiced, 2 unvoiced */
} Voice;

static void speak(Voice *v, opus_int16 *pcm, int frame, int rate) {
    for (int i = 0; i < frame; i++) {
        if (v->left == 0) {
            double pick = uniform();
            v->kind = pick < 0.2 ? 0 : pick < 0.75 ? 1 : 2;
            v->left = (int)(rate * (0.06 + 0.3 * uniform()));
            /* Pauses long enough for an encoder to stop sending in. */
            if (long_pauses && v->kind == 0) v->left = (int)(rate * (0.5 + uniform()));
            v->target = v->kind == 0 ? 0 : 2000 + 12000 * uniform();
            v->f1to = 300 + 600 * uniform();
            v->f2to = 900 + 1500 * uniform();
            v->pitchto = 85 + 170 * uniform();
        }
        v->left--;
        v->level += (v->target - v->level) * 0.002;
        v->f1hz += (v->f1to - v->f1hz) * 0.001;
        v->f2hz += (v->f2to - v->f2hz) * 0.001;
        v->pitch += (v->pitchto - v->pitch) * 0.0005;
        double x = 0;
        if (v->kind == 2) {
            x = resonate(&v->hiss, uniform() - 0.5, 0.3 * rate, 0.12 * rate, rate) * 6;
        } else {
            v->phase += v->pitch / rate;
            double pulse = 0;
            if (v->phase >= 1) { v->phase -= 1; pulse = 1; }
            pulse += 0.02 * (uniform() - 0.5);
            x = resonate(&v->f1, pulse, v->f1hz, 80, rate) * 30
              + resonate(&v->f2, pulse, v->f2hz, 110, rate) * 18
              + resonate(&v->f3, pulse, 0.3 * rate, 200, rate) * 6;
        }
        double sample = x * v->level;
        if (sample > 32767) sample = 32767;
        if (sample < -32768) sample = -32768;
        pcm[i] = (opus_int16)lrint(sample);
    }
}

static OpusEncoder *encoder(int rate, int bitrate, int fec) {
    int error;
    int bandwidth = rate == 8000 ? OPUS_BANDWIDTH_NARROWBAND
                  : rate == 12000 ? OPUS_BANDWIDTH_MEDIUMBAND : OPUS_BANDWIDTH_WIDEBAND;
    OpusEncoder *enc = opus_encoder_create(rate, 1, OPUS_APPLICATION_VOIP, &error);
    if (error) exit(3);
    opus_encoder_ctl(enc, OPUS_SET_BITRATE(bitrate));
    opus_encoder_ctl(enc, OPUS_SET_BANDWIDTH(bandwidth));
    opus_encoder_ctl(enc, OPUS_SET_MAX_BANDWIDTH(bandwidth));
    opus_encoder_ctl(enc, FORCE_MODE_REQUEST, MODE_SILK_ONLY);
    opus_encoder_ctl(enc, OPUS_SET_INBAND_FEC(fec));
    opus_encoder_ctl(enc, OPUS_SET_PACKET_LOSS_PERC(fec ? 25 : 0));
    return enc;
}

/* One line of the fixture: MARK in place of the packet's bytes if given. */
static void line(const char *mark, const unsigned char *packet, int length,
                 opus_uint32 range, const opus_int16 *out, int samples, int dump) {
    unsigned long long fnv = 14695981039346656037ULL;
    for (int i = 0; i < samples; i++) {
        fnv = (fnv ^ (unsigned char)(out[i] & 0xff)) * 1099511628211ULL;
        fnv = (fnv ^ (unsigned char)((out[i] >> 8) & 0xff)) * 1099511628211ULL;
    }
    if (mark) printf("%s", mark);
    else for (int i = 0; i < length; i++) printf("%02x", packet[i]);
    printf(" %u %d %llu", range, samples, fnv);
    if (dump) for (int i = 0; i < samples; i++) printf(" %d", out[i]);
    printf("\n");
}

int main(int argc, char **argv) {
    if (argc < 7) return 2;
    int named = atoi(argv[1]), ms = atoi(argv[2]), bitrate = atoi(argv[3]);
    int fec = atoi(argv[4]);
    state = strtoull(argv[5], NULL, 10);
    int seconds = atoi(argv[6]);
    int out_rate = argc > 7 ? atoi(argv[7]) : named;
    int loss = argc > 8 ? atoi(argv[8]) : 0;
    int recover = loss < 0, waiting = 0;
    if (recover) loss = -loss;
    int dtx = argc > 9 ? atoi(argv[9]) : 0;
    int dump = argc > 10 && !strcmp(argv[10], "pcm");
    long_pauses = dtx;
    /* One stream, or three taking turns of half a second: each its own
     * encoder and its own signal, all read by the one decoder. */
    static const int turns[3] = {16000, 8000, 12000};
    int streams = named ? 1 : 3;
    OpusEncoder *enc[3];
    Voice voice[3];
    memset(voice, 0, sizeof voice);
    for (int k = 0; k < streams; k++) {
        enc[k] = encoder(named ? named : turns[k], bitrate, fec);
        opus_encoder_ctl(enc[k], OPUS_SET_DTX(dtx));
        voice[k].pitch = voice[k].pitchto = 120;
        voice[k].f1hz = voice[k].f1to = 600;
        voice[k].f2hz = voice[k].f2to = 1300;
    }
    int error;
    OpusDecoder *dec = opus_decoder_create(out_rate, 1, &error);
    if (error) return 3;
    printf("silk %d %d %d %d %d\n", named, ms, bitrate, fec, out_rate);

    int out_frame = out_rate / 1000 * ms;
    opus_int16 *pcm = malloc(sizeof(opus_int16) * 16 * ms);
    opus_int16 *out = malloc(sizeof(opus_int16) * out_frame);
    unsigned char packet[1500];
    for (int n = 0; n < seconds * 1000 / ms; n++) {
        int k = named ? 0 : (n / (500 / ms)) % 3;
        int rate = named ? named : turns[k];
        int frame = rate / 1000 * ms;
        speak(&voice[k], pcm, frame, rate);
        int length = opus_encode(enc[k], pcm, frame, packet, sizeof packet);
        if (length < 0) return 4;
        opus_uint32 enc_range, dec_range;
        opus_encoder_ctl(enc[k], OPUS_GET_FINAL_RANGE(&enc_range));
        /* The first packets always arrive: there is nothing to conceal
         * from before them. */
        int lost = n > 4 && uniform() * 100 < loss;
        if (waiting) {
            /* The packet before was lost: its sound comes from this
             * packet's copy, or is concealed if this one is lost too. */
            int samples = lost ? opus_decode(dec, NULL, 0, out, out_frame, 0)
                               : opus_decode(dec, packet, length, out, out_frame, 1);
            if (samples < 0) return 5;
            opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&dec_range));
            line(lost ? "-" : "+", NULL, 0, dec_range, out, samples, dump);
            waiting = 0;
        }
        if (lost && recover) {
            waiting = 1;
            continue;
        }
        int samples = opus_decode(dec, lost ? NULL : packet, lost ? 0 : length, out, out_frame, 0);
        if (samples < 0) return 5;
        opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&dec_range));
        if (!lost && length > 1 && enc_range != dec_range) return 6;
        line(lost ? "-" : NULL, packet, length, dec_range, out, samples, dump);
    }
    return 0;
}
