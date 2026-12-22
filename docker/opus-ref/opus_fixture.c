/* Makes a fixture for our Opus decoder's tests with the reference library,
 * for the modes whose output is not fixed to the bit.
 * Not part of the codec; built and run in the rig's image only:
 *
 *   opus_fixture MODE BAND CHANNELS MS BITRATE SEED SECONDS OUT [LOSS
 *       [OUTS [FLIP [OPPOSED [GAP]]]]] > fixture.txt
 *
 * A speech-like signal of our own making at 48 kHz, one or two CHANNELS,
 * is coded by libopus forced to MODE (silk, hybrid, celt, or mix: each in
 * turn, 0.4 s at a time) with the audio band BAND (nb, mb, wb, swb, fb,
 * or turn: nb, mb and wb in turn, 0.4 s at a time) in
 * frames of MS (2.5, 5, 10, 20, 40, 60), and decoded by libopus to one
 * channel at OUT (8000 to 48000). LOSS is the share of packets, in
 * percent, the decoder does not get. OUTS 2 has libopus decode to two
 * channels, the samples then left and right in turn, and the first line
 * ends with " 2". FLIP 1 has the encoder code one channel and two in
 * turn, 0.4 s at a time. OPPOSED 1 has the right channel be the left turned
 * upside down, with a little of its own, so that the encoder codes bands
 * as one shape with the second channel inverted. GAP N loses N packets at
 * a time, which the decoder conceals in one call; the last of them makes
 * the one line. The first line names the fixture; then one line for each packet:
 *
 *   HEX FINAL_RANGE SAMPLES PCM
 *
 * with "-" for HEX where the packet was lost, and PCM the decoded samples
 * as four hex digits each.
 */
#include <math.h>
#include <opus.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FORCE_MODE_REQUEST 11002 /* the library's private control */

static unsigned long long state;
static double uniform(void) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(state >> 11) / 9007199254740992.0;
}

typedef struct { double y1, y2; } Pole;
static double resonate(Pole *p, double x, double hz, double width, double rate) {
    double r = exp(-M_PI * width / rate);
    double c = 2.0 * r * cos(2.0 * M_PI * hz / rate);
    double y = x + c * p->y1 - r * r * p->y2;
    p->y2 = p->y1;
    p->y1 = y;
    return y * (1.0 - r);
}

typedef struct {
    Pole f1, f2, f3, hiss;
    double phase, pitch, f1hz, f2hz, level, target, f1to, f2to, pitchto;
    int kind, left;
} Voice;

static double speak(Voice *v, int rate) {
    if (v->left == 0) {
        double pick = uniform();
        v->kind = pick < 0.2 ? 0 : pick < 0.75 ? 1 : 2;
        v->left = (int)(rate * (0.06 + 0.3 * uniform()));
        v->target = v->kind == 0 ? 0 : 2000 + 12000 * uniform();
        v->f1to = 300 + 600 * uniform();
        v->f2to = 900 + 1500 * uniform();
        v->pitchto = 85 + 170 * uniform();
    }
    v->left--;
    v->level += (v->target - v->level) * 0.0004;
    v->f1hz += (v->f1to - v->f1hz) * 0.0002;
    v->f2hz += (v->f2to - v->f2hz) * 0.0002;
    v->pitch += (v->pitchto - v->pitch) * 0.0001;
    double x;
    if (v->kind == 2) {
        x = resonate(&v->hiss, uniform() - 0.5, 5000, 3000, rate) * 6;
    } else {
        v->phase += v->pitch / rate;
        double pulse = 0;
        if (v->phase >= 1) { v->phase -= 1; pulse = 1; }
        pulse += 0.02 * (uniform() - 0.5);
        x = resonate(&v->f1, pulse, v->f1hz, 80, rate) * 120
          + resonate(&v->f2, pulse, v->f2hz, 110, rate) * 70
          + resonate(&v->f3, pulse, 3200, 300, rate) * 30;
    }
    double sample = x * v->level;
    if (sample > 30000) sample = 30000;
    if (sample < -30000) sample = -30000;
    return sample;
}

int main(int argc, char **argv) {
    if (argc < 9) return 2;
    const char *mode_name = argv[1], *band_name = argv[2];
    int channels = atoi(argv[3]);
    double ms = atof(argv[4]);
    int bitrate = atoi(argv[5]);
    state = strtoull(argv[6], NULL, 10);
    int seconds = atoi(argv[7]), out_rate = atoi(argv[8]);
    int loss = argc > 9 ? atoi(argv[9]) : 0;
    /* A negative LOSS: the encoder adds low-rate copies, and the decoder
     * asks the packet after a lost one for its copy; such a line starts
     * with "+". */
    int outs = argc > 10 ? atoi(argv[10]) : 1;
    int flip = argc > 11 ? atoi(argv[11]) : 0;
    int opposed = argc > 12 ? atoi(argv[12]) : 0;
    int gap = argc > 13 ? atoi(argv[13]) : 1, missing = 0;
    int turn_bands = !strcmp(band_name, "turn");
    int recover = loss < 0, waiting = 0;
    if (recover) loss = -loss;
    int mix = !strcmp(mode_name, "mix");
    int mode = !strcmp(mode_name, "silk") ? 1000 : !strcmp(mode_name, "hybrid") ? 1001 : 1002;
    int band = !strcmp(band_name, "nb") ? OPUS_BANDWIDTH_NARROWBAND
             : !strcmp(band_name, "mb") ? OPUS_BANDWIDTH_MEDIUMBAND
             : !strcmp(band_name, "wb") ? OPUS_BANDWIDTH_WIDEBAND
             : !strcmp(band_name, "swb") ? OPUS_BANDWIDTH_SUPERWIDEBAND : OPUS_BANDWIDTH_FULLBAND;
    int frame = (int)(48 * ms + 0.5), out_frame = (int)(out_rate / 1000.0 * ms + 0.5);
    int error;
    OpusEncoder *enc = opus_encoder_create(48000, channels, OPUS_APPLICATION_AUDIO, &error);
    if (error) return 3;
    OpusDecoder *dec = opus_decoder_create(out_rate, outs, &error);
    if (error) return 3;
    opus_encoder_ctl(enc, OPUS_SET_BITRATE(bitrate));
    opus_encoder_ctl(enc, OPUS_SET_BANDWIDTH(band));
    opus_encoder_ctl(enc, OPUS_SET_MAX_BANDWIDTH(band));
    opus_encoder_ctl(enc, OPUS_SET_EXPERT_FRAME_DURATION(
        ms < 3 ? OPUS_FRAMESIZE_2_5_MS : ms < 6 ? OPUS_FRAMESIZE_5_MS : ms < 11 ? OPUS_FRAMESIZE_10_MS
        : ms < 21 ? OPUS_FRAMESIZE_20_MS : ms < 41 ? OPUS_FRAMESIZE_40_MS : OPUS_FRAMESIZE_60_MS));
    if (!mix) opus_encoder_ctl(enc, FORCE_MODE_REQUEST, mode);
    if (recover) {
        opus_encoder_ctl(enc, OPUS_SET_INBAND_FEC(1));
        opus_encoder_ctl(enc, OPUS_SET_PACKET_LOSS_PERC(25));
    }
    printf("opus %s %s %d %s %d %d%s\n", mode_name, band_name, channels, argv[4], bitrate, out_rate,
           outs == 2 ? " 2" : "");

    Voice voice[2];
    memset(voice, 0, sizeof voice);
    for (int k = 0; k < 2; k++) {
        voice[k].pitch = voice[k].pitchto = 120 + 40 * k;
        voice[k].f1hz = voice[k].f1to = 600;
        voice[k].f2hz = voice[k].f2to = 1300;
    }
    opus_int16 *pcm = malloc(sizeof(opus_int16) * frame * channels);
    opus_int16 *out = malloc(sizeof(opus_int16) * out_frame * outs * gap);
    unsigned char packet[1500];
    int packets = (int)(seconds * 1000 / ms);
    for (int n = 0; n < packets; n++) {
        if (mix && n % (int)(400 / ms) == 0) {
            static const int turns[3] = {1000, 1001, 1002};
            static const int bands[3] = {OPUS_BANDWIDTH_WIDEBAND, OPUS_BANDWIDTH_SUPERWIDEBAND,
                                         OPUS_BANDWIDTH_FULLBAND};
            int turn = (n / (int)(400 / ms)) % 3;
            opus_encoder_ctl(enc, FORCE_MODE_REQUEST, turns[turn]);
            opus_encoder_ctl(enc, OPUS_SET_BANDWIDTH(bands[turn]));
            opus_encoder_ctl(enc, OPUS_SET_MAX_BANDWIDTH(bands[turn]));
        }
        if (turn_bands && n % (int)(400 / ms) == 0) {
            int turn = OPUS_BANDWIDTH_NARROWBAND + (n / (int)(400 / ms)) % 3;
            opus_encoder_ctl(enc, OPUS_SET_MAX_BANDWIDTH(turn));
            opus_encoder_ctl(enc, OPUS_SET_BANDWIDTH(turn));
        }
        if (flip && n % (int)(400 / ms) == 0)
            opus_encoder_ctl(enc, OPUS_SET_FORCE_CHANNELS((n / (int)(400 / ms)) % 2 ? 2 : 1));
        for (int i = 0; i < frame; i++) {
            double left = speak(&voice[0], 48000);
            if (channels == 2) {
                double right = speak(&voice[1], 48000);
                double other = opposed ? -0.9 * left + 0.1 * right : 0.3 * left + 0.7 * right;
                if (!opposed) left = 0.7 * left + 0.3 * right;
                pcm[2 * i] = (opus_int16)lrint(left);
                pcm[2 * i + 1] = (opus_int16)lrint(other);
            } else {
                pcm[i] = (opus_int16)lrint(left);
            }
        }
        int length = opus_encode(enc, pcm, frame, packet, sizeof packet);
        if (length < 0) return 4;
        opus_uint32 enc_range, dec_range;
        opus_encoder_ctl(enc, OPUS_GET_FINAL_RANGE(&enc_range));
        int lost = missing > 0 || (n > 4 && uniform() * 100 < loss);
        if (waiting) {
            int samples = lost ? opus_decode(dec, NULL, 0, out, out_frame, 0)
                               : opus_decode(dec, packet, length, out, out_frame, 1);
            if (samples < 0) return 5;
            opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&dec_range));
            printf("%s %u %d ", lost ? "-" : "+", dec_range, samples);
            for (int i = 0; i < samples * outs; i++) printf("%04x", (unsigned)(out[i] & 0xffff));
            printf("\n");
            waiting = 0;
        }
        if (lost && recover) {
            waiting = 1;
            continue;
        }
        if (lost && ++missing < gap) continue;
        int samples = opus_decode(dec, lost ? NULL : packet, lost ? 0 : length, out,
                                  lost ? out_frame * gap : out_frame, 0);
        missing = 0;
        if (samples < 0) return 5;
        opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&dec_range));
        if (!lost && length > 1 && enc_range != dec_range) return 6;
        if (lost) printf("-");
        else for (int i = 0; i < length; i++) printf("%02x", packet[i]);
        printf(" %u %d ", dec_range, samples);
        for (int i = 0; i < samples * outs; i++) printf("%04x", (unsigned)(out[i] & 0xffff));
        printf("\n");
    }
    return 0;
}
