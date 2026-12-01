/* Makes a fixture for our packet parser's tests with the reference
 * library's opus_packet_parse. Not part of the codec;
 * built and run in the rig's image only:
 *
 *   packet_fixture SEED COUNT > packets.txt
 *
 * COUNT packets of made-up bytes, shaped so that many are valid and many
 * break a rule. One line each:
 *
 *   HEX = invalid
 *   HEX = FRAMES SAMPLES_PER_FRAME_AT_48K CHANNELS BANDWIDTH_HZ SIZE..
 *
 * where BANDWIDTH_HZ is the audio bandwidth: 4000, 6000, 8000, 12000 or
 * 20000.
 */
#include <opus.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned long long state;
static unsigned next(unsigned limit) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (unsigned)((state >> 33) % limit);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    state = strtoull(argv[1], NULL, 10);
    int count = atoi(argv[2]);
    for (int n = 0; n < count; n++) {
        unsigned char packet[4096];
        int length = 0;
        unsigned shape = next(10);
        if (shape == 0) {
            /* Nothing but noise, sometimes nothing at all. */
            length = (int)next(40);
            for (int i = 0; i < length; i++) packet[i] = (unsigned char)next(256);
        } else {
            unsigned code = next(4);
            packet[length++] = (unsigned char)((next(32) << 3) | (next(2) << 2) | code);
            if (code == 2) {
                unsigned size = next(8) ? next(40) : 250 + next(300);
                if (size < 252) packet[length++] = (unsigned char)size;
                else {
                    packet[length++] = (unsigned char)(252 + (size & 3));
                    packet[length++] = (unsigned char)((size - (252 + (size & 3))) / 4);
                }
            } else if (code == 3) {
                unsigned frames = next(6) ? 1 + next(6) : next(64);
                unsigned vbr = next(2), pad = next(3) == 0;
                packet[length++] = (unsigned char)((vbr << 7) | (pad << 6) | frames);
                if (pad) {
                    if (next(6) == 0) packet[length++] = 255;
                    packet[length++] = (unsigned char)next(next(4) ? 12 : 255);
                }
                if (vbr)
                    for (unsigned i = 0; i + 1 < frames && i < 8; i++)
                        packet[length++] = (unsigned char)(next(8) ? next(12) : next(256));
            }
            int body = next(5) ? (int)next(60) : (int)next(1500);
            for (int i = 0; i < body && length < (int)sizeof packet; i++)
                packet[length++] = (unsigned char)next(256);
        }
        for (int i = 0; i < length; i++) printf("%02x", packet[i]);
        const unsigned char *frames[48];
        opus_int16 sizes[48];
        unsigned char toc;
        int parsed = opus_packet_parse(packet, length, &toc, frames, sizes, NULL);
        if (parsed < 0) {
            printf(" = invalid\n");
            continue;
        }
        static const int hertz[] = {4000, 6000, 8000, 12000, 20000};
        printf(" = %d %d %d %d", parsed, opus_packet_get_samples_per_frame(packet, 48000),
               opus_packet_get_nb_channels(packet),
               hertz[opus_packet_get_bandwidth(packet) - OPUS_BANDWIDTH_NARROWBAND]);
        for (int i = 0; i < parsed; i++) printf(" %d", sizes[i]);
        printf("\n");
    }
    return 0;
}
