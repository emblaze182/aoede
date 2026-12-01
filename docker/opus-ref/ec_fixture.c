/* Makes a fixture for our range decoder's tests, with the reference
 * library's own range encoder and decoder. Not part of
 * the codec; built and run in the rig's image only:
 *
 *   ec_fixture SEED OPERATIONS BYTES > range.txt
 *
 * A stream of OPERATIONS symbols of mixed kinds is encoded into BYTES bytes
 * and then decoded again by the reference decoder. The output is text:
 *
 *   bytes HEX
 *   icdf FTB TABLE.. = VALUE TELL TELL_FRAC
 *   logp BITS = VALUE TELL TELL_FRAC
 *   uint FT = VALUE TELL TELL_FRAC
 *   bits COUNT = VALUE TELL TELL_FRAC
 *   split FT = FS FL FH TELL TELL_FRAC     (ec_decode, then ec_dec_update)
 *   final RANGE DECODER_ERROR ENCODER_ERROR
 *
 * where TELL and TELL_FRAC are the reference decoder's ec_tell and
 * ec_tell_frac after the symbol, RANGE its range at the end, and the two
 * errors whether the decoder read a value no encoder writes, and whether
 * the encoder ran out of room.
 */
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include "entenc.h"
#include "entdec.h"

static unsigned long long state;
static unsigned next(unsigned limit) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (unsigned)((state >> 33) % limit);
}

enum { ICDF, LOGP, UINT, BITS, SPLIT };
typedef struct {
    int kind;
    unsigned ftb, size, a, b, c;
    unsigned char icdf[16];
    unsigned value;
} Op;

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    state = strtoull(argv[1], NULL, 10);
    int count = atoi(argv[2]);
    int bytes = atoi(argv[3]);
    Op *ops = calloc((size_t)count, sizeof(Op));
    unsigned char *buffer = calloc((size_t)bytes, 1);
    ec_enc enc;
    ec_enc_init(&enc, buffer, (opus_uint32)bytes);
    for (int i = 0; i < count; i++) {
        Op *op = &ops[i];
        op->kind = (int)next(5);
        switch (op->kind) {
        case ICDF: {
            /* A falling table ending in zero, as every table in Opus. */
            op->ftb = 8;
            op->size = 2 + next(14);
            unsigned left = 256;
            for (unsigned k = 0; k + 1 < op->size; k++) {
                unsigned most = left - (op->size - 1 - k);
                unsigned step = 1 + next(most > 60 ? 60 : most);
                left -= step;
                op->icdf[k] = (unsigned char)left;
            }
            op->icdf[op->size - 1] = 0;
            op->value = next(op->size);
            ec_enc_icdf(&enc, (int)op->value, op->icdf, op->ftb);
            break;
        }
        case LOGP:
            op->a = 1 + next(15);
            op->value = next(8) == 0;
            ec_enc_bit_logp(&enc, (int)op->value, op->a);
            break;
        case UINT:
            op->a = 2 + next(next(2) ? 300 : 3000000);
            op->value = next(op->a);
            ec_enc_uint(&enc, op->value, op->a);
            break;
        case BITS:
            op->a = 1 + next(20);
            op->value = next(1u << op->a);
            ec_enc_bits(&enc, op->value, op->a);
            break;
        default: {
            /* A symbol of a made-up frequency table of total a. */
            op->a = 2 + next(32000);
            unsigned fl = next(op->a);
            unsigned fh = fl + 1 + next(op->a - fl);
            op->b = fl;
            op->c = fh;
            ec_encode(&enc, fl, fh, op->a);
            break;
        }
        }
    }
    ec_enc_done(&enc);
    printf("bytes ");
    for (int i = 0; i < bytes; i++) printf("%02x", buffer[i]);
    printf("\n");
    ec_dec dec;
    ec_dec_init(&dec, buffer, (opus_uint32)bytes);
    for (int i = 0; i < count; i++) {
        Op *op = &ops[i];
        unsigned value = 0;
        switch (op->kind) {
        case ICDF:
            value = (unsigned)ec_dec_icdf(&dec, op->icdf, op->ftb);
            printf("icdf %u", op->ftb);
            for (unsigned k = 0; k < op->size; k++) printf(" %u", op->icdf[k]);
            printf(" = %u", value);
            break;
        case LOGP:
            value = (unsigned)ec_dec_bit_logp(&dec, op->a);
            printf("logp %u = %u", op->a, value);
            break;
        case UINT:
            value = ec_dec_uint(&dec, op->a);
            printf("uint %u = %u", op->a, value);
            break;
        case BITS:
            value = ec_dec_bits(&dec, op->a);
            printf("bits %u = %u", op->a, value);
            break;
        default: {
            unsigned fs = ec_decode(&dec, op->a);
            ec_dec_update(&dec, op->b, op->c, op->a);
            printf("split %u = %u %u %u", op->a, fs, op->b, op->c);
            break;
        }
        }
        printf(" %d %u\n", ec_tell(&dec), ec_tell_frac(&dec));
    }
    printf("final %u %d %d\n", dec.rng, dec.error, enc.error);
    return 0;
}
