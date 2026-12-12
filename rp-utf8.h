/* rp-utf8.h -- give native tokenizers standard UTF-8.
 *
 * Duktape keeps a character above U+FFFF that was made inside JavaScript
 * (a "😀" escape, JSON.parse of such an escape, String.fromCharCode
 * with a surrogate pair) as CESU-8: two 3-byte surrogates, six bytes.  The same
 * character read from a file or a socket stays 4-byte UTF-8.  A tokenizer sees
 * two different byte strings for one text, and the CESU-8 form is not valid
 * UTF-8 at all: the SentencePiece tokenizers reject it, llama.cpp's chat
 * template parser refuses the JSON, and embeddings of the two forms differ.
 *
 * lt_utf8() returns the string at a value-stack index as standard UTF-8.  When
 * the string holds a surrogate pair, the value AT THAT INDEX is replaced by the
 * converted string, so the returned pointer stays valid for as long as that
 * stack slot does (the same lifetime rule as duk_get_lstring).  A string without
 * a pair is returned as is, with no copy.  NULL when the value is not a string.
 *
 * Kept in this repository, not taken from rampart's duk_rp_cesu8_to_utf8(), so
 * the modules still load into a rampart that does not export that function.
 */
#ifndef RP_LT_UTF8_H
#define RP_LT_UTF8_H

#include <string.h>
#include "duktape.h"

/* ED A0..AF 80..BF  ED B0..BF 80..BF : a high then a low surrogate */
#define LT_CESU8_PAIR(p) ((p)[0] == 0xED && ((p)[1] & 0xF0) == 0xA0 && ((p)[2] & 0xC0) == 0x80 && \
                          (p)[3] == 0xED && ((p)[4] & 0xF0) == 0xB0 && ((p)[5] & 0xC0) == 0x80)

static inline const char *lt_utf8(duk_context *ctx, duk_idx_t idx, duk_size_t *lenp)
{
    duk_size_t len = 0;
    const unsigned char *in, *end, *scan;
    unsigned char *out, *buf;

    idx = duk_normalize_index(ctx, idx);
    in = (const unsigned char *)duk_get_lstring(ctx, idx, &len);
    if (!in) { if (lenp) *lenp = 0; return NULL; }
    end = in + len;

    /* 0xED also leads valid UTF-8 (U+D000-U+D7FF, some Hangul): test the pair */
    scan = len >= 6 ? (const unsigned char *)memchr(in, 0xED, len - 5) : NULL;
    while (scan && !LT_CESU8_PAIR(scan)) {
        scan++;
        scan = (size_t)(end - scan) >= 6
             ? (const unsigned char *)memchr(scan, 0xED, (size_t)(end - scan) - 5) : NULL;
    }
    if (!scan) { if (lenp) *lenp = len; return (const char *)in; }

    /* the result is never longer than the input; the buffer is collected by
       duktape, so an allocation error thrown below leaks nothing */
    buf = (unsigned char *)duk_push_fixed_buffer(ctx, len);
    memcpy(buf, in, (size_t)(scan - in));
    out = buf + (scan - in);
    in = scan;
    while (in < end) {
        if ((size_t)(end - in) >= 6 && LT_CESU8_PAIR(in)) {
            unsigned long cp = 0x10000UL + ((((unsigned long)(in[1] & 0x0F) << 6 | (in[2] & 0x3F)) << 10)
                                           | ((unsigned long)(in[4] & 0x0F) << 6 | (in[5] & 0x3F)));
            *out++ = (unsigned char)(0xF0 | (cp >> 18));
            *out++ = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
            *out++ = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
            *out++ = (unsigned char)(0x80 | (cp & 0x3F));
            in += 6;
        } else {
            *out++ = *in++;
        }
    }
    duk_push_lstring(ctx, (const char *)buf, (duk_size_t)(out - buf));
    duk_replace(ctx, idx);
    duk_pop(ctx);                       /* the work buffer */
    return duk_get_lstring(ctx, idx, lenp);
}

#endif /* RP_LT_UTF8_H */
